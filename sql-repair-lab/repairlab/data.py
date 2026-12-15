"""Resolve unpacked BIRD/Spider datasets without staging databases in the repo."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import random
import sqlite3


def _paths(root: Path, pattern: str):
    for p in sorted(root.rglob(pattern)):
        if "__MACOSX" not in p.parts and not p.name.startswith("._") and p.is_file():
            yield p


def load(root: str | Path, split: str) -> list[dict]:
    """Read the manifest and resolve database paths. No SQL is executed here.

    The split identifies the dataset, so Spider dev.json can live under the same
    root as BIRD dev.json. Pass a narrower root if more than one version exists.
    """
    if split not in {"train", "dev", "spider"}:
        raise ValueError("split must be train, dev or spider")
    root = Path(root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    name = "train.json" if split == "train" else "dev.json"
    field = "query" if split == "spider" else "SQL"
    manifests = []
    for p in _paths(root, name):
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        if isinstance(data, list) and data and isinstance(data[0], dict) and field in data[0]:
            manifests.append((p, data))
    if not manifests:
        raise FileNotFoundError(f"No {split} {name} with {field!r} found under {root}")
    if len(manifests) > 1:
        raise ValueError(f"Multiple {split} manifests, specify a narrower root: "
                         f"{[str(p) for p, _ in manifests]}")
    path, data = manifests[0]
    needed = {item["db_id"] for item in data}

    # Prefer the local split directory. Only look higher for layouts with the
    # databases and manifests unpacked into sibling directories.
    files = {}
    base = path.parent
    while True:
        candidates = defaultdict(list)
        for db in _paths(base, "*.sqlite"):
            if db.stem in needed and db.stem not in files:
                candidates[db.stem].append(db)
        for db_id, choices in candidates.items():
            if len(choices) > 1:
                raise ValueError(f"Ambiguous {db_id}.sqlite under {base}: {choices}")
            files[db_id] = str(choices[0].resolve())
        if files.keys() == needed or base == root:
            break
        base = base.parent
    if missing := sorted(needed - files.keys()):
        raise FileNotFoundError(f"Missing SQLite databases for {split}: {missing}")

    rows = []
    seen = set()
    for i, item in enumerate(data):
        qid = f"{split}:{item.get('question_id', i)}"
        if qid in seen:
            raise ValueError(f"Duplicate question ID {qid} in {path}")
        seen.add(qid)
        if not item["question"].strip() or not item[field].strip():
            raise ValueError(f"Missing question or SQL for {qid}")
        rows.append(dict(qid=qid, db_id=item["db_id"], question=item["question"],
                         evidence=item.get("evidence") or "", gold=item[field],
                         db_path=files[item["db_id"]],
                         difficulty=item.get("difficulty") or "unknown"))
    return rows


def sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Shuffle within each DB, then draw round-robin. n=0 preserves source order."""
    if not 0 <= n <= len(rows):
        raise ValueError(f"Requested sample size {n} outside [0, {len(rows)}]")
    if n == 0:
        return list(rows)
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["db_id"]].append(row)
    keys = sorted(groups)
    for key in keys:
        rng.shuffle(groups[key])
    rng.shuffle(keys)
    out = []
    while len(out) < n:
        for key in keys:
            if groups[key]:
                out.append(groups[key].pop())
                if len(out) == n:
                    break
        keys = [key for key in keys if groups[key]]
    return out


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def schema(db_path: str | Path) -> str:
    """Compact SQLite schema with declared PKs and FKs. No row values or gold."""
    uri = Path(db_path).resolve(strict=True).as_uri() + "?mode=ro"
    statements = []
    with closing(sqlite3.connect(uri, uri=True)) as con:
        con.execute("PRAGMA trusted_schema=OFF")
        objects = con.execute(
            "SELECT name,type FROM sqlite_master WHERE type IN ('table','view') "
            "AND name NOT GLOB 'sqlite_*' ORDER BY name"
        ).fetchall()
        for name, kind in objects:
            table = _ident(name)
            columns = con.execute(f"PRAGMA table_xinfo({table})").fetchall()
            parts = [f"{_ident(c[1])} {c[2]}".rstrip() for c in columns if c[6] != 1]
            pk = sorted((c[5], _ident(c[1])) for c in columns if c[5])
            if pk:
                parts.append("PRIMARY KEY (" + ", ".join(col for _, col in pk) + ")")
            foreign = defaultdict(list)
            for fk in con.execute(f"PRAGMA foreign_key_list({table})"):
                foreign[fk[0]].append(fk)
            for group in foreign.values():
                group.sort(key=lambda fk: fk[1])
                local = ", ".join(_ident(fk[3]) for fk in group)
                target = _ident(group[0][2])
                if all(fk[4] is not None for fk in group):
                    target += " (" + ", ".join(_ident(fk[4]) for fk in group) + ")"
                parts.append(f"FOREIGN KEY ({local}) REFERENCES {target}")
            statements.append(f"{kind.upper()} {table} (" + ", ".join(parts) + ");")
    return "\n".join(statements)
