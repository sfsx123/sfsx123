"""Bounded read-only SQLite execution for local benchmark databases.

The worker processes untrusted SQL against a trusted database copy. This is not
a general sandbox for untrusted SQLite files. No extra extensions are loaded.
"""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time


_SUCCESS = {"empty", "nonempty"}
_ALLOWED = {sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, getattr(sqlite3, "SQLITE_RECURSIVE", 33)}
_BLOCKED_FUNCTIONS = {"load_extension", "writefile", "readfile", "fts3_tokenizer", "eval"}
_MAX_SQL = 128 * 1024


def _authorize(op, arg1, arg2, db, source):
    if op in _ALLOWED:
        return sqlite3.SQLITE_OK
    if op == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() not in _BLOCKED_FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _failed(status, error):
    return dict(status=status, error=error[:360], nrows=0, ncols=0,
                preview=[], fingerprint=None)


def _cell(v):
    # Match the comparison of Python SQLite tuples. 1.0 == 1, but "1" != 1.
    if isinstance(v, bytes):
        return {"blob": v.hex()}
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _preview(v):
    if isinstance(v, bytes):
        return "<blob>"
    if isinstance(v, str):
        return v[:80]
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return v


def _result(cursor, max_rows):
    if not cursor.description:
        return _failed("syntax", "Expected one SELECT statement")
    ncols = len(cursor.description)
    hashes, preview = [], []
    for row in cursor:
        if len(hashes) >= max_rows:
            return _failed("overflow", f"Query exceeded {max_rows} rows")
        encoded = json.dumps([_cell(x) for x in row], separators=(",", ":")).encode()
        hashes.append(sha256(encoded).digest())
        if len(preview) < 3:
            preview.append([_preview(x) for x in row[:8]])
    # Online key retains duplicates and output width, but ignores row order.
    fingerprint = sha256(str(ncols).encode() + b":" + b"".join(sorted(hashes))).hexdigest()
    # BIRD-style EX uses a set of result tuples, including for empty sets.
    set_digest = sha256(b"".join(sorted(set(hashes)))).hexdigest()
    return dict(status="nonempty" if hashes else "empty", error="", nrows=len(hashes),
                ncols=ncols, preview=preview, fingerprint=fingerprint, _set_digest=set_digest)


def _run(path, sql, timeout_s, max_rows):
    if sys.platform.startswith("linux"):
        import resource
        # Bound each worker on the Ubuntu runner; respect tighter job limits.
        for key, cap in ((resource.RLIMIT_AS, 768 << 20), (resource.RLIMIT_FSIZE, 64 << 20)):
            current, hard = resource.getrlimit(key)
            soft = cap if current == resource.RLIM_INFINITY else min(current, cap)
            resource.setrlimit(key, (soft, hard))
    start = time.monotonic()
    try:
        uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=min(1.0, timeout_s))) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("PRAGMA cache_size=-8192")
            db.execute("PRAGMA hard_heap_limit=268435456")
            if hasattr(db, "setlimit"):  # Python 3.11+
                db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8 << 20)
                db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, _MAX_SQL)
                db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 1000)
            db.set_authorizer(_authorize)
            db.set_progress_handler(lambda: time.monotonic() - start > timeout_s, 2000)
            return _result(db.execute(sql), max_rows)
    except (sqlite3.Error, ValueError, OSError, MemoryError, OverflowError) as exc:
        msg = str(exc) or type(exc).__name__
        text = msg.lower()
        if "interrupted" in text:
            status = "timeout"
        elif any(x in text for x in ("no such column", "no such table", "ambiguous column",
                                      "no tables specified", "has no column named")):
            status = "schema"
        elif any(x in text for x in ("syntax error", "incomplete input", "unrecognized token",
                                      "one statement at a time", "null character")):
            status = "syntax"
        elif isinstance(exc, MemoryError) or "too big" in text or "out of memory" in text:
            status = "overflow"
        else:
            status = "runtime"
        return _failed(status, msg)


def _is_query(sql):
    """Skip only leading SQL comments, without rewriting literals inside SQL."""
    start = 0
    while True:
        if sql.startswith("--", start):
            end = sql.find("\n", start + 2)
            if end < 0:
                return False
            start = end + 1
        elif sql.startswith("/*", start):
            end = sql.find("*/", start + 2)
            if end < 0:
                return False
            start = end + 2
        elif start < len(sql) and sql[start].isspace():
            start += 1
        else:
            return bool(re.match(r"(SELECT|WITH)\b", sql[start:], re.IGNORECASE))


def execute(db_path: str | Path, sql: str, timeout_s: float = 15, max_rows: int = 50000) -> dict:
    """Evaluate one SELECT / WITH. Deadline includes starting a fresh worker."""
    if not math.isfinite(timeout_s) or timeout_s <= 0 or max_rows < 1:
        raise ValueError("timeout_s and max_rows must be positive")
    if not isinstance(sql, str) or not sql.strip():
        return _failed("syntax", "Empty SQL")
    if len(sql) > _MAX_SQL:
        return _failed("overflow", "SQL text too long")
    # Only the authorizer and read-only mode enforce access. This extra check
    # excludes non-query constructs such as EXPLAIN and SQLite dot commands.
    if not _is_query(sql):
        return _failed("syntax", "Expected a SELECT or WITH query")
    request = [str(db_path), sql, timeout_s, max_rows]
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve())],
            input=json.dumps(request).encode(), capture_output=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return _failed("timeout", f"Query exceeded {timeout_s:g} s")
    if proc.returncode:
        return _failed("runtime", f"SQLite worker exited with code {proc.returncode}")
    return json.loads(proc.stdout)


def compare(pred: dict, gold: dict) -> bool | None:
    """BIRD-like EX, not semantic equivalence or Spider test-suite evaluation.

    Invalid/truncated gold labels are unknown; invalid/truncated predictions fail.
    """
    if gold["status"] not in _SUCCESS:
        return None
    return pred["status"] in _SUCCESS and pred["_set_digest"] == gold["_set_digest"]


if __name__ == "__main__":
    print(json.dumps(_run(*json.load(sys.stdin.buffer)), allow_nan=False))
