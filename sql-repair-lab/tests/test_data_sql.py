"""Offline tests: synthetic manifests, temporary SQLite copies, no LLM."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from repairlab import data
from repairlab.sqlite_eval import execute, compare


class DatasetTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def fixture(self, branch, name, manifest, location):
        folder = self.root / branch
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(json.dumps(manifest), encoding="utf-8-sig")
        db = folder / location / "sample" / "sample.sqlite"
        db.parent.mkdir(parents=True, exist_ok=True)
        db.touch()
        return db

    def test_original_layout_spider_and_bird(self):
        bird = {"question": "q", "SQL": "SELECT 1", "db_id": "sample"}
        spider = {"question": "q", "query": "SELECT 2", "db_id": "sample"}
        train_path = self.fixture("birdtrain/train", "train.json", [bird, bird],
                                  "train_databases/train_databases")
        self.fixture("birdtrain/__MACOSX", "train.json", [bird], "other")
        dev_path = self.fixture("birddev", "dev.json", [dict(bird, question_id=12,
                                difficulty="simple", evidence="e")], "databases/dev_databases")
        spider_path = self.fixture("spider", "dev.json", [spider], "database")
        train = data.load(self.root, "train")
        dev = data.load(self.root, "dev")[0]
        other = data.load(self.root, "spider")[0]
        self.assertEqual([q["qid"] for q in train], ["train:0", "train:1"])
        self.assertEqual((dev["qid"], dev["difficulty"], dev["evidence"]),
                         ("dev:12", "simple", "e"))
        self.assertEqual((other["gold"], other["evidence"], other["difficulty"]),
                         ("SELECT 2", "", "unknown"))
        for q, path in zip((train[0], dev, other), (train_path, dev_path, spider_path)):
            self.assertEqual(Path(q["db_path"]), path.resolve())

    def test_duplicate_and_missing(self):
        row = dict(question="Q", SQL="SELECT 1", db_id="sample", question_id=0)
        path = self.fixture("bird", "dev.json", [row, row], "dev_databases")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            data.load(self.root, "dev")
        path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "sample"):
            data.load(self.root, "dev")

    def test_sampling_prefix_and_coverage(self):
        rows = [dict(db_id=db, qid=i) for i, db in enumerate("aaabbbbbcccc")]
        balanced = data.sample(rows, 9, 24)
        self.assertEqual(Counter(r["db_id"] for r in balanced), dict(a=3, b=3, c=3))
        self.assertEqual(balanced[:3], data.sample(rows, 3, 24))
        self.assertEqual(data.sample(rows, 0, 12), rows)
        self.assertEqual(len({r["qid"] for r in data.sample(rows, 12, 24)}), 12)
        with self.assertRaises(ValueError):
            data.sample(rows, 13, 24)


class SqliteTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "空 格 #test.sqlite"
        with closing(sqlite3.connect(self.path)) as con:
            con.executescript("""
                CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT);
                INSERT INTO t VALUES (1,'hidden_value'), (2,'hidden_value'), (3,'other');
                CREATE TABLE "child table" (uid INTEGER REFERENCES t(id));
            """)

    def test_schema(self):
        schema = data.schema(self.path)
        self.assertIn('PRIMARY KEY ("id")', schema)
        self.assertIn('FOREIGN KEY ("uid") REFERENCES "t" ("id")', schema)
        self.assertNotIn("hidden_value", schema)

    def test_query_and_preview(self):
        r = execute(self.path, "-- comment\nWITH a AS (SELECT id FROM t) SELECT * FROM a;")
        self.assertEqual((r["status"], r["nrows"], r["ncols"]), ("nonempty", 3, 1))
        self.assertLessEqual(len(r["preview"]), 3)
        self.assertEqual(execute(self.path, "SELECT * FROM t LIMIT 0")["status"], "empty")
        r = execute(self.path, "SELECT 1e999, x'00ff', null, 1")
        json.dumps(r, allow_nan=False)
        self.assertEqual(r["ncols"], 4)

    def test_failure_classes(self):
        for query, expected in (("select bad from t", "schema"), ("SELECT FROM", "syntax"),
                                ("select nofunc(4)", "runtime"), ("", "syntax")):
            with self.subTest(query=query):
                self.assertEqual(execute(self.path, query)["status"], expected)
        over = execute(self.path, "SELECT * FROM t", max_rows=2)
        self.assertEqual(over["status"], "overflow")
        recursive = "WITH RECURSIVE x(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM x) SELECT sum(n) FROM x"
        self.assertEqual(execute(self.path, recursive, timeout_s=0.3)["status"], "timeout")

    def test_block_writes_and_multiple_statements(self):
        for sql in ("DELETE FROM t", "WITH a AS (SELECT 1) DELETE FROM t",
                    "SELECT 1; DROP TABLE t", "PRAGMA user_version=4",
                    "ATTACH DATABASE ':memory:' AS q", "SELECT load_extension('missing')"):
            with self.subTest(query=sql):
                self.assertIn(execute(self.path, sql)["status"], {"syntax", "runtime"})
        self.assertEqual(execute(self.path, "SELECT * FROM t")["nrows"], 3)

    def test_ex_set_and_online_multiset(self):
        a = execute(self.path, "SELECT id FROM t")
        b = execute(self.path, "SELECT id * 1.0 FROM t ORDER BY id DESC")
        c = execute(self.path, "SELECT id FROM t UNION ALL SELECT 1")
        d = execute(self.path, "SELECT CAST(id AS TEXT) FROM t")
        e = execute(self.path, "SELECT id FROM missing")
        self.assertEqual(a["fingerprint"], b["fingerprint"])
        self.assertNotEqual(a["fingerprint"], c["fingerprint"])
        self.assertTrue(compare(a, b))
        self.assertTrue(compare(a, c))
        self.assertFalse(compare(a, d))
        self.assertFalse(compare(e, a))
        self.assertIsNone(compare(a, e))


if __name__ == "__main__":
    unittest.main()
