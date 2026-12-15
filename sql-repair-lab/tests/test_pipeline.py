"""No internet, no LLM and no benchmark required. Exercise every stage with a fixture."""
from pathlib import Path
import csv
from tempfile import TemporaryDirectory
import sqlite3
from zipfile import ZipFile
from scripts.job import package
import unittest
from unittest.mock import patch

from repairlab import engine, llm
from repairlab.__main__ import main, ROOT


def fixture(base, split):
    key = 'catalog_' + split
    sub = base / ('bird' + split)
    db = sub / 'databases' / key
    db.mkdir(parents=True)
    con = sqlite3.connect(db / (key + '.sqlite'))
    with con:
        con.execute('CREATE TABLE catalog(name TEXT)')
        con.executemany('INSERT INTO catalog VALUES(?)', [('x',), ('y',)])
    con.close()
    rows = [dict(db_id=key, question='How many names?', evidence='Match all rows',
                 SQL='SELECT COUNT(*) FROM catalog /*reference_only*/')]
    engine.write(sub / (split + '.json'), rows)


class ThreeStages(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.data = self.base/'dataset'
        self.run = self.base/'run'
        fixture(self.data, 'train')
        fixture(self.data, 'dev')
        self.path = self.base/'demo.json'
        self.cfg = dict(engine.read(ROOT/'configs/quick.json'), train=0, dev=0,
                        seeds=[7], repairs=2, model='fixture')
        engine.write(self.path, self.cfg)
        self.args = ['--config', str(self.path), '--run-dir', str(self.run),
                     '--workers','1','--model','fixture','--data-root',str(self.data)]
        self.calls = []

    def mock(self, url, body):
        self.assertEqual(url,'/chat/completions')
        self.assertNotIn('reference_only', str(body))
        self.assertNotIn('"ok"', str(body))
        self.calls.append(body)
        previous = 'previous_attempt' in body['messages'][1]['content']
        sql = 'SELECT COUNT(*) FROM catalog' if previous else 'SELECT unknown FROM catalog'
        return {'choices':[{'message':{'content':sql},'finish_reason':'stop'}],
                'usage':{'prompt_tokens':25,'completion_tokens':5}},1

    def test_pipeline(self):
        with patch.object(llm.Client, 'request', side_effect=self.mock):
            main(['check', *self.args])
            self.assertFalse(self.calls)
            main(['pipeline', *self.args])
            self.assertEqual(len(self.calls), 8)  # train 3, dev 3+2; shared initial
            self.assertEqual(engine.read(self.run/'state.json')['phase'], 'complete')
            rows = engine.traces(self.run/'dev/scored.jsonl')
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['steps'][0], rows[1]['steps'][0])
            self.assertEqual([s['ok'] for s in rows[0]['steps']], [0,1,1])
            self.assertEqual([s['ok'] for s in rows[1]['steps']], [0,0,0])
            self.assertNotIn('reference_only', str(rows))
            self.assertNotIn('_set_digest', str(rows))
            for arm in ['repair','resample']:
                out = self.run/'dev'/arm
                for f in ('curves.svg','rounds.csv','transitions.csv','markov_cv.csv',
                          'policy_metrics.csv','policy_report.md'):
                    self.assertTrue((out/f).is_file(), f)
            package(self.run)
            with (self.run/'dev/paired_arms.csv').open(encoding='utf-8', newline='') as f:
                pairs = {p['policy']:p for p in csv.DictReader(f)}
                self.assertEqual(float(pairs['fixed_0/latest']['delta_ex']), 0)
                self.assertEqual(float(pairs['fixed_2/latest']['delta_ex']), 1)
                self.assertEqual(pairs['fixed_2/latest']['delta_ex_lo'], '')
            with ZipFile(self.run/'reports.zip') as z:
                self.assertIn('dev/matched_budget.csv', z.namelist())
                self.assertIn('dev/paired_arms.csv', z.namelist())
                self.assertFalse(any('scored' in k or 'decisions' in k or 'config' in k for k in z.namelist()))
            with patch.object(engine, '_sql', side_effect=AssertionError('executed twice')):
                main(['pipeline', *self.args])
            for action in ('analyze','fit','evaluate','status'):
                main([action, *self.args])
            self.assertEqual(len(self.calls), 8)
            fit_path = self.run/'train/repair/policy_model.json'
            fit_path.write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'provenance'):
                main(['evaluate', *self.args])
            (self.run/'train/scored.jsonl').write_text('',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'checksum'):
                main(['pipeline', *self.args])
            engine.write(self.path, dict(self.cfg, temperature=0.7))
            with self.assertRaisesRegex(ValueError,'Frozen'):
                main(['collect', *self.args])

    def test_resume_after_interruption(self):
        def fail(path, body):
            if self.calls:
                raise RuntimeError("unavailable")
            return self.mock(path, body)
        args = ['collect', '--split', 'train', *self.args]
        with patch.object(llm.Client,'request',side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'unavailable'):
                main(args)
        self.assertFalse((self.run/'train/scored.jsonl').exists())
        self.assertEqual(engine.read(self.run/'state.json')['phase'], 'failed')
        with patch.object(llm.Client,'request',side_effect=self.mock):
            main(args)
        self.assertEqual(len(self.calls),3)
        self.assertEqual(len({b['seed'] for b in self.calls}),3)

    def test_parse_and_guard(self):
        self.assertEqual(llm.extract_sql('Dropped</think>```sql\nSELECT 1\n```'), 'SELECT 1')
        self.assertEqual(llm.extract_sql('DELETE FROM catalog'), '')
        self.assertEqual(llm.extract_sql('```sql SELECT 1``` ```sql SELECT 2```'), '')
        self.assertEqual(llm.extract_sql('SELECT 1; ```sql SELECT 2```'), '')
        self.assertEqual(llm.extract_sql('```sql SELECT 1``` SELECT 2;'), '')
        self.assertTrue(llm.extract_sql('/* comment */ SELECT 1'))
        self.assertEqual(llm.extract_sql('Explanation. SELECT 1'), '')
        with self.assertRaises(ValueError):
            llm.endpoint('https://user:pass@localhost/v1')
        cli = llm.Client('http://localhost:10000/v1')
        with patch.object(cli, 'request', return_value=({'choices':[{'message':{'content':'SELECT 1'}}]},1)):
            with self.assertRaisesRegex(RuntimeError, 'usage'):
                cli.generate([],self.cfg,0)


if __name__ == '__main__':
    unittest.main()
