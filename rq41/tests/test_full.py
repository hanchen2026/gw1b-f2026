"""Offline checks for complete split coverage and safe Slurm planning."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

from rq41.full_eval import verify_counts, main as full_eval_main
from rq41.submit_full import make_plans, submission_command, main


class FullTests(unittest.TestCase):
    def test_wrapper_discovers_maximum_split_and_preserves_smaller_task_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            revisions = root / 'revisions.json'
            revisions.write_text('{}')
            out = root / 'out'
            def run(*args, **kwargs):
                out.mkdir()
                (out / 'records.jsonl').write_text('\n'.join(
                    json.dumps({'task': task}) for task in ['hellaswag'] * 7 + ['arc_easy'] * 3 + ['piqa'] * 5))
            adapter = SimpleNamespace(run=Mock(side_effect=run))
            evaluation = SimpleNamespace(prepare_tasks=Mock(return_value=(None, {
                name: SimpleNamespace(eval_docs=list(range(n)))
                for name, n in [('hellaswag', 7), ('arc_easy', 3), ('piqa', 5)]})))
            records = SimpleNamespace(write_json=Mock())
            argv = ['full_eval', '--run', '/scratch/model', '--step', '3814',
                    '--tasks', 'hellaswag,arc_easy,piqa', '--rq41', '--limit', '50',
                    '--task-revisions', str(revisions), '--out', str(out)]
            with patch.dict('sys.modules', {'gw1b.rq41_evaluation': evaluation,
                                           'gw1b.rq41_records': records,
                                           'gw1b.lm_eval_adapter': adapter}), \
                    patch.dict('os.environ', {'SLURM_JOB_ID': '123'}), \
                    patch('sys.argv', argv), patch('builtins.print'):
                full_eval_main()
            self.assertEqual(adapter.run.call_args.args[3], 7)
            saved = records.write_json.call_args.args[1]
            self.assertEqual(saved['saved_counts'], {'hellaswag': 7, 'arc_easy': 3, 'piqa': 5})

    def test_saved_counts_must_cover_every_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            path.write_text('\n'.join(json.dumps({"task": t}) for t in ["piqa", "piqa", "arc_easy"]))
            self.assertEqual(verify_counts(path, {"piqa": 2, "arc_easy": 1}), {"piqa": 2, "arc_easy": 1})
            with self.assertRaisesRegex(ValueError, "Full-split"):
                verify_counts(path, {"piqa": 3, "arc_easy": 1})

    def test_plans_select_matching_intervals_and_distinct_dependencies(self):
        def inspect(run, size):
            return {"run": str(run), "n_params": size * 1000000,
                    "early": {"step": 3000, "tokens": 30000},
                    "late": {"step": 3814, "tokens": 38140},
                    "retained_checkpoints": [{"step": 3000, "tokens": 30000}, {"step": 3814, "tokens": 38140}]}
        with patch("rq41.submit_full.inspect_run", side_effect=inspect):
            plans = make_plans(Path('/scratch/models'), [200, 350], ['123', '124'])
        self.assertEqual([p['dependency'] for p in plans], [None, None, '123', '124'])
        for plan in plans:
            cmd = submission_command(plan, Path('/scratch/code'), Path('/scratch/out'), Path('/scratch/jobs'))
            self.assertIn('/scratch/code', cmd)
            self.assertIn(plan['run'], cmd)
            self.assertNotIn('50', cmd)
            if plan['dependency']:
                self.assertIn('--dependency=afterok:' + plan['dependency'], cmd)
                self.assertIn('--kill-on-invalid-dep=yes', cmd)

    def test_missing_dependencies_prevents_submission(self):
        with patch('rq41.submit_full.subprocess.check_output') as submit:
            with self.assertRaises(SystemExit):
                main(['--submit'])
            submit.assert_not_called()

    def test_invalid_model_stops_whole_plan(self):
        with patch('rq41.submit_full.inspect_run', side_effect=ValueError('unfinished')):
            with self.assertRaisesRegex(ValueError, 'unfinished'):
                make_plans(Path('/scratch/models'), [200, 350], ['123', '124'])


if __name__ == '__main__':
    unittest.main()
