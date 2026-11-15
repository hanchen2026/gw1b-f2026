"""Exercise launch behavior with synthetic metadata and a fake class launcher."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "rq41").mkdir()
        (self.root / "bin").mkdir()
        source = Path(__file__).resolve().parents[1] / "evaluate_team3_350m.sh"
        shutil.copyfile(source, self.root / "rq41/evaluate_team3_350m.sh")
        (self.root / "activate.sh").write_text(
            'export GW1B_SCRATCH="$TEST_ROOT/scratch"\n'
            'export GW1B_USER_DIR="$TEST_ROOT/user"\n')
        launcher = self.root / "bin/gw1b"
        launcher.write_text('''#!/usr/bin/env bash
set -eu
if [[ "$1" == python ]]; then
  cat >/dev/null
  [[ "${FAIL_METADATA:-0}" == 0 ]] || exit 2
  echo '{"synthetic":true}' > "$4"
  echo '6675 6675'
else
  printf '%s\\n' "$*" >> "$TEST_ROOT/submissions"
  echo '[gw1b] submitted job 12345'
fi
''')
        launcher.chmod(0o755)
        queue = self.root / "bin/squeue"
        queue.write_text('#!/usr/bin/env bash\nprintf "%s" "${ACTIVE_JOB:-}"\n')
        queue.chmod(0o755)
        self.env = dict(os.environ, TEST_ROOT=str(self.root), USER="synthetic",
                        PATH=str(self.root / "bin") + os.pathsep + os.environ["PATH"])

    def run_script(self, *args):
        return subprocess.run(["bash", str(self.root / "rq41/evaluate_team3_350m.sh"), *args],
                              env=self.env, capture_output=True, text=True)

    def test_preview_only(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--step 6675', result.stdout)
        self.assertIn('--limit 1000', result.stdout)
        self.assertFalse((self.root / "submissions").exists())

    def test_metadata_failure_prevents_all_submissions(self):
        self.env['FAIL_METADATA'] = '1'
        self.assertNotEqual(self.run_script('--submit').returncode, 0)
        self.assertFalse((self.root / "submissions").exists())

    def test_active_job_prevents_all_submissions(self):
        self.env['ACTIVE_JOB'] = '98765'
        result = self.run_script('--submit')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Matching jobs already active', result.stderr)
        self.assertFalse((self.root / "submissions").exists())

    def test_submission_saves_plan_commands_and_receipts(self):
        result = self.run_script('--submit')
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = (self.root / "submissions").read_text().splitlines()
        self.assertEqual(len(commands), 2)
        batch, = (self.root / "user/rq41_outputs").iterdir()
        self.assertTrue((batch / "plan.json").is_file())
        for optimizer in ('adamw', 'muon'):
            self.assertIn('12345', (batch / (optimizer + '-submission.log')).read_text())
            self.assertIn('--num-fewshot 0', (batch / (optimizer + '-command.txt')).read_text())


if __name__ == '__main__':
    unittest.main()
