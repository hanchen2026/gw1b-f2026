"""Checks that rq41.figures draws every figure from a synthetic analysis folder (skipped without matplotlib)."""
import contextlib
import io
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from rq41 import final_analysis as fa
from rq41.tests import test_final_analysis as tfa, test_lettered as tl


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib not installed here")
class FigureTests(unittest.TestCase):
    def test_every_figure_is_drawn_from_a_full_analysis(self):
        from rq41 import figures
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tfa.build_tree(root / "out")
            for optimizer, size, run, step, (quality, params) in tl.ladder_quality():
                tl.write_lettered(root / "out" / "p5" / "let-{}-{}".format(optimizer, size) / "lettered",
                                  run, step, quality, params)
            with mock.patch.object(fa, "CORE3_COUNTS", tfa.COUNTS), contextlib.redirect_stdout(io.StringIO()):
                fa.main(["--outputs", str(root / "out"), "--out", str(root / "analysis"), "--replicates", "300"])
                figures.main([str(root / "analysis")])
            out = root / "analysis" / "figures"
            for stem in ("ladder", "h1_primary_e6_adamw", "h1_replication_e1b_adamw", "h2_tau", "h2_formats",
                         "h3_mmlu", "mmlu_letters", "gold_logprob"):
                for ext in ("png", "svg"):
                    self.assertGreater((out / "{}.{}".format(stem, ext)).stat().st_size, 1000, stem + ext)
            captions = (out / "captions.md").read_text()
            self.assertIn("h1_secondary_e6_2b_branches: no tested measures yet", captions)  # skipped, and says why

    def test_short_checkpoint_labels(self):
        from rq41.figures import short
        self.assertEqual(short("team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@7630"), "e6-100m-adamw-tok3B-s0 @7630")


if __name__ == "__main__":
    unittest.main()
