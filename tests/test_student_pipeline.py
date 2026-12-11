"""Student evaluator: raw-reference operational metrics and merged change counts."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from acr.evaluation.student import evaluate


class StudentPipelineTests(unittest.TestCase):
    def setUp(self):
        # Fixture progress/mock full-mode messages must not look like Kaggle results.
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_student_operational_metrics_use_raw_n_reference_and_merged_changes(self):
        class ConstantMajor(nn.Module):
            feature_size = 24

            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(()))

            def forward(self, x):
                logits = x.new_zeros((len(x), 170, 108)) + self.anchor * 0
                logits[:, 1] = 10  # BTC C:maj; no reference input.
                return logits

        songs = dict(
            s=dict(
                x=np.zeros((4, 24), dtype=np.float32),
                times=np.array([0, 0.1, 0.2, 0.3]),
                y=np.array([1, 1, 0, 0]),
                coverage_end=0.4,
            )
        )
        refs = dict(
            s=dict(
                duration=0.4,
                events=[
                    dict(time=0, duration=0.2, value="C:maj"),
                    dict(time=0.2, duration=0.2, value="N"),
                ],
            )
        )
        with tempfile.TemporaryDirectory(prefix="s1-score-", dir=Path.cwd()) as temporary:
            result = evaluate(ConstantMajor(), songs, refs, Path(temporary) / "output")
        self.assertAlmostEqual(result["metrics"]["tetrads"]["score"], 0.5)
        self.assertEqual(result["boundary"]["reference"], 1)
        self.assertEqual(result["boundary"]["predicted"], 0)
        self.assertEqual(result["boundary"]["f1"], 0)
        self.assertAlmostEqual(result["quality_tetrads_duration"]["N"]["correct_seconds"], 0)
        self.assertAlmostEqual(result["quality_tetrads_duration"]["maj"]["correct_seconds"], 0.2)


if __name__ == "__main__":
    unittest.main()
