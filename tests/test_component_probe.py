"""Check gold-prefix slicing and conditional component accounting."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch


class ComponentProbeTests(unittest.TestCase):
    def test_gold_root_is_context_not_prediction_and_future_is_absent(self):
        # Tools are intentionally outside the installed package.
        sys.path.insert(0, str(Path("tools").resolve()))
        try:
            spec = importlib.util.spec_from_file_location(
                "component_probe_test", "tools/probe_components.py"
            )
            tool = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(tool)
        finally:
            sys.path.pop(0)

        class Model:
            def __init__(self):
                self.prefixes = []

            def enc_embedding(self, spec_seq):
                return spec_seq

            def _encoding(self, x):
                return x

            def dec_embedding(self, dec_seq):
                self.prefixes.append(dec_seq[0].tolist())
                return dec_seq

            def _decoding(self, memory, seq):
                values = torch.zeros(1, seq.shape[1], 289)
                # Deliberately wrong predicted root, but correct quality given gold root.
                values[0, -1, 258 if seq.shape[1] == 2 else 270] = 10
                return seq, values

        tokens = [286, 0, 257, 270, 287]
        item = dict(
            event=0,
            root=0,
            quality="maj",
            root_logit_position=1,
            quality_logit_position=2,
            strict_tokens_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        )
        model = Model()
        value = tool.probe_event(model, np.ones((257, 24), np.float32), tokens, item, 1, "cpu")
        self.assertEqual(model.prefixes, [[286, 0], [286, 0, 257]])
        self.assertFalse(value["root"]["correct"])
        self.assertTrue(value["quality"]["correct"])
        self.assertFalse(value["joint_conditional_correct"])
        row = dict(recording="r", crop=0, measured=value)
        summary = tool.aggregate([row])
        self.assertEqual(summary["quality_accuracy"], 1)
        self.assertEqual(summary["root_accuracy"], 0)


if __name__ == "__main__":
    unittest.main()
