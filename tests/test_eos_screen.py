import unittest
from types import SimpleNamespace

import torch
from torch import nn

from acr.models.ted import greedy_tokens


class Scripted(nn.Module):
    def __init__(self):
        super().__init__()
        self.position_emb_dec = SimpleNamespace(pos_table=torch.zeros(1, 512, 1))

    def enc_embedding(self, spec_seq):
        return spec_seq

    def _encoding(self, x):
        return x

    def dec_embedding(self, dec_seq):
        return dec_seq

    def _decoding(self, memory, prefix):
        logits = torch.zeros(1, prefix.shape[1], 289)
        logits[0, -1, 287] = 1
        if prefix.shape[1] == 4:
            logits[0, -1, 1] = 0.8
        return prefix, logits


class EosScreenTests(unittest.TestCase):
    def test_zero_control_penalty_and_only_eos_geometry(self):
        model = Scripted()
        x = torch.ones(1, 257, 144)
        kwargs = dict(vocabulary_size=289)
        original = greedy_tokens(model, x, 1, **kwargs)
        self.assertEqual(original, greedy_tokens(model, x, 1, eos_penalty=0, **kwargs))
        self.assertEqual(original["tokens"], [286, 0, 257, 270, 287])
        corrected = greedy_tokens(model, x, 1, eos_penalty=0.5, **kwargs)
        self.assertEqual(corrected["tokens"], [286, 0, 257, 270, 1, 257, 270, 287])
        self.assertFalse(corrected["forced_stop"])
        self.assertEqual(greedy_tokens(model, x, 0.05, eos_penalty=100, **kwargs), original)
        self.assertTrue(model.training)

    def test_invalid_penalties_rejected(self):
        for value in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                greedy_tokens(Scripted(), torch.ones(1, 257, 144), 1, eos_penalty=value)


if __name__ == "__main__":
    unittest.main()
