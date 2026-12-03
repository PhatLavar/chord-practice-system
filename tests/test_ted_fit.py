from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from acr.data.event_tokens import encode_events
from acr.experiments.baselines.ted_check import fitting_pair, fitted_sequences, select_clips


class UnknownSequenceFit(unittest.TestCase):
    def test_pairs_require_unknown_and_supported_chord_without_substituting_N(self):
        for pair in ((-100, 1), (15, -100)):
            self.assertTrue(fitting_pair(pair, 289))
        for pair in ((-100, -100), (-100, 0), (0, 1), (1, 15)):
            self.assertFalse(fitting_pair(pair, 289))
        self.assertTrue(fitting_pair((1, 2), 288))
        self.assertFalse(fitting_pair((1, 15), 288))
        self.assertFalse(fitting_pair((-100, 1), 288))

    def test_unknown_direction_count_is_fixed_before_loading_sources(self):
        with self.assertRaisesRegex(ValueError, "exactly two"):
            select_clips(Path("unused"), dict(clips=1), vocabulary_size=289)

    def test_fitting_checks_free_running_complete_sequences_in_both_directions(self):
        expected = [
            encode_events([(0.0, -100), (1.0, 1)], 2, vocabulary_size=289),
            encode_events([(0.0, 1), (1.0, -100)], 2, vocabulary_size=289),
        ]

        class Scripted(nn.Module):
            def __init__(self):
                super().__init__()
                self.n_labels = 289
                self.position_emb_dec = SimpleNamespace(pos_table=torch.zeros(1, 512, 1))
                self.initial_prefixes = []

            def enc_embedding(self, spec_seq):
                return spec_seq

            def _encoding(self, features):
                return features

            def dec_embedding(self, dec_seq):
                if dec_seq.shape[1] == 1:
                    self.initial_prefixes.append(dec_seq.tolist()[0])
                return dec_seq

            def _decoding(self, memory, prefix):
                logits = torch.zeros(1, prefix.shape[1], 289)
                sequence = expected[int(memory[0, 0, 0])]
                logits[0, -1, sequence[prefix.shape[1]]] = 10
                return prefix, logits

        model = Scripted()
        features = torch.stack((torch.zeros(21, 144), torch.ones(21, 144)))
        results = fitted_sequences(model, features, expected, 2, vocabulary_size=289)
        self.assertTrue(all(row["exact_match"] and not row["forced_stop"] for row in results))
        self.assertEqual(model.initial_prefixes, [[286], [286]])
        self.assertEqual(results[0]["intervals"], [(0.0, 1.0, -100), (1.0, 2, 1)])
        wrong = [expected[1], expected[0]]
        results = fitted_sequences(model, features, wrong, 2, vocabulary_size=289)
        self.assertTrue(all(not row["exact_match"] for row in results))


if __name__ == "__main__":
    unittest.main()
