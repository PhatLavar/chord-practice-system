import unittest
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from acr.data.event_tokens import LABELS, SOS, EOS, PAD, allowed_next, vocabulary
from acr.data.event_tokens import encode_events, decode_events
from acr.models.ted import greedy_tokens, verify_source


class EventTokenContract(unittest.TestCase):
    def test_unknown289_is_explicit_and_preserves_template288(self):
        labels, sos, eos, pad = vocabulary(289)
        self.assertEqual((len(labels), sos, eos, pad), (289, 286, 287, 288))
        self.assertEqual(labels[285], "<quality>X")
        self.assertEqual(vocabulary(288), (LABELS, SOS, EOS, PAD))
        for label in [-100, *range(169)]:
            tokens = encode_events([(0.0, label)], 1.0, vocabulary_size=289)
            self.assertEqual(
                decode_events(tokens + [pad], 1.0, vocabulary_size=289), [(0.0, 1.0, label)]
            )
        self.assertEqual(
            encode_events([(0.0, -100)], 1, vocabulary_size=289), [286, 0, 269, 285, 287]
        )
        with self.assertRaises(ValueError):
            encode_events([(0.0, -100)], 1.0)
        with self.assertRaises(ValueError):
            vocabulary(True)
        for size in (287, 290):
            with self.assertRaises(ValueError):
                vocabulary(size)
        for root, quality in ((257, 285), (269, 270)):
            with self.assertRaises(ValueError):
                decode_events([286, 0, root, quality, 287], 1, vocabulary_size=289)

    def test_unknown289_greedy_uses_matching_ids_and_no_gold_prefix(self):
        target = encode_events([(0.0, -100), (0.4, 0)], 1.0, vocabulary_size=289)
        self.assertEqual(allowed_next([286, 0, 269], 1, vocabulary_size=289), [284, 285])
        self.assertNotIn(285, allowed_next([286, 0, 257], 1, vocabulary_size=289))

        class Scripted(nn.Module):
            def __init__(self):
                super().__init__()
                self.n_labels = 289
                self.position_emb_dec = SimpleNamespace(pos_table=torch.zeros(1, 512, 1))
                self.prefixes = []

            def enc_embedding(self, spec_seq):
                return spec_seq

            def _encoding(self, features):
                return features

            def dec_embedding(self, dec_seq):
                self.prefixes.append(dec_seq.tolist()[0])
                return dec_seq

            def _decoding(self, memory, prefix):
                logits = torch.zeros(1, prefix.shape[1], 289)
                logits[0, -1, 288] = 1000
                logits[0, -1, target[prefix.shape[1]]] = 100
                return prefix, logits

        model = Scripted()
        result = greedy_tokens(model, torch.ones(1, 11, 144), 1.0, vocabulary_size=289)
        self.assertEqual(result, dict(tokens=target, forced_stop=False))
        self.assertEqual(model.prefixes[0], [286])
        with self.assertRaisesRegex(ValueError, "vocabulary sizes differ"):
            greedy_tokens(model, torch.ones(1, 11, 144), 1.0)

    def test_changed_external_source_is_rejected_before_execution(self):
        manifest = json.loads(Path("reports/baselines/ted-source.json").read_text(encoding="utf-8"))
        with patch("acr.models.ted.subprocess.check_output", return_value="wrong-revision"):
            with self.assertRaisesRegex(ValueError, "pinned author revision"):
                verify_source(Path("unused-checkout"))

        with patch("acr.models.ted.subprocess.check_output", return_value=manifest["commit"]):
            with patch("acr.models.ted.Path.read_bytes", return_value=b"changed source"):
                with self.assertRaisesRegex(ValueError, "source changed"):
                    verify_source(Path("unused-checkout"))

    def test_all_supported_chords_and_N_roundtrip(self):
        self.assertEqual(len(LABELS), 288)
        self.assertEqual(
            [LABELS[index] for index in (0, 256, 257, 269, 270, 284, SOS, EOS, PAD)],
            ["<time 0.0>", "<time 25.6>", "C", "N", "maj", "<quality>N", "<sos>", "<eos>", "<pad>"],
        )
        for label in range(169):
            tokens = encode_events([(0.0, label)], 2.0)
            self.assertEqual(decode_events(tokens + [PAD, PAD], 2.0), [(0.0, 2.0, label)])

    def test_time_grid_and_complete_coverage(self):
        tokens = encode_events([(0.0, 1), (0.34, 15), (1.46, 0)], 2.03)
        self.assertEqual(
            decode_events(tokens, 2.03), [(0.0, 0.3, 1), (0.3, 1.5, 15), (1.5, 2.03, 0)]
        )
        for events in ([(0.1, 1)], [(0.0, -100)], [(0.0, 1), (0.04, 2)], [(0.0, 1), (2.0, 2)], []):
            with self.assertRaises(ValueError):
                encode_events(events, 2.0)

    def test_malformed_sequences_are_rejected(self):
        good = encode_events([(0.0, 1)], 2.0)
        invalid = [
            good[:-1],
            [SOS, EOS],
            [SOS, 0, 257, EOS],
            [SOS, 0, 269, 270, EOS],
            [SOS, 0, 257, 284, EOS],
            [SOS, 1, 257, 270, EOS],
            [SOS, 0, 257, 270, 0, 257, 271, EOS],
            good + [0],
            [SOS, 0.0, 257, 270, EOS],
        ]
        for tokens in invalid:
            with self.assertRaises(ValueError):
                decode_events(tokens, 2.0)

    def test_greedy_has_no_gold_prefix_and_masks_invalid_choices(self):
        target = encode_events([(0.0, 0)], 2.0)

        class Scripted(nn.Module):
            def __init__(self):
                super().__init__()
                self.position_emb_dec = SimpleNamespace(pos_table=torch.zeros(1, 512, 1))
                self.prefixes = []

            def enc_embedding(self, spec_seq):
                return spec_seq

            def _encoding(self, features):
                return features

            def dec_embedding(self, dec_seq):
                self.prefixes.append(dec_seq.tolist()[0])
                return dec_seq

            def _decoding(self, memory, prefix):
                logits = torch.zeros(1, prefix.shape[1], 288)
                logits[0, -1, PAD] = 1000
                logits[0, -1, target[prefix.shape[1]]] = 100
                return prefix, logits

        model = Scripted()
        model.train()
        result = greedy_tokens(model, torch.ones(1, 21, 144), 2.0)
        self.assertEqual(result, dict(tokens=target, forced_stop=False))
        self.assertEqual(model.prefixes[0], [SOS])
        self.assertTrue(model.training)
        self.assertEqual(decode_events(result["tokens"], 2.0), [(0.0, 2.0, 0)])

    def test_token_limit_closes_complete_event_and_reports_truncation(self):
        class AlwaysTime(nn.Module):
            def __init__(self):
                super().__init__()
                self.position_emb_dec = SimpleNamespace(pos_table=torch.zeros(1, 512, 1))

            def enc_embedding(self, spec_seq):
                return spec_seq

            def _encoding(self, features):
                return features

            def dec_embedding(self, dec_seq):
                return dec_seq

            def _decoding(self, memory, prefix):
                return prefix, torch.zeros(1, prefix.shape[1], 288)

        result = greedy_tokens(AlwaysTime(), torch.ones(1, 21, 144), 2.0, max_tokens=8)
        self.assertTrue(result["forced_stop"])
        intervals = decode_events(result["tokens"], 2.0)
        self.assertEqual([start for start, _, _ in intervals], [0.0, 0.1])
        self.assertEqual(intervals[-1][1], 2.0)
        self.assertLessEqual(len(result["tokens"]), 8)


if __name__ == "__main__":
    unittest.main()
