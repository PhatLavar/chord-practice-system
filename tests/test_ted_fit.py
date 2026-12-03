from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from acr.data.event_tokens import encode_events
from acr.experiments.baselines.ted_check import fitting_pair, fitted_sequences, select_clips
from acr.experiments.baselines.ted_fit import select_rows, generated_sequences


class UnknownSequenceFit(unittest.TestCase):
    def test_lr_notebook_preserves_cap_failure_and_runs_independent_candidate(self):
        import ast
        import copy
        import json
        import tempfile
        import subprocess
        import numpy as np
        from acr.data.guitarset.cqt import digest

        notebook = json.loads(Path("notebooks/baselines/b07_ted_swd_long_fit_lr.ipynb").read_text())
        configs = {
            name: json.loads(Path(path).read_text())
            for name, path in {
                "lr1e5": "configs/baselines/ted-swd-long-fit.json",
                "lr3e5": "configs/baselines/ted-swd-long-fit-lr3e5.json",
            }.items()
        }
        changed = copy.deepcopy(configs["lr1e5"])
        changed["training"]["learning_rate"] = 3e-5
        self.assertEqual(changed, configs["lr3e5"])
        with tempfile.TemporaryDirectory() as directory:
            working = Path(directory)
            experiment, cache = working / "run", working / "cache"
            experiment.mkdir()
            cache.mkdir()
            (cache / "metadata.json").write_text("{}")
            tokens = encode_events([(0.0, 1)], 25.6, vocabulary_size=289)
            selected = [dict(recording=f"train-{i}", crop=0, tokens=tokens) for i in range(4)]
            calls = []

            def launch(command):
                folder = Path(command[command.index("--output") + 1])
                name = folder.name
                calls.append(name)
                folder.mkdir()
                passed = name == "lr3e5"
                generated = [
                    dict(tokens=list(tokens), exact_match=True, forced_stop=False) for _ in range(4)
                ]
                if not passed:
                    generated[-1]["tokens"][3] = 271
                    generated[-1]["exact_match"] = False
                updates = 25 if passed else 300
                history = [
                    dict(
                        update=updates, free_running_exact_matches=4 if passed else 3, passed=passed
                    )
                ]
                (folder / "selection.json").write_text(json.dumps(selected))
                (folder / "history.json").write_text(json.dumps(history))
                (folder / "diagnostic.pt").write_bytes(b"model")
                report = dict(
                    config=configs[name],
                    protocol="ted-swd-long-fit-v1",
                    device="cuda",
                    cache_metadata_sha256=digest(cache / "metadata.json"),
                    checkpoint_sha256=digest(folder / "diagnostic.pt"),
                    rows=selected,
                    history=history,
                    generated=generated,
                    fit_passed=passed,
                    updates=updates,
                    initial_state_sha256="same-fresh-init",
                    final_state_sha256=name,
                    elapsed_seconds=1.0,
                )
                (folder / "verification.json").write_text(json.dumps(report))
                return SimpleNamespace(returncode=0 if passed else 1)

            scope = dict(
                Path=Path,
                json=json,
                experiment=experiment,
                cache=cache,
                selected=selected,
                configs=configs,
                paths={name: Path(name) for name in configs},
                sys=SimpleNamespace(executable="python"),
                subprocess=SimpleNamespace(run=launch, check_output=subprocess.check_output),
                torch=SimpleNamespace(
                    __version__="test",
                    cuda=SimpleNamespace(
                        is_available=lambda: True, get_device_name=lambda i: "test"
                    ),
                ),
                numpy=np,
                load_cache=lambda *a: None,
                digest=digest,
                hashlib=__import__("hashlib"),
            )
            source = "".join(notebook["cells"][4]["source"])
            exec(compile(source, "lr-pair", "exec"), scope)
            self.assertEqual(calls, ["lr1e5", "lr3e5"])
            self.assertFalse(scope["comparison"]["lr1e5"]["fit_passed"])
            self.assertTrue(scope["comparison"]["lr3e5"]["fit_passed"])
            scope["RUN_TAG"] = "run"

            class LocalArchive(ast.NodeTransformer):
                def visit_Constant(self, node):
                    if node.value == "/kaggle/working":
                        node.value = str(working)
                    return node

            exported = compile(
                ast.fix_missing_locations(
                    LocalArchive().visit(ast.parse("".join(notebook["cells"][-1]["source"])))
                ),
                "lr-export",
                "exec",
            )
            exec(exported, scope)
            self.assertTrue((working / "run-results.zip").exists())
            (experiment / "lr1e5/diagnostic.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                scope["validate_fit"]("lr1e5")

    def test_long_fit_selection_uses_only_rich_train_crops_from_distinct_works(self):
        tokens = encode_events(
            [(float(i), 1 + (i % 3) * 14 + i % 2) for i in range(9)], 25.6, vocabulary_size=289
        )
        rows = [
            dict(
                recording=f"Schubert_D911-{i:02}_{p}",
                crop=0,
                partition="train",
                duration=25.6,
                tokens=tokens,
                feature=i,
            )
            for i in range(1, 7)
            for p in ("HU33", "SC06")
        ]
        invalid = dict(rows[0], recording="Schubert_D911-99_HU33", partition="validation")
        selection = select_rows(rows + [invalid], 20261119)
        self.assertEqual(selection, select_rows(list(reversed(rows)) + [invalid], 20261119))
        self.assertEqual(len({r["recording"].split("_")[1] for r in selection}), 4)
        self.assertTrue(all(r["partition"] == "train" for r in selection))
        with self.assertRaisesRegex(ValueError, "four distinct"):
            select_rows(rows[:2], 20261119)

    def test_long_fit_decodes_more_than_32_tokens_without_gold_prefix(self):
        import numpy as np
        from unittest.mock import patch

        tokens = encode_events(
            [(float(i), 1 + (i % 3) * 14) for i in range(12)], 25.6, vocabulary_size=289
        )
        rows = [dict(recording="train", crop=0, feature=0, duration=25.6, tokens=tokens)]
        with patch(
            "acr.experiments.baselines.ted_fit.greedy_tokens",
            return_value=dict(tokens=tokens, forced_stop=False),
        ) as decoder:
            result = generated_sequences(
                None, np.zeros((1, 257, 144), dtype=np.float32), rows, "cpu"
            )
        self.assertTrue(result[0]["exact_match"])
        self.assertGreater(len(tokens), 32)
        self.assertEqual(decoder.call_args.kwargs["max_tokens"], 512)
        self.assertNotIn("prefix", decoder.call_args.kwargs)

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
