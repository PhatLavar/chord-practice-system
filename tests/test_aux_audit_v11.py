"""Known-answer tests for the AUX-AUDIT-v1.1 rules: C1, J1-J4, G1-G3, merge and session."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from acr.data.auxaudit import blocks
from acr.data.auxaudit import progression as pg
from acr.data.auxaudit.timing import first_chord_class, span_max_db, split_initial
from acr.experiments.auxaudit import amend
from acr.experiments.auxaudit.common import load

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/auxaudit/aux-audit-v1.1.json"


class TimingTests(unittest.TestCase):
    def test_c1_splits_boundaries_closer_than_one_hop(self):
        # 512 / 16000 = 0.032 s.
        kept, initial = split_initial([0.0, 0.03, 0.032, 2.0], 16000)
        self.assertEqual(kept, [0.032, 2.0])
        self.assertEqual(initial, [0.0, 0.03])

    def test_span_max_db_uses_frame_starts(self):
        db = np.array([-50.0, -45.0, -10.0, -60.0])
        # hop 512 at 512 Hz: frame i starts at i s.
        self.assertEqual(span_max_db(db, 512, 0.0, 2.0), -45.0)
        self.assertEqual(span_max_db(db, 512, 1.0, 3.0), -10.0)
        self.assertIsNone(span_max_db(db, 512, 9.0, 10.0))

    def test_j4_classes(self):
        hop = 0.032
        # Audible from the start, detector found nothing near t = 0 -> D.
        self.assertEqual(first_chord_class(0.0, hop, True, -2.0, -2.0, -40.0, False), "D")
        # First chord span entirely below -40 dB although MIDI plays -> R.
        self.assertEqual(first_chord_class(0.0, hop, True, -55.0, -50.0, -40.0, False), "R")
        # Onset found near the start: not a detector miss -> U.
        self.assertEqual(first_chord_class(0.0, hop, True, -2.0, -2.0, -40.0, True), "U")
        # First cluster not at the clip start -> U.
        self.assertEqual(first_chord_class(2.0, hop, True, -2.0, -2.0, -40.0, False), "U")


class ProgressionTests(unittest.TestCase):
    def test_numeral_roots(self):
        expected = {"I": 0, "i": 0, "i#": 1, "#i": 1, "triV": 1, "ii": 2, "ii#": 3, "iii": 4}
        expected.update({"IV7": 5, "V": 7, "V#": 8, "VI": 9, "vi": 9, "VI7": 9})
        for token, value in expected.items():
            self.assertEqual(pg.numeral_root(token), value, token)
        self.assertIsNone(pg.numeral_root("bVII"))
        self.assertEqual(pg.numerals("ii-V-I-maj"), ["ii", "V", "I"])
        self.assertEqual(pg.numerals("I-IV7-iii-VI7"), ["I", "IV7", "iii", "VI7"])

    def test_clusters_start_relative_gap_and_last_note_off(self):
        notes = [
            (0.0, 2.0, 60),
            (0.03, 2.0, 64),
            (0.05, 1.5, 67),  # exactly 50 ms after the cluster start: same cluster
            (0.06, 2.0, 72),  # 60 ms after the cluster start: new cluster
            (2.0, 3.5, 62),
            (2.01, 3.9, 65),
        ]
        spans = pg.chord_spans(notes, 0.05)
        self.assertEqual(
            [(s, e, len(g)) for s, e, g in spans],
            [
                (0.0, 0.06, 3),
                (0.06, 2.0, 1),
                (2.0, 3.9, 2),
            ],
        )

    def test_template_candidates_and_d3_agree(self):
        self.assertEqual(pg.candidates(frozenset({0, 4, 7})), [(0, "maj")])
        d_min7 = frozenset({2, 5, 9, 0})  # D F A C = D:min7 = F:maj6
        self.assertEqual(sorted(pg.candidates(d_min7)), [(2, "min7"), (5, "maj6")])
        # Bass D, numeral D -> D:min7.
        self.assertEqual(pg.resolve(d_min7, 50, 2), (2, "min7", "tie-bass-agrees"))
        # Bass F (Dm7/F) is a candidate root but the numeral root is D -> veto (never F:maj6).
        self.assertEqual(pg.resolve(d_min7, 53, 2), (None, None, "tie-numeral-veto"))
        # Bass A is no candidate root -> X.
        self.assertEqual(pg.resolve(d_min7, 57, 2), (None, None, "tie-bass-not-candidate"))
        # Unknown numeral vetoes ties.
        self.assertEqual(pg.resolve(d_min7, 50, None), (None, None, "tie-numeral-veto"))
        # Unique matches ignore the numeral.
        self.assertEqual(pg.resolve(frozenset({0, 4, 7}), 64, 7), (0, "maj", "unique"))
        self.assertEqual(pg.resolve(frozenset({0, 1, 2}), 60, 0), (None, None, "no-template"))

    def test_label_clip_counts_and_labels(self):
        # Key C, 'ii-V': Dm7 root position, then G7 with B in the bass.
        notes = [(0.0, 2.0, p) for p in (50, 53, 57, 60)] + [
            (2.0, 4.0, p) for p in (47, 53, 55, 62)
        ]
        clip = pg.label_clip(notes, "C", "ii-V")
        self.assertTrue(clip["count_ok"])
        self.assertEqual([s["label"] for s in clip["spans"]], ["D:min7", "G:7/3"])
        self.assertEqual([s["relative"] for s in clip["spans"]], [2, 7])
        bad = pg.label_clip(notes, "C", "ii-V-I-maj")
        self.assertFalse(bad["count_ok"])
        self.assertEqual((bad["clusters"], bad["numerals"], bad["spans"]), (2, 3, []))


class BlockTests(unittest.TestCase):
    def test_g1_exact_then_subset(self):
        self.assertEqual(blocks.g1_candidates("maj", frozenset({0, 4, 7})), ([0], "exact"))
        self.assertEqual(blocks.g1_candidates("maj", frozenset({0, 4, 7, 11})), ([0], "subset"))
        self.assertEqual(blocks.g1_candidates("maj", frozenset({0, 4})), ([], "none"))
        self.assertEqual(blocks.g1_candidates("aug", frozenset({0, 4, 8}))[0], [0, 4, 8])
        self.assertEqual(blocks.block_size("dim"), 13)
        self.assertEqual(blocks.block_size("hdim7"), 12)

    def test_positions(self):
        windows = [0, 1, 2, 4, 5]
        self.assertEqual(
            blocks.positions_by_order(windows, 2), [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)]
        )
        self.assertEqual(
            blocks.positions_by_window(windows, 2), [(0, 0), (0, 1), (1, 0), (2, 0), (2, 1)]
        )
        self.assertEqual(
            blocks.positions_by_pause(windows), [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
        )

    def test_block_start_tie_break_and_share(self):
        positions = [(0, i) for i in range(5)]
        # Roots 3,4,?,6 then an off-pattern unique root 0; chord 2 is a tie {5, 9}.
        candidates = [[3], [4], [5, 9], [6], [0]]
        starts = blocks.block_starts(candidates, positions)
        self.assertEqual(starts, {0: 3})
        resolved = blocks.g2_roots("maj", candidates, positions, starts)
        self.assertEqual(
            resolved, [(3, "unique"), (4, "unique"), (5, "block"), (6, "unique"), (0, "unique")]
        )
        roots = [r for r, _ in resolved]
        self.assertEqual(blocks.pattern_share(roots, positions, starts, [1.0] * 5), (4.0, 5.0))
        # aug always X; no candidate -> X; a tie outside the pattern stays X.
        self.assertEqual(blocks.g2_roots("aug", [[0]], [(0, 0)], {0: 0}), [(None, "aug-stays-x")])
        self.assertEqual(blocks.g2_roots("maj", [[]], [(0, 0)], {0: 0}), [(None, "no-candidate")])
        self.assertEqual(
            blocks.g2_roots("maj", [[1, 2]], [(0, 0)], {0: 5}), [(None, "tie-unresolved")]
        )
        # A modal tie leaves the block start undefined.
        self.assertEqual(blocks.block_starts([[0], [5]], [(0, 0), (0, 1)]), {0: None})

    def test_bass_constancy(self):
        roots = [0, 1, 2, None]
        basses = [4, 5, 9, 0]  # intervals 4, 4, 7
        self.assertEqual(blocks.bass_constancy(roots, [(0, 0)] * 4, basses), (2, 3))


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.cfg = dict(
            protocol="aux-audit-v1.1",
            thresholds=dict(A7_frame_tolerance=1, A8_min_agree=8),
            layout=dict(
                kaggle_input=(self.root / "input.zip").as_posix(),
                aam_results=(self.root / "aam").as_posix(),
                reports=(self.root / "{dataset}").as_posix(),
            ),
        )
        audio = {"aam/01.mp3": b"a1", "jazznet/01.wav": b"j1"}
        self.manifest = dict(
            protocol="aux-audit-v1.1",
            datasets=["aam", "jazznet"],
            files=[
                dict(dataset=m.split("/")[0], member=m, sha256=hashlib.sha256(b).hexdigest())
                for m, b in audio.items()
            ],
        )
        self.text = amend.manifest_text(self.manifest).encode()
        with zipfile.ZipFile(self.root / "input.zip", "w") as archive:
            archive.writestr(f"{amend.INPUT_NAME}/manifest.json", self.text)
        for dataset in ("aam", "jazznet"):
            folder = self.root / dataset
            folder.mkdir()
            status = dict.fromkeys(["A0", "A1", "A2", "A3", "A5", "A6"], "pass")
            status.update(A4="mask", A7="pending", A8="pending")
            (folder / "checks.json").write_text(
                json.dumps(dict(status=status, stopped_at=None, masks_triggered=["m"])),
                encoding="utf-8",
            )
            (folder / "nnls_probe.json").write_text('{"status": "pending"}', encoding="utf-8")
        answers = ["agree"] * 8 + ["disagree", "unsure"]
        write_csv(
            self.root / "aam/listening.csv", [dict(item=i, answer=a) for i, a in enumerate(answers)]
        )

    def tearDown(self):
        self.directory.cleanup()

    def results(self, name="r.zip", manifest=None, commit="abc", ok=True):
        path = self.root / name
        with zipfile.ZipFile(path, "w") as archive:
            base = amend.RESULTS_ROOT
            archive.writestr(f"{base}/manifest.json", manifest or self.text)
            archive.writestr(f"{base}/run.json", json.dumps(dict(commit=commit)))
            for item in self.manifest["files"]:
                row = dict(item, extraction_ok=ok, finite=True, non_negative=True, frames_ok=True)
                record = dict(status="pass", smoke=False, probes=[row])
                archive.writestr(
                    f"{base}/full/out/nnls_probe-{item['dataset']}.json", json.dumps(record)
                )
        return path

    def test_merge_writes_a7_and_a8(self):
        path = self.results()
        result = amend.merge(self.cfg, path, commit_of_tag=lambda: "abc")
        self.assertEqual(
            result["decisions"],
            dict(
                aam="ADMIT-WITH-MASK (candidate for a later training protocol)",
                jazznet="pending (A7/A8 not yet returned)",
            ),
        )
        aam = json.loads((self.root / "aam/checks.json").read_text(encoding="utf-8"))
        self.assertEqual(
            (aam["status"]["A7"], aam["status"]["A8"], aam["A8_agree"]), ("pass", "pass", 8)
        )
        record = json.loads((self.root / "jazznet/nnls_probe.json").read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "pass")
        # Re-merging the same ZIP is idempotent.
        amend.merge(self.cfg, path, commit_of_tag=lambda: "abc")

    def test_merge_refusals(self):
        with self.assertRaises(ValueError):
            amend.merge(self.cfg, self.results(commit="other"), commit_of_tag=lambda: "abc")
        with self.assertRaises(ValueError):
            amend.merge(self.cfg, self.results(manifest=b"{}\n"), commit_of_tag=lambda: "abc")
        with self.assertRaises(ValueError):
            amend.merge(self.cfg, self.results(), commit_of_tag=lambda: None)
        amend.merge(self.cfg, self.results(), commit_of_tag=lambda: "abc")
        # A different non-pending result is never overwritten.
        with self.assertRaises(FileExistsError):
            amend.merge(self.cfg, self.results("bad.zip", ok=False), commit_of_tag=lambda: "abc")

    def test_extraction_failure_rejects(self):
        amend.merge(self.cfg, self.results(ok=False), commit_of_tag=lambda: "abc")
        checks = json.loads((self.root / "jazznet/checks.json").read_text(encoding="utf-8"))
        self.assertEqual(
            (checks["stopped_at"], checks["mechanical_decision_so_far"]), ("A7", "REJECT")
        )

    def test_a8_status(self):
        sheet = self.root / "s.csv"
        write_csv(sheet, [dict(answer="agree")] * 7 + [dict(answer="disagree")] * 3)
        self.assertEqual(amend.a8_status(sheet, 8), ("fail", 7))
        write_csv(sheet, [dict(answer="agree")] * 9 + [dict(answer="")])
        self.assertEqual(amend.a8_status(sheet, 8), ("pending", None))
        self.assertEqual(amend.a8_status(self.root / "none.csv", 8), ("pending", None))


class ProbeNameTests(unittest.TestCase):
    def test_v11_input_name_and_results_extras(self):
        from acr.experiments.auxaudit.probe import export, install

        audio = b"fake"
        manifest = dict(
            files=[dict(dataset="d", member="d/01.wav", sha256=hashlib.sha256(audio).hexdigest())]
        )
        text = amend.manifest_text(manifest).encode()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "in").mkdir()
            with zipfile.ZipFile(root / "in" / (amend.INPUT_NAME + ".zip"), "w") as archive:
                archive.writestr(f"{amend.INPUT_NAME}/manifest.json", text)
                archive.writestr(f"{amend.INPUT_NAME}/d/01.wav", audio)
            folder, _ = install(
                root / "in",
                root / "work/full/input",
                hashlib.sha256(text).hexdigest(),
                amend.INPUT_NAME,
            )
            out = root / "work/full/out"
            out.mkdir()
            (out / "nnls_probe-d.json").write_text("{}", encoding="utf-8")
            (root / "run.json").write_text('{"commit": "abc"}', encoding="utf-8")
            name = amend.RESULTS_ROOT + ".zip"
            result = export(
                root / "work",
                root / name,
                name,
                [(folder / "manifest.json", "manifest.json"), (root / "run.json", "run.json")],
            )
            with zipfile.ZipFile(result) as archive:
                self.assertEqual(archive.read(f"{amend.RESULTS_ROOT}/manifest.json"), text)
                self.assertIn(
                    f"{amend.RESULTS_ROOT}/full/out/nnls_probe-d.json", archive.namelist()
                )
            with self.assertRaises(ValueError):
                export(root / "work", root / name, name)


class ConfigTests(unittest.TestCase):
    def test_v11_config_pins_and_merges_base(self):
        cfg = load(CONFIG)
        self.assertEqual(
            cfg["locked"]["protocol_sha256"],
            "8c71538ef8221a0fbaa4a1b21d36d256a04988f26e3ded127199da03cf70cd6e",
        )
        self.assertEqual(
            cfg["locked"]["amends_protocol_sha256"],
            "6383ee3a3d12139be28834a10538f2aa8c148693575dd5bb4384c9dc7ab7c1b1",
        )
        self.assertIn("jazznet", cfg["datasets"])
        self.assertEqual(
            (cfg["seed"], cfg["probe_seed_j3"], cfg["session_seed"]), (20261221, 20261222, 20261222)
        )
        # Only the read-only v1 data folders live under data/raw/aux; nothing new is named 'aux'.
        for key, value in cfg["layout"].items():
            if key not in ("archives", "unpacked", "unpack_records"):
                self.assertNotIn("aux", Path(value).parts, key)

    def test_threshold_drift_is_refused(self):
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        cfg["thresholds"]["A5_min_boundary_hit_fraction"] = 0.8
        cfg["base_config"]["path"] = (ROOT / cfg["base_config"]["path"]).as_posix()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "c.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                load(path)

    def test_package_refuses_foreign_or_existing_output(self):
        cfg = load(CONFIG)
        with self.assertRaises(ValueError):
            amend.package(cfg, "runs/exports/other.zip")

    def test_decide(self):
        summary = dict(status=dict(A0="pass", A7="pass", A8="pass"), masks_triggered=[])
        self.assertTrue(amend.decide(summary)["mechanical_decision_so_far"].startswith("ADMIT ("))


if __name__ == "__main__":
    unittest.main()
