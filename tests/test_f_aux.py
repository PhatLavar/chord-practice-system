"""F-AUX-v1: known answers for masks, joining, losses, streams, verdict and protected data."""

from collections import Counter
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
import soundfile as sf
import torch

from acr.common.io import read_json, write_json
from acr.data import chroma
from acr.data.clip_cache import (
    FRAME_SECONDS,
    ClipWindows,
    frame_times,
    label_frames,
    mask_empty_input,
    pack,
    resolve_duplicates,
    section_sha256,
)
from acr.data.windows import Windows
from acr.experiments.f_aux import cache, check, run, score, toy
from acr.experiments.f_aux.protocol import ARMS, PLAN, load_plan, refuse_protected
from acr.models.btc import project_to_btc
from acr.training import btc
from acr.training.two_stream import optimizer_step

ROOT = Path(__file__).resolve().parents[1]


def small_model(seed=1):
    cfg = run.model_config(load_plan(), seed)
    cfg["model"].update(num_layers=1)
    return btc.initialize(cfg, "cpu")


class Config(unittest.TestCase):
    def test_locked_numbers_are_enforced(self):
        plan = load_plan()
        self.assertEqual(
            plan["locked"]["protocol_notes"][0]["sha256"],
            "7ac4570144982d82e92b54401e5000caaff4521a8b7cf5444423d90485c6bec7",
        )
        for section, key, value in (
            ("extra", "extra_weight", 0.3),
            ("training", "updates", 3000),
            ("decision", "effect", 0.5),
            ("auxiliary", "midi_cap", 116),
            ("auxiliary", "empty_input", None),
        ):
            changed = copy.deepcopy(plan)
            changed[section][key] = value
            with tempfile.TemporaryDirectory() as folder, self.subTest(key=key):
                path = Path(folder) / "plan.json"
                write_json(path, changed)
                with self.assertRaisesRegex(ValueError, key):
                    load_plan(path)

    def test_frozen_f_recipe(self):
        cfg = run.model_config(load_plan(), 20261119)
        model, training = cfg["model"], cfg["training"]
        self.assertEqual(
            [model[k] for k in ("feature_size", "timestep", "num_chords", "num_layers")],
            [24, 108, 170, 8],
        )
        self.assertEqual([model["hidden_size"], model["num_heads"]], [128, 4])
        self.assertEqual(training["betas"], [0.9, 0.98])
        self.assertEqual([training["eps"], training["weight_decay"]], [1e-9, 0.0])


class Masks(unittest.TestCase):
    def test_labels_follow_segments_and_audit_hops(self):
        rate, hops = 16000, 63  # one hop = 32 ms
        keep = np.ones(hops, dtype=bool)
        keep[:3] = False  # before the onset at 96 ms
        keep[30:] = False  # below -40 dB from 0.96 s on
        times = frame_times(22)
        y = label_frames(times, [(0.0, 0.5, 5), (0.5, 2.0, 9)], keep, rate)
        expected = [
            -100 if t < 0.096 or t >= 0.96 else (5 if t < 0.5 else 9) for t in times.tolist()
        ]
        self.assertEqual(y.tolist(), expected)
        self.assertNotIn(0, y)

    def test_frames_after_the_mask_and_no_chord_labels(self):
        y = label_frames(frame_times(5), [(0.0, 9.0, 1)], np.ones(4, dtype=bool), 44100)
        self.assertEqual(y.tolist(), [1, -100, -100, -100, -100])
        with self.assertRaisesRegex(ValueError, "never N"):
            label_frames(frame_times(2), [(0.0, 1.0, 0)], np.ones(4, dtype=bool), 44100)

    def test_midi_cap_and_range_reasons_hide_only_their_chord(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.wav"
            sf.write(path, rng.normal(0, 0.1, 32000).astype(np.float32), 16000)
            segments = [
                dict(start=0.0, end=1.0, label=3, reason=""),
                dict(start=1.0, end=2.0, label=4, reason="midi cap"),
            ]
            clip = dict(clip="a", path=str(path), kind="progression", segments=segments)
            _, y, seconds = cache.label_clip((clip, -40.0))
        self.assertEqual(set(y.tolist()), {3, -100})
        self.assertEqual(int((y == 3).sum()), int(np.ceil(1.0 / FRAME_SECONDS)))
        self.assertAlmostEqual(seconds[1], 1.0, delta=0.033)

    def test_empty_input_loses_its_label_and_never_becomes_no_chord(self):
        x = np.zeros((5, 24), dtype=np.float32)
        x[1, 23] = 1e-30  # any nonzero value keeps the label
        x[2] = 0.5
        y = np.array([7, 8, 9, -100, 0])
        result, masked = mask_empty_input(x, y)
        self.assertEqual(result.tolist(), [-100, 8, 9, -100, -100])
        self.assertEqual(masked, 2)
        self.assertEqual(y.tolist(), [7, 8, 9, -100, 0])

    def test_same_audio_rules(self):
        audio = dict(a="1", b="1", c="2", d="2", e="3", f="4", g="4")
        labels = dict(a=5, b=6, c=7, d=7, e=8, f=9, g=9)
        kept, conflict, copies = resolve_duplicates(audio, labels, [["f", "g"]])
        self.assertEqual((kept, conflict, copies), (["c", "e"], ["a", "b", "f", "g"], ["d"]))


class Joining(unittest.TestCase):
    def test_pack_is_seeded_and_greedy(self):
        lengths = [33] * 7 + [60, 50]
        windows = pack(lengths, 3)
        self.assertEqual(windows, pack(lengths, 3))
        self.assertNotEqual(windows, pack(lengths, 4))
        self.assertEqual(sorted(i for w in windows for i in w), list(range(9)))
        sums = [sum(lengths[i] for i in w) for w in windows]
        self.assertLessEqual(max(sums), 108)
        for total, following in zip(sums, windows[1:]):
            self.assertGreater(total + lengths[following[0]], 108)
        with self.assertRaises(ValueError):
            pack([109], 1)

    def test_windows_join_after_extraction_and_pad_with_ignored_frames(self):
        x = np.arange(5 * 24, dtype=np.float32).reshape(5, 24)
        y = np.array([1, -100, 2, 3, 4])
        normal = dict(mean=1.0, std=2.0)
        data = ClipWindows(x, y, np.array([0, 2, 5]), [[1, 0]], normal)
        a, b = data[0]
        self.assertEqual(b[:6].tolist(), [2, 3, 4, 1, -100, -100])
        self.assertTrue((b[5:] == -100).all() and (a[:, 5:] == 0).all())
        np.testing.assert_allclose(a[:, 0], (x[2] - 1) / 2)
        self.assertEqual((a.shape, b.shape), ((24, 108), (108,)))


class Build(unittest.TestCase):
    """The real builder on stub clips: the v1.0.1 mask changes labels and nothing else."""

    def build(self, folder, empty):
        names = [f"c{i}" for i in range(9)]
        clips = {
            n: dict(
                clip=n,
                sha256=n,
                kind="progression" if i == 0 else "chord",
                path=n,
                segments=[dict(start=0.0, end=9.0, label=i + 1, reason="")],
                receipt_seconds=1.0,
            )
            for i, n in enumerate(names)
        }
        rng = np.random.default_rng(0)
        chroma_of = {n: rng.random((33, 24)).astype(np.float32) + 0.1 for n in names}
        for name, frames in empty.items():
            chroma_of[name][frames] = 0

        def labels(function, tasks, workers, label):
            return [(c["clip"], np.full(33, c["segments"][0]["label"]), [1.0]) for c, _ in tasks]

        plan = copy.deepcopy(load_plan())
        count = sum(len(range(33)[f]) for f in empty.values())
        plan["auxiliary"]["empty_input"]["masked_frames"] = dict(jazznet=count, guitar=count)
        with (
            mock.patch.object(cache, "load_plan", return_value=plan),
            mock.patch.object(cache, "check_tools"),
            mock.patch.object(cache, "verify_tools"),
            mock.patch.object(cache, "read_json", return_value={}),
            mock.patch.object(cache, "jazznet_clips", return_value=(clips, [])),
            mock.patch.object(cache, "guitar_clips", return_value=clips),
            mock.patch.object(cache, "pool_map", labels),
            mock.patch.object(cache, "extract_all", return_value=chroma_of),
        ):
            meta, summary = cache.build(output=folder)
        with np.load(folder / "jazznet.npz") as data:
            arrays = {k: data[k] for k in data.files}
        return meta, summary, arrays, read_json(folder / "windows.json")

    def test_mask_comes_after_packing(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            _, _, plain, windows = self.build(folder / "a", {})
            # c3 loses every label and stays; c5 loses its last three.
            masked = dict(c3=slice(0, 33), c5=slice(30, 33))
            meta, summary, arrays, again = self.build(folder / "b", masked)
        self.assertEqual(windows, again)
        self.assertEqual(plain["offsets"].tolist(), arrays["offsets"].tolist())
        changed = np.flatnonzero(plain["y"] != arrays["y"])
        self.assertEqual(changed.tolist(), [*range(99, 132), *range(195, 198)])
        self.assertTrue((arrays["y"][changed] == -100).all())
        self.assertEqual(summary["jazznet"]["empty_input_frames_masked"], 36)
        self.assertEqual(summary["jazznet"]["clips_left_without_label"], 1)
        self.assertEqual(meta["empty_input"]["masked_frames"], dict(jazznet=36, guitar=36))

    def test_window_without_any_label_stops_the_build(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "lost all its labels"):
                self.build(Path(folder) / "a", dict(c0=slice(0, 33)))


class Loss(unittest.TestCase):
    def batches(self):
        rng = np.random.default_rng(0)
        x = torch.from_numpy(rng.normal(size=(6, 24, 108)).astype(np.float32))
        y = torch.from_numpy(rng.integers(0, 169, (6, 108)))
        y[4:, 20:] = -100
        return (x[:4], y[:4]), (x[4:], y[4:])

    def test_single_stream_equals_the_existing_step(self):
        (x, y), _ = self.batches()
        first, optimizer = small_model()
        a = btc.optimizer_step(first, optimizer, x, y, 16)
        second, other = small_model()
        b = optimizer_step(second, other, [(1.0, x, y)], 16)
        self.assertEqual(a["loss"], b[0]["loss"])
        self.assertEqual(btc.state_hash(first), btc.state_hash(second))

    def test_each_stream_is_averaged_over_its_own_frames(self):
        songs, extra = self.batches()
        model, optimizer = small_model()
        model.eval()
        with torch.no_grad():
            expected = [
                float(
                    torch.nn.functional.cross_entropy(
                        model(x), project_to_btc(y), ignore_index=-100
                    )
                )
                for x, y in (songs, extra)
            ]
        reference = copy.deepcopy(model)
        optimizer_step(model, optimizer, [(0.8, *songs), (0.2, *extra)], 16)
        total = sum(
            w
            * torch.nn.functional.cross_entropy(reference(x), project_to_btc(y), ignore_index=-100)
            for w, (x, y) in zip((0.8, 0.2), (songs, extra))
        )
        total.backward()
        self.assertAlmostEqual(float(total.detach()), 0.8 * expected[0] + 0.2 * expected[1], 5)
        for p, q in zip(model.parameters(), reference.parameters()):
            if q.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4)

    def test_unlabelled_stream_is_refused(self):
        (x, y), _ = self.batches()
        model, optimizer = small_model()
        with self.assertRaisesRegex(ValueError, "no supervised frame"):
            optimizer_step(model, optimizer, [(0.8, x, y), (0.2, x, y * 0 - 100)], 16)


class Streams(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load_plan()
        cls.songs = {c: Windows(s, 108, 0) for c, s in toy.songs()["train"].items()}
        cls.clips = toy.clips()

    def test_real_run_budgets_and_shared_draws(self):
        settings = run.settings_for(self.plan, False)
        seed = self.plan["seeds"][0]
        streams = {
            a: run.planned_streams(self.plan, a, seed, self.songs, self.clips, settings)
            for a in ARMS
        }
        self.assertEqual(len({s["songs"] for s in streams.values()}), 1)
        self.assertIsNone(streams["C0"]["extra"])
        self.assertEqual(streams["M"]["extra"], streams["P"]["extra"])
        self.assertNotEqual(streams["M"]["extra"], streams["C1"]["extra"])
        other = run.planned_streams(self.plan, "M", seed + 1, self.songs, self.clips, settings)
        self.assertNotEqual(other["songs"], streams["M"]["songs"])

    def test_batch_proportions(self):
        seed = self.plan["seeds"][0]
        song = run.song_sampler(self.plan, seed, self.songs).draw(16)
        self.assertEqual(Counter(c for c, _ in song), dict(guitarset=4, swd=4, billboard=8))
        replay = run.extra_sampler(self.plan, "C1", seed, self.songs, self.clips).draw(4)
        self.assertEqual(Counter(c for c, _ in replay), dict(guitarset=1, swd=1, billboard=2))
        mixed = run.extra_sampler(self.plan, "M", seed, self.songs, self.clips)
        clips = [d for _ in range(4) for d in mixed.draw(4)]
        self.assertEqual(Counter(c for c, _ in clips), dict(jazznet=12, guitar=4))

    def test_pretraining_batches_are_m_draws_in_order(self):
        seed = self.plan["seeds"][1]
        a = run.Stream(run.extra_sampler(self.plan, "M", seed, None, self.clips), self.clips)
        b = run.Stream(run.extra_sampler(self.plan, "P", seed, None, self.clips), self.clips)
        single = [a.batch(4) for _ in range(4)]
        x, y = b.batch(4, 4)
        torch.testing.assert_close(x, torch.cat([s[0] for s in single]))
        self.assertTrue(torch.equal(y, torch.cat([s[1] for s in single])))
        self.assertEqual(a.hash.hexdigest(), b.hash.hexdigest())


class Resume(unittest.TestCase):
    def test_stopped_run_needs_a_cause_and_is_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "1" / "M"
            output.mkdir(parents=True)
            write_json(output / "run.json", dict(status="failed", elapsed_seconds=7.0))
            with self.assertRaisesRegex(ValueError, "restart-cause"):
                run.set_aside(output, None)
            target = run.set_aside(output, "session ended")
            self.assertFalse(output.exists())
            self.assertEqual(read_json(target / "stop-cause.json")["cause"], "session ended")
            self.assertEqual(run.spent_seconds(folder), 7.0)

    def test_pairing_with_finished_arms(self):
        streams = dict(songs="s", extra="e")
        with tempfile.TemporaryDirectory() as folder:
            done = Path(folder) / "1" / "P"
            done.mkdir(parents=True)
            record = dict(status="complete", initial_state_sha256="w", streams=streams)
            write_json(done / "run.json", record)
            run.check_pairing(folder, 1, "M", "w", streams)
            for initial, drawn in (
                ("other", streams),
                ("w", dict(streams, songs="x")),
                ("w", dict(streams, extra="x")),
            ):
                with self.assertRaises(ValueError):
                    run.check_pairing(folder, 1, "M", initial, drawn)
            run.check_pairing(folder, 1, "C1", "w", dict(streams, extra="x"))


def matrix(**changes):
    """Three seeds of the verdict numbers; changes[arm] = {key: offset from C0}."""
    base = dict(tetrads=50.0, guitarset=40.0, swd=60.0, maj=78.0, min=50.0, dominant=3.0)
    base.update(sevenths_time=1.0, N=53.0)
    rows = {}
    for seed in (1, 2, 3):
        rows[seed] = {arm: dict(base) for arm in ARMS}
        for arm, offsets in changes.items():
            for key, offset in offsets.items():
                rows[seed][arm][key] += offset[seed - 1] if isinstance(offset, tuple) else offset
    return rows


class Verdict(unittest.TestCase):
    def decide(self, interval=(0.5, 2.0), arm="M", **changes):
        return score.decide(arm, matrix(**changes), list(interval), load_plan()["decision"])

    def test_verdict_table(self):
        cases = (
            ("PASS", dict(M=dict(tetrads=1.5))),
            ("NO USEFUL GAIN", dict(M=dict(tetrads=0.9))),
            ("NO USEFUL GAIN", dict(M=dict(tetrads=(3.5, 1.0, 0.0)))),  # one seed not above 0
            ("NO USEFUL GAIN", dict(M=dict(tetrads=1.5), interval=(-0.1, 2.0))),
            ("COMPUTE-ONLY", dict(M=dict(tetrads=1.5), C1=dict(tetrads=1.25))),
            ("NO USEFUL GAIN", dict(M=dict(tetrads=1.5), C1=dict(tetrads=0.75))),
            ("HARM", dict(M=dict(tetrads=-1.0))),
            ("HARM", dict(M=dict(tetrads=2.0, guitarset=-1.5))),
            ("HARM", dict(M=dict(tetrads=2.0, swd=-1.5))),
            ("HARM", dict(M=dict(tetrads=2.0, maj=-3.5))),
            ("HARM", dict(M=dict(tetrads=2.0, min=-3.5))),
            ("HARM", dict(M=dict(tetrads=2.0, dominant=-1.5))),
            ("HARM", dict(M=dict(tetrads=2.0, sevenths_time=-1.5))),
            ("HARM", dict(M=dict(tetrads=2.0, N=-3.5))),
            ("PASS", dict(M=dict(tetrads=2.0, N=-3.0, maj=-3.0, swd=-1.0, dominant=-1.0))),
        )
        for expected, changes in cases:
            with self.subTest(expected=expected, changes=changes):
                self.assertEqual(self.decide(**changes)["verdict"], expected)

    def test_p_uses_its_own_numbers(self):
        self.assertEqual(self.decide(arm="P", P=dict(tetrads=1.5))["verdict"], "PASS")
        self.assertEqual(self.decide(arm="P", M=dict(tetrads=1.5))["verdict"], "NO USEFUL GAIN")
        self.assertEqual(score.candidate("PASS", "PASS", 0.9, 1.0), "M")
        self.assertEqual(score.candidate("PASS", "PASS", 1.0, 1.0), "P")
        self.assertIn("exploratory", score.candidate("HARM", "PASS", 3.0, 1.0))
        self.assertEqual(score.candidate("HARM", "HARM", 3.0, 1.0), "none")

    def test_seed_summary_known_answer(self):
        value = score.seed_summary([1.0, 2.0, 3.0])
        self.assertEqual((value["mean"], value["sd"]), (2.0, 1.0))
        self.assertAlmostEqual(value["t_interval"][0], 2 - 4.302652729911275 / np.sqrt(3))

    def test_song_bootstrap(self):
        spec = load_plan()["decision"]["bootstrap"]
        songs = [f"s{i}" for i in range(20)]
        low = [{s: [50.0, 100.0] for s in songs} for _ in range(3)]
        high = [{s: [51.0 + k, 100.0] for s in songs} for k in range(3)]
        np.testing.assert_allclose(score.song_bootstrap(high, low, spec), [2.0, 2.0], atol=1e-9)
        mixed = [{s: [50.0 + (i % 2) * 4 - 2, 100.0] for i, s in enumerate(songs)}] * 3
        interval = score.song_bootstrap(mixed, low, spec)
        self.assertTrue(interval[0] < 0 < interval[1])
        self.assertEqual(interval, score.song_bootstrap(mixed, low, spec))
        with self.assertRaises(ValueError):
            score.song_bootstrap(high, [{s: [1, 2] for s in songs[1:]}] * 3, spec)

    def test_partial_matrix_gives_no_score(self):
        with tempfile.TemporaryDirectory() as folder:
            result = score.evaluate_matrix(folder)
        self.assertEqual(result["verdict"], "INVALID")
        self.assertEqual(len(result["reasons"]), 12)
        self.assertNotIn("primary", result)

    def test_corpus_scores_known_answer(self):
        reference = dict(
            duration=10.0,
            events=[
                dict(time=0.0, duration=4.0, value="C:maj"),
                dict(time=4.0, duration=4.0, value="G:7"),
                dict(time=8.0, duration=2.0, value="N"),
            ],
        )
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "a.lab").write_text("0 5 C:maj\n5 6 G:7\n6 9 G:maj\n9 10 N\n")
            result = score.corpus_scores(folder, dict(a=reference))
        self.assertAlmostEqual(result["metrics"]["tetrads"], 60.0)
        self.assertEqual(
            [round(result["recall"][q], 6) for q in ("maj", "7", "N")], [100.0, 25.0, 50.0]
        )
        self.assertIsNone(result["recall"]["min"])
        self.assertAlmostEqual(result["seventh_chords_tetrads"], 25.0)
        self.assertAlmostEqual(result["predicted_share"]["maj"], 80.0)
        self.assertEqual(result["songs"]["a"], [6.0, 10.0])


class InputCheckAndParity(unittest.TestCase):
    def test_gate(self):
        self.assertTrue(check.gate("a", 1.0, 0.0, 2.0, True)["passed"])
        for median, finite in ((-0.1, True), (2.1, True), (1.0, False)):
            self.assertFalse(check.gate("a", median, 0.0, 2.0, finite)["passed"])

    def test_probe_comparison(self):
        a = dict(p=np.ones((3, 24)), q=np.ones((2, 24)))
        near = dict(p=a["p"] + 9e-5, q=a["q"])
        self.assertEqual(cache.compare_probes(a, near, 1e-4)["status"], "pass")
        for bad in (dict(a, p=a["p"] + 2e-4), dict(a, q=np.ones((3, 24)))):
            self.assertEqual(cache.compare_probes(a, bad, 1e-4)["status"], "fail")
        self.assertEqual(cache.compare_probes({}, {}, 1e-4)["status"], "fail")


class ProtectedData(unittest.TestCase):
    def test_rosters_hold_only_train_and_development_songs(self):
        plan = load_plan()
        rosters = {c: chroma.roster(c, False) for c in chroma.CORPORA}
        refuse_protected(plan, rosters)
        counts = {c: Counter(r.values()) for c, r in rosters.items()}
        self.assertEqual(counts["guitarset"], dict(train=240, validation=60))
        self.assertEqual(counts["swd"], dict(train=38, validation=10))
        self.assertEqual(counts["billboard"], dict(train=367, validation=110))
        self.assertEqual({r[:2] for r in rosters["guitarset"]}, {"00", "01", "02", "03", "05"})

    def test_protected_recordings_are_refused(self):
        plan = load_plan()
        with (ROOT / "splits/billboard-v1.csv").open(encoding="utf-8") as stream:
            split = {r["partition"]: r["id"] for r in csv.DictReader(stream)}
        cases = [dict(guitarset={"04_BN1-129-Eb_comp": "validation"})]
        cases += [dict(billboard={split[p]: "train"}) for p in ("test", "train_hidden")]
        cases += [dict(swd={"x": "test"})]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                refuse_protected(plan, case)

    def test_packaged_input_holds_only_clips_and_probes(self):
        plan = load_plan()
        path = ROOT / f"runs/exports/{plan['inputs']['name']}.zip"
        if not path.is_file():
            self.skipTest("the packaged input is a local file")
        with zipfile.ZipFile(path) as archive:
            root = plan["inputs"]["name"] + "/"
            names = {n.removeprefix(root) for n in archive.namelist()}
            table = archive.read(root + "cache/clips.csv").decode()
        fixed = {"clips.csv", "guitar.npz", "jazznet.npz", "metadata.json", "summary.json"}
        expected = {"cache/" + n for n in (*fixed, "windows.json")}
        expected |= {"manifest.json", "probes/reference.npz"}
        expected |= {f"probes/{s}/{i:02d}.wav" for s in ("jazznet", "guitar") for i in range(1, 11)}
        self.assertEqual(names, expected)
        sources = {line.split(",")[0] for line in table.splitlines()[1:]}
        self.assertEqual(sources, {"jazznet", "guitar"})

    def test_notebook_warns_and_prints_no_comparison(self):
        document = json.loads((ROOT / "notebooks/teachers/t02_f_aux.ipynb").read_text("utf-8"))
        text = "\n".join("".join(c["source"]) for c in document["cells"])
        for phrase in ("PRIVATE", "f-aux-v1-inputs.zip", "exp/f-aux-v1"):
            self.assertIn(phrase, text)
        code = "\n".join(
            "".join(c["source"]) for c in document["cells"] if c["cell_type"] == "code"
        )
        self.assertNotIn("tetrads", code.lower())
        self.assertNotIn("selection", code.lower())

    def test_cache_identity_section(self):
        section = load_plan()["auxiliary"]
        reordered = dict(reversed(list(section.items())))
        self.assertEqual(section_sha256(section), section_sha256(reordered))
        self.assertNotEqual(section_sha256(section), section_sha256(dict(section, midi_cap=103)))


if __name__ == "__main__":
    unittest.main()
