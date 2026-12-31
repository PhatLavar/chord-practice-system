"""T10 (`t10-teacher-replacement-v1`): the candidate named by F-POP-v1 against T, on CPU.

Locked order: pins and replay; C-equal on dev without labels; keep or drop the HMM; dev gate; only
after a pass: time limit, ledger, one shot on the 111 sealed songs; verdict. It never prints a
score: the numbers are only in the output folder.

    python -m acr.experiments.t10.run --full                       # the one real run
    python -m acr.experiments.t10.run --rehearsal N --output DIR   # N dev songs stand in for sealed

The rehearsal forces the way through every step, saves no number and never opens a sealed file.
"""

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
import torch

from acr.common.hashing import lf_sha256, state_sha256
from acr.common.io import write_json
from acr.decoding import hmm
from acr.experiments.s2a import heldout, verify
from acr.experiments.step0 import run as step0
from acr.experiments.t01 import guard
from acr.experiments.t01 import rules as t01_rules
from acr.experiments.t01.scoring import Scorer, support
from acr.experiments.t10 import candidate, rules, scoring
from acr.experiments.t10.protocol import PLAN, Invalid, load_plan
from acr.experiments.t10.sealed import SealedGuard, SealedSongs, preflight
from acr.experiments.t10.sources import LocalSources

DEV, TRAIN = "billboard_dev", "billboard_train"
RARE_FRACTION = 0.01  # T1's; it only labels types in the report
NOT_VERIFIED = [
    "One checkpoint against one teacher: nothing about the recipe, other music or a student.",
    "Dev songs were used by at least eight studies of F. The sealed songs were scored by T1 and S2a: "
    "held out from every choice about F, not never seen.",
]


# Decoding ------------------------------------------------------------------------------------


def infer(system, folder, references):
    """{song: log posteriors and frame times}. The cached labels are never loaded."""
    songs = heldout.build_songs(folder, sorted(references), references, system.scalar)
    return {
        rid: dict(
            log_probs=step0.log_posteriors(system.model, song["x"]),
            times=song["times"],
            coverage=song["coverage_end"],
            duration=references[rid]["duration"],
        )
        for rid, song in songs.items()
    }


def paths(item, penalties):
    """One path per penalty; None is the plain argmax."""
    values = [value for value in penalties if value is not None]
    found = iter(hmm.viterbi_penalty(item["log_probs"], values)) if values else None
    return [item["log_probs"].argmax(1) if v is None else next(found) for v in penalties]


def decode(items, penalty):
    return {rid: step0.merged(item, paths(item, [penalty])[0]) for rid, item in items.items()}


def changes(timelines):
    return sum(step0.boundaries(intervals) for intervals, _ in timelines.values())


def change_counter(items):
    """count(penalties) -> pooled changes of the merged timelines, as T + HMM's are counted."""

    def count(penalties):
        total = np.zeros(len(penalties), dtype=np.int64)
        for item in items.values():
            total += [
                step0.boundaries(step0.merged(item, path)[0]) for path in paths(item, penalties)
            ]
        return total.tolist()

    return count


def confidence(items):
    """Mean probability of the most likely answer, over all frames."""
    return float(np.exp(np.concatenate([i["log_probs"].max(1) for i in items.values()])).mean())


# Study ---------------------------------------------------------------------------------------


def clean(value):
    """Plain JSON values; a number that is not defined becomes null."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value.item() if isinstance(value, np.generic) else value


class Study:
    """One run. `rehearsal`: number of stand-in songs, or None for the real run."""

    def __init__(self, plan, sources, access, frozen, clock=time.perf_counter, rehearsal=None):
        self.plan, self.sources, self.access = plan, sources, access
        self.frozen, self.clock, self.rehearsal = frozen, clock, rehearsal
        self.started, self.checks = clock(), verify.Checks()
        self.summary, self.recordings, self.steps = dict(sealed_opened=False), [], []
        self.tolerance = plan["metrics"]["gate_boundary_tolerance_seconds"]

    def step(self, name):
        self.steps.append(name)
        print(f"{name}: {self.clock() - self.started:.0f} s", flush=True)

    # Shared parts

    def references(self, split):
        references = self.sources.references(split)
        return dict(sorted(references.items())[: self.rehearsal])

    def scorer(self, split, references):
        train = self.sources.references(split.rsplit("_", 1)[0] + "_train")
        _, counts = support({**train, **references}, list(train), list(references), RARE_FRACTION)
        return Scorer(references, counts, self.plan["metrics"]["boundary_tolerances_seconds"])

    def measure(self, split, name, scorer, timelines):
        found = scoring.measure(scorer, timelines, self.tolerance)
        for rid, values in zip(found["songs"], found["columns"]):
            row = dict(zip(scoring.COLUMNS, map(float, values)))
            self.recordings.append(dict(split=split, system=name, recording=rid, **row))
        self.summary.setdefault("systems", {}).setdefault(split, {})[name] = dict(
            points=found["points"], pooled=found["pooled"]
        )
        return found

    def replay(self, name, found, recorded):
        """T or the candidate must give its recorded Tetrads again."""
        difference = abs(found["points"]["tetrads"] - recorded)
        passed = difference <= self.plan["replay"]["tolerance_points"]
        self.checks.record("replay " + name, passed, difference_points=clean(difference))
        if not passed and not self.rehearsal:
            raise Invalid(f"{name} does not repeat its recorded Tetrads: off by {difference:.3f}")

    # Steps 1 to 4

    def run(self):
        """The outcome of section 7. Raises when the study is INVALID."""
        self.systems = self.sources.systems(self.checks)
        teacher, new = self.systems["T"], self.systems["candidate"]
        references = self.references(DEV)
        folder = self.sources.folder(DEV)
        dev = {name: infer(system, folder, references) for name, system in self.systems.items()}
        scorer = self.scorer(DEV, references)
        self.dev = {
            "T argmax": self.measure(DEV, "T argmax", scorer, decode(dev["T"], None)),
            "candidate argmax": self.measure(
                DEV, "candidate argmax", scorer, decode(dev["candidate"], None)
            ),
        }
        smoothed = decode(dev["T"], teacher.penalty)
        self.dev["T + HMM"] = self.measure(DEV, "T + HMM", scorer, smoothed)
        pins = self.plan["replay"]["teacher_dev"]
        self.replay("T argmax", self.dev["T argmax"], pins["argmax"])
        self.replay("T + HMM", self.dev["T + HMM"], pins["hmm"])
        recorded = self.sources.chosen["recorded_tetrads"]
        self.replay("candidate argmax", self.dev["candidate argmax"], recorded)
        self.step("pins and replay")

        new.penalty = self.calibrate(dev["candidate"], changes(smoothed))
        self.step("C-equal")
        self.report_train(dev, scorer)
        self.step("C-train, report only")
        self.choose_decoder(dev["candidate"], scorer)
        self.summary["mean_confidence"] = {DEV: {n: confidence(i) for n, i in dev.items()}}
        del dev
        gate = self.dev_gate()
        self.step("dev gate")
        if not gate["passed"] and not self.rehearsal:
            return rules.outcome(gate)
        sealed = self.rehearse() if self.rehearsal else self.one_shot(gate)
        self.step("one shot")
        return None if self.rehearsal else rules.outcome(gate, sealed)

    def calibrate(self, items, target):
        """C-equal. Only posteriors, frame times and T + HMM's count go in; no label."""
        spec = self.plan["calibration"]
        try:
            found = rules.calibrate_equal(change_counter(items), target, spec)
        except Invalid:
            if not self.rehearsal:
                raise
            found = dict(status="forced by the rehearsal", penalty=1.0)
        self.summary["calibration"] = {"C-equal": found}
        return found["penalty"] or None  # penalty 0 is the plain argmax

    def report_train(self, dev, scorer):
        """T's old rule for the candidate, and how calm each network is. Decides nothing."""
        spec, references = self.plan["calibration"], self.references(TRAIN)
        labels = {s: self.sources.frame_labels(s) for s in (TRAIN, DEV)}
        counts, train = {}, []
        for name, system in self.systems.items():
            total = 0
            for rid, reference in references.items():
                item = infer(system, self.sources.folder(TRAIN), {rid: reference})[rid]
                total += hmm.count_changes(item["log_probs"].argmax(1))
                if name == "candidate":
                    train.append((item["log_probs"].astype(np.float32), labels[TRAIN][rid]))
            counts[name] = {TRAIN: total}
            counts[name][DEV] = sum(
                hmm.count_changes(item["log_probs"].argmax(1)) for item in dev[name].values()
            )
        told = {
            TRAIN: sum(hmm.count_changes(labels[TRAIN][rid]) for rid in references),
            DEV: sum(hmm.count_changes(labels[DEV][rid]) for rid in dev["T"]),
        }
        found = hmm.calibrate(
            t01_rules.viterbi_changes(train),
            spec["report_only"]["target_changes"],
            spec["grid"],
            spec["bisection_steps"],
            spec["count_tolerance"],
        )
        if found["penalty"] is not None:
            timelines = decode(dev["candidate"], found["penalty"])
            self.measure(DEV, "candidate + HMM by C-train, report only", scorer, timelines)
        self.summary["calibration"]["C-train, report only"] = found
        self.summary["changes_without_hmm"] = dict(
            label_changes=told,
            networks=counts,
            per_label_change={
                name: {s: value / told[s] for s, value in row.items()}
                for name, row in counts.items()
            },
        )

    def choose_decoder(self, items, scorer):
        """Step 3: the candidate's system is with its HMM, or plain argmax."""
        new, without = self.systems["candidate"], self.dev["candidate argmax"]
        if new.penalty is None:
            choice = dict(keep=False, reason="C-equal gives penalty 0: plain argmax")
        else:
            found = self.measure(DEV, "candidate + HMM", scorer, decode(items, new.penalty))
            choice = rules.keep_hmm(found["points"], without["points"], self.plan["hmm_choice"])
            # T1's bar for proving a decoder. It is not a condition here.
            choice["boundary_f1_gain_at_least_3"] = choice["change"]["boundary_f1"] >= 3.0
            if choice["keep"]:
                without = found
            else:
                new.penalty = None
        self.dev["candidate system"] = without
        decoder = "argmax" if new.penalty is None else "viterbi"
        self.summary["decoder"] = dict(choice, decoder=decoder, penalty=new.penalty)

    def dev_gate(self):
        spec = self.plan["bootstrap"]
        found = scoring.compare(self.dev["candidate system"], self.dev["T + HMM"], spec)
        guards = {}
        for corpus in self.plan["dev_guards"]:
            split = corpus + "_dev"
            references = self.references(split)
            scorer, folder = self.scorer(split, references), self.sources.folder(split)
            parts = [
                self.measure(
                    split, name + " argmax", scorer, decode(infer(system, folder, references), None)
                )
                for name, system in self.systems.items()
            ]
            guards[corpus] = scoring.compare(parts[1], parts[0], spec, ("tetrads",))["tetrads"]
        gate = rules.judge(found, self.plan["decision"], self.plan["dev_guards"], guards)
        self.summary["dev_gate"] = dict(gate, changes=found, guard_changes=guards)
        return gate

    # Steps 5 and 6

    def parameters(self):
        return dict(
            plan_sha256_lf=self.frozen["plan_sha256_lf"],
            systems={
                name: dict(
                    arm=system.name,
                    state_sha256=state_sha256(system.model.state_dict()),
                    penalty=system.penalty,
                    normalization=system.scalar,
                )
                for name, system in self.systems.items()
            },
        )

    def one_shot(self, gate):
        self.access.pass_gate(gate)
        sealed = SealedSongs(self.plan, self.access)
        sealed.check_bytes(self.checks)
        before = self.parameters()
        elapsed, cap = self.clock() - self.started, self.plan["budget"]["max_cpu_hours"]
        if elapsed > 3600 * cap:
            raise Invalid(f"{elapsed / 3600:.1f} h used, at most {cap} h before the opening")
        record = dict(
            protocol=self.plan["protocol"],
            opened_at=datetime.now(timezone.utc).isoformat(),
            output=self.plan["outputs"]["analysis"],
            frozen=self.frozen,
            frozen_parameters=before,
            frozen_parameters_sha256=guard.parameters_sha256(before),
            dev_gate=dict(passed=True, warnings=gate["warnings"]),
        )
        folder, references = sealed.open(clean(record))
        self.summary["sealed_opened"] = True
        result = self.shoot("sealed", folder, references)
        if self.parameters() != before:
            raise Invalid("A frozen parameter changed after the sealed songs were opened")
        return result

    def rehearse(self):
        """The same path with dev songs in place of the sealed ones; no ledger."""
        return self.shoot("rehearsal", self.sources.folder(DEV), self.references(DEV))

    def shoot(self, split, folder, references):
        """Four systems once. T comes first: the candidate is not scored if T fails its replay."""
        train = self.sources.references(TRAIN)
        _, counts = support({**train, **references}, list(train), list(references), RARE_FRACTION)
        scorer = Scorer(references, counts, self.plan["metrics"]["boundary_tolerances_seconds"])
        found, trust = {}, {}
        for name, system in self.systems.items():
            items = infer(system, folder, references)
            trust[name] = confidence(items)
            plain = self.measure(split, name + " argmax", scorer, decode(items, None))
            label = "T + HMM" if name == "T" else "candidate system"
            found[name] = self.measure(split, label, scorer, decode(items, system.penalty))
            if name == "T":
                pins = self.plan["replay"]["teacher_sealed"]
                self.replay("T argmax, sealed", plain, pins["argmax"])
                self.replay("T + HMM, sealed", found[name], pins["hmm"])
        self.summary["mean_confidence"][split] = trust
        changed = scoring.compare(found["candidate"], found["T"], self.plan["bootstrap"])
        result = rules.judge(changed, self.plan["decision"])
        self.summary["decision"] = dict(result, changes=changed)
        return result


# Output --------------------------------------------------------------------------------------


def frozen_code(plan_path):
    def git(*arguments):
        return subprocess.check_output(["git", *arguments], text=True).strip()

    return dict(
        plan=Path(plan_path).as_posix(),
        plan_sha256_lf=lf_sha256(plan_path),
        source_sha256_lf={
            path.as_posix(): lf_sha256(path) for path in sorted(Path("src/acr").rglob("*.py"))
        },
        revision=git("rev-parse", "HEAD"),
        dirty=bool(git("status", "--porcelain")),
    )


def fresh(folder):
    """The next free numbered folder for the record of an INVALID run."""
    number = 1
    while (target := Path(folder) / str(number)).exists():
        number += 1
    return target


def full(plan_path, plan, sources, clock=time.perf_counter):
    preflight(plan)
    frozen = frozen_code(plan_path)
    if frozen["dirty"]:
        raise RuntimeError("The real run needs a clean, committed tree")
    with SealedGuard(plan["forbidden_paths"], plan["sources"]["test_cache"]) as access:
        study = Study(plan, sources, access, frozen, clock)
        try:
            result = study.run()
        except guard.TestAlreadyOpened:
            raise
        except Exception as error:  # every failure is recorded as INVALID, with its cause
            reason = f"{type(error).__name__}: {error}"
            result = dict(verdict="INVALID", stage="", reasons=[reason], pending=[])
            study.summary["traceback"] = traceback.format_exc()
        opened = study.access.ledger_written
        invalid = result["verdict"] == "INVALID"
        output = Path(plan["outputs"]["analysis"])
        if invalid and not opened:
            output = fresh(plan["outputs"]["invalid"])
            # The dev comparison of a run that does not count stays unread; the cause is kept.
            for key in ("systems", "dev_gate", "decoder"):
                study.summary.pop(key, None)
            study.recordings = []
        summary = dict(
            protocol=plan["protocol"],
            **result,
            candidate={k: v for k, v in sources.chosen.items() if k != "when"},
            **study.summary,
            checks=study.checks.results,
            access=access.report(),
            not_verified=NOT_VERIFIED,
        )
    run = dict(
        protocol=plan["protocol"],
        frozen=frozen,
        parameters=study.parameters() if hasattr(study, "systems") else None,
        runtime=heldout.runtime(),
        seconds=clock() - study.started,
    )
    heldout.write_outputs(output, clean(summary), [], study.recordings, clean(run))
    print("verdict", summary["verdict"], *summary["reasons"], sep="\n", flush=True)
    return summary


def rehearse(plan_path, plan, sources, songs, output, clock=time.perf_counter):
    """Every step on a few dev songs. The record says what ran and holds no score."""
    output = Path(output)
    if output.exists() or songs < 2:
        raise ValueError("The rehearsal needs a fresh output folder and at least 2 songs")
    ledger = Path(plan["test_guard"]["ledger"])
    before = ledger.exists()
    with SealedGuard(plan["forbidden_paths"], plan["sources"]["test_cache"]) as access:
        study = Study(plan, sources, access, frozen_code(plan_path), clock, songs)
        study.run()
        report = access.report()
    if ledger.exists() != before:
        raise AssertionError("A rehearsal must never create the ledger")
    record = dict(
        protocol=plan["protocol"],
        verdict="REHEARSAL",
        note="dev songs stood in for the sealed ones; no score was saved",
        songs=songs,
        steps=study.steps,
        parts_written=sorted(study.summary),
        rows=len(study.recordings),
        access=report,
        seconds=clock() - study.started,
    )
    output.mkdir(parents=True)
    write_json(output / "rehearsal.json", clean(record))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--full", action="store_true", help="the one real run")
    mode.add_argument("--rehearsal", type=int, metavar="DEV_SONGS")
    parser.add_argument("--output", type=Path, help="rehearsal output folder")
    args = parser.parse_args()
    if args.rehearsal is not None and args.output is None:
        parser.error("--rehearsal needs --output")
    torch.set_num_threads(4)
    plan = load_plan(args.plan)
    sources = LocalSources(plan, candidate.choose(plan))
    if args.full:
        full(args.plan, plan, sources)
    else:
        rehearse(args.plan, plan, sources, args.rehearsal, args.output)


if __name__ == "__main__":
    main()
