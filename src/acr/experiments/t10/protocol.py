"""Locked numbers and pins of `t10-teacher-replacement-v1`; a config that differs is refused."""

from pathlib import Path

from acr.common.hashing import lf_sha256
from acr.common.io import read_json

PLAN = Path("configs/teachers/t10-teacher-replacement-v1.json")
PROTOCOL = "t10-teacher-replacement-v1"


class Invalid(ValueError):
    """A pin, replay, calibration or time limit failed: the study is INVALID, not lost."""


class NotNamed(RuntimeError):
    """F-POP-v1 has no verified verdict yet, so there is no candidate and nothing may run."""


BOOTSTRAP = dict(resamples=10_000, seed=20261119, interval=[2.5, 97.5])
CORPORA = ("billboard", "guitarset", "swd")
LOCKED = dict(
    protocol=PROTOCOL,
    note=dict(sha256="f1d02d0de271ea822f49f95faca0067847a7336ebfd0a0c3623b9d82c04d1f33"),
    teacher=dict(
        seed=20261119,
        update=2000,
        bundle_sha256="829b8fae54750bf6614d2933cea5bd04bf553486e18fa364f2bc9c96d9fe295d",
        checkpoint_sha256="8e0b61a34df388956069e6d8e302864583ce2141bcb8437d19ad10a1050a0b10",
        state_sha256="99eb953d49ff989c9f9ab7739729a309423f4253b1cf8e80f89e59d22cba5570",
        penalty=3.034423828125,
        normalization=dict(mean=0.4142470895443604, std=0.7744170711982774),
    ),
    candidate_source=dict(
        protocol="f-pop-v1",
        plan="configs/teachers/f-pop-v1.json",
        verdict="reports/teachers/f-pop-v1/verdict.json",
        verification="reports/teachers/f-pop-v1/result-verification.json",
    ),
    candidates=dict(
        P=dict(
            protocol="f-pop-v1",
            when="ADOPT POP909-CL",
            seed=20330110,
            update=8000,
            results="runs/imports/f-pop-v1-results.zip",
            plan="configs/teachers/f-pop-v1.json",
            normalization=dict(mean=0.4142470895443604, std=0.7744170711982774),
        ),
        R=dict(
            protocol="f-mix-v1",
            when="NOT ADOPTED",
            seed=20320110,
            update=8000,
            results="runs/imports/f-mix-v1-results.zip",
            results_sha256="46550ccdd91736790cbe3798937a3f79ee9a6bb436575e4fffdc9beb75e0cd6b",
            state_sha256="00b4da46efa88797a2a43e96a5ce6ac91d7d321dfa7962c03621408072777094",
            plan="configs/teachers/f-mix-v1.json",
            verdict="reports/teachers/f-mix-v1/verdict.json",
            normalization=dict(mean=0.4142470895443604, std=0.7744170711982774),
        ),
    ),
    data=dict(dev_recordings=110, test_recordings=111, train_recordings=367),
    sources=dict(
        test_cache="data/processed/t01-billboard-test-nnls1",
        test_cache_metadata_sha256=(
            "c07f4b0e30197dc6d8b8734b733aff84f4b5e6c44dd366ce08724892ff6529d4"
        ),
    ),
    forbidden_paths=["data/raw/full.tar.xz", "data/raw/billboard-2.0-chordino.tar.xz"],
    protected=dict(guitarset_players=["04"], billboard_partitions=["test", "train_hidden"]),
    replay=dict(
        tolerance_points=0.05,
        teacher_dev=dict(argmax=49.80084593914364, hmm=50.142140345169175),
        teacher_sealed=dict(argmax=47.301900311849266, hmm=47.726360699858),
    ),
    calibration=dict(
        rule="C-equal",
        grid=[0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32],
        bisection_steps=12,
        count_tolerance=0.01,
        report_only=dict(rule="C-train", target_changes=33645),
    ),
    hmm_choice=dict(tetrads_fall=0.5, seg_fall=1.0, boundary_f1_fall=0.0),
    decision=dict(
        R1=dict(metric="tetrads", minimum=1.0),
        R2=dict(metric="sevenths", minimum=2.0),
        R3=dict(boundary_f1=1.0, seg=1.0),
        R4=dict(
            maj=3.0, major_chord=3.0, min=5.0, minor_chord=3.0, dominant=0.0, N=3.0, false_N=1.0
        ),
        rises=["false_N"],
    ),
    dev_guards=dict(guitarset=1.0, swd=1.0),
    bootstrap=BOOTSTRAP,
    metrics=dict(boundary_tolerances_seconds=[0.1, 0.2, 0.5], gate_boundary_tolerance_seconds=0.2),
    budget=dict(device="cpu", max_cpu_hours=4),
    test_guard=dict(ledger="reports/teachers/t10-teacher-replacement-v1/test-ledger.json"),
    outputs=dict(
        analysis="reports/teachers/t10-teacher-replacement-v1/analysis",
        invalid="reports/teachers/t10-teacher-replacement-v1/invalid",
        verification="reports/teachers/t10-teacher-replacement-v1/result-verification.json",
        bundle="runs/exports/t10-frozen-teacher-v2.zip",
    ),
)


def differences(locked, found, prefix=""):
    """Dotted names of every locked value that the config lacks or changes."""
    wrong = []
    for key, value in locked.items():
        name, mine = prefix + str(key), found.get(key) if isinstance(found, dict) else None
        if isinstance(value, dict):
            wrong += differences(value, mine, name + ".")
        elif mine != value:
            wrong.append(name)
    return wrong


def load_plan(path=PLAN):
    plan = read_json(path)
    wrong = differences(LOCKED, plan)
    # A limit, guard or candidate that the protocol does not name would change the study too.
    for section in ("R3", "R4"):
        if set(plan["decision"].get(section, ())) != set(LOCKED["decision"][section]):
            wrong.append("decision." + section)
    for section in ("candidates", "dev_guards", "decision"):
        if set(plan.get(section, ())) != set(LOCKED[section]):
            wrong.append(section)
    if wrong:
        raise ValueError(f"Config differs from the locked {PROTOCOL}: " + ", ".join(wrong))
    for name, pin in plan["frozen_sources"].items():
        if lf_sha256(name) != pin:
            raise Invalid("Frozen source changed: " + name)
    return plan
