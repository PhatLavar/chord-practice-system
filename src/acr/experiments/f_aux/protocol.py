"""Locked F-AUX-v1 numbers, pins and protected-data rules shared by every stage."""

import csv
from pathlib import Path

from acr.common.hashing import lf_sha256
from acr.common.io import read_json
from acr.data.chroma import local_path

PLAN = Path("configs/teachers/f-aux-v1.json")
ARMS = ("C0", "C1", "M", "P")
SOURCES = ("jazznet", "guitar")
LOCKED = dict(
    protocol="f-aux-v1",
    stage=1,
    seeds=[20261119, 20261120, 20261121],
    order=list(ARMS),
    pretraining=dict(updates=500, learning_rate=1e-4, global_batch=16),
    caps=dict(run_seconds=2700, total_seconds=18000),
)
LOCKED_SECTIONS = dict(
    training=dict(
        updates=2000,
        check_every=100,
        global_batch=16,
        microbatch=16,
        learning_rate=1e-4,
        source_proportions=dict(guitarset=1, swd=1, billboard=2),
        selection_sources=["guitarset", "swd"],
        augmentation=None,
        early_stopping=False,
        hmm=False,
    ),
    extra=dict(
        windows_per_update=4,
        song_weight=0.8,
        extra_weight=0.2,
        auxiliary_proportions=dict(jazznet=3, guitar=1),
    ),
    normalization=dict(mean=0.4142470895443604, std=0.7744170711982774),
    auxiliary=dict(
        window_frames=108,
        frame_stride=2,
        silence_db=-40.0,
        midi_cap=104,
        empty_input=dict(
            rule="after packing, a stride-2 frame whose 24 raw chroma values are all exactly 0 "
            "gets the label -100, never N",
            masked_frames=dict(jazznet=17889, guitar=2),
        ),
    ),
    decision=dict(
        effect=1.0,
        harm=1.0,
        transfer_guard=1.0,
        triad_recall_guard=3.0,
        seventh_guard=1.0,
        no_chord_guard=3.0,
        bootstrap=dict(resamples=10000, seed=20261119, interval=[2.5, 97.5]),
        billboard_dev_songs=110,
        prefer_p_over_m=1.0,
    ),
)


def load_plan(path=PLAN):
    plan = read_json(path)
    wrong = [k for k, v in LOCKED.items() if plan.get(k) != v]
    for section, values in LOCKED_SECTIONS.items():
        wrong += [f"{section}.{k}" for k, v in values.items() if plan[section].get(k) != v]
    if wrong or sorted(plan["arms"]) != sorted(ARMS):
        raise ValueError("Config differs from the locked F-AUX-v1 protocol: " + ", ".join(wrong))
    for name, pin in plan["frozen_sources"].items():
        if lf_sha256(name) != pin:
            raise ValueError("Frozen source changed: " + name)
    return plan


def pinned(item):
    """Path of a pinned receipt after its line-ending-normalized hash check."""
    if lf_sha256(item["path"]) != item["sha256_lf"]:
        raise ValueError("Pinned receipt changed: " + item["path"])
    return Path(item["path"])


def check_tools(plan, tools):
    """Pinned NNLS binaries and rollon-1 transform; the compiled plugin may differ per machine."""
    pins = plan["tools"]
    for key in ("host_sha256", "host_binary_sha256", "plugin_commit", "spectral_rollon_percent"):
        if tools[key] != pins[key]:
            raise ValueError("NNLS tool differs from its pin: " + key)
    if lf_sha256(local_path(tools["transform"])) != pins["transform_sha256_lf"]:
        raise ValueError("NNLS transform differs from its pin")


def refuse_protected(plan, rosters):
    """rosters: corpus -> recording -> role. Only the declared train/dev recordings may appear."""
    players = tuple(plan["protected"]["guitarset_players"])
    if any(rid[:2] in players for rid in rosters.get("guitarset", {})):
        raise ValueError("Protected GuitarSet player requested")
    for corpus, roles in rosters.items():
        if set(roles.values()) - {"train", "validation"}:
            raise ValueError("Only train and development recordings may be opened: " + corpus)
    billboard = rosters.get("billboard", {})
    if billboard:
        with Path("splits/billboard-v1.csv").open(encoding="utf-8") as stream:
            partition = {row["id"]: row["partition"] for row in csv.DictReader(stream)}
        if any(
            partition.get(rid) in plan["protected"]["billboard_partitions"] for rid in billboard
        ):
            raise ValueError("Protected Billboard partition requested")
