"""Locked numbers of F-AUX, F-LEN, F-AAM, F-RWC, F-MIX and F-POP, their pins, protected data."""

import csv
from pathlib import Path

from acr.common.hashing import lf_sha256
from acr.common.io import read_json
from acr.data.chroma import local_path
from acr.experiments.f_pop.protocol import LIMITS as POP_DATA_LIMITS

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

# F-AUX-v2 confirms arm P against a matched control. Its `auxiliary` section must equal v1's.
PLAN_V2 = Path("configs/teachers/f-aux-v2.json")
ARMS_V2 = ("P", "S", "C0")
LOCKED_V2 = dict(
    LOCKED,
    protocol="f-aux-v2",
    stage="confirmation of arm P",
    seeds=[20270110, 20270120, 20270130, 20270140, 20270150, 20270160],
    order=list(ARMS_V2),
)
LOCKED_SECTIONS_V2 = dict(
    training=LOCKED_SECTIONS["training"],
    extra=dict(
        windows_per_update=4,
        auxiliary_proportions=dict(jazznet=3, guitar=1),
        replay_rng_seed_offset=1000,
        auxiliary_rng_seed_offset=2000,
    ),
    normalization=LOCKED_SECTIONS["normalization"],
    decision=dict(
        effect=1.0,
        harm=1.0,
        transfer_guard=1.0,
        triad_recall_guard=3.0,
        seventh_guard=1.0,
        no_chord_guard=3.0,
        last_no_chord_guard=3.0,
        false_no_chord_guard=1.0,
        bootstrap=dict(resamples=10000, seed=20261119, interval=[2.5, 97.5]),
        billboard_dev_songs=110,
        representative_seed=20270110,
    ),
)

# F-LEN-v1 changes only the length of C0's recipe: no clips, no pretraining. Its arms share a prefix
# of the same draws, and an unfinished seed starts again as a whole.
PLAN_LEN = Path("configs/teachers/f-len-v1.json")
ARMS_LEN = ("C0", "L4", "L8")
LOCKED_LEN = dict(
    protocol="f-len-v1",
    stage="length of the base recipe",
    seeds=[20280110, 20280120, 20280130, 20280140, 20280150, 20280160],
    order=list(ARMS_LEN),
    pairing="prefix",
    restart="seed",
    caps=LOCKED["caps"],
    extra=None,
    pretraining=None,
    auxiliary=None,
)
LOCKED_SECTIONS_LEN = dict(
    arms=dict(
        C0=dict(updates=2000, check_every=100),
        L4=dict(updates=4000, check_every=200),
        L8=dict(updates=8000, check_every=400),
    ),
    training=dict(LOCKED_SECTIONS["training"], updates=None, check_every=None),
    normalization=dict(LOCKED_SECTIONS["normalization"], refit_check_tolerance=1e-6),
    decision=dict(
        effect=1.0,
        harm=1.0,
        last_effect=0.5,
        longer_effect=0.5,
        transfer_guard=1.0,
        triad_recall_guard=3.0,
        seventh_guard=1.0,
        no_chord_guard=3.0,
        last_no_chord_guard=3.0,
        false_no_chord_guard=1.0,
        overfitting_drop=1.0,
        noise_check_update=800,
        bootstrap=dict(resamples=10000, seed=20261119, interval=[2.5, 97.5]),
        billboard_dev_songs=110,
        representative_seed=20280110,
    ),
)

# F-LEN-v2 doubles F-LEN-v1's base length once more, against a fresh control. Every run trains to
# its full length; the early-stopping rule is only recorded.
PLAN_LEN_V2 = Path("configs/teachers/f-len-v2.json")
ARMS_LEN_V2 = ("L8", "L16")
LOCKED_LEN_V2 = dict(
    LOCKED_LEN,
    protocol="f-len-v2",
    stage="16,000 against 8,000 updates",
    seeds=[20290110, 20290120, 20290130, 20290140, 20290150, 20290160],
    order=list(ARMS_LEN_V2),
    caps=dict(run_seconds=2700, total_seconds=21600),
)
LOCKED_SECTIONS_LEN_V2 = dict(
    LOCKED_SECTIONS_LEN,
    arms=dict(
        L8=dict(updates=8000, check_every=400),
        L16=dict(updates=16000, check_every=800),
    ),
    decision=dict(
        effect=0.5,
        worse=0.5,
        last_effect=0.25,
        transfer_guard=1.0,
        triad_recall_guard=3.0,
        seventh_guard=1.0,
        no_chord_guard=3.0,
        last_no_chord_guard=3.0,
        false_no_chord_guard=1.0,
        overfitting_drop=1.0,
        noise_check_updates=[800, 4000],
        guard_false_alarm_percent=dict(dominant=31, N=18, sevenths_time=15, N_last=4),
        bootstrap=dict(resamples=10000, seed=20261119, interval=[2.5, 97.5]),
        billboard_dev_songs=110,
        representative_seed=20290110,
        if_not_adopted=dict(
            protocol="f-len-v1",
            arm="L8",
            seed=20280110,
            selected_state_sha256=(
                "fa32924821e5dbca683c5ac3d17c052470662a7be5408fc4d07a0f5ca5a20094"
            ),
        ),
    ),
    early_stopping=dict(
        patience_checks=4,
        counter_starts="after the first learning-rate cut",
        returns="best checkpoint so far, from any phase",
        mean_loss_limit=0.25,
        seed_loss_limit=1.0,
        minimum_saving=0.1,
    ),
)

# F-AAM-v1: 4 AAM windows per update against 4 replayed song windows and against no extra windows,
# all at F-LEN's base length L8. The last checkpoint decides. `aam` is the local data stage.
PLAN_AAM = Path("configs/teachers/f-aam-v1.json")
ARMS_AAM = ("C0", "C1", "A")
LOCKED_AAM = dict(
    protocol="f-aam-v1",
    stage="AAM windows at 8,000 updates",
    seeds=[20300110, 20300120, 20300130, 20300140, 20300150, 20300160],
    order=list(ARMS_AAM),
    restart="seed",
    caps=dict(run_seconds=2700, total_seconds=32400, no_new_seed_after_session_seconds=34200),
    pairing=None,
    pretraining=None,
    auxiliary=None,
)
LOCKED_SECTIONS_AAM = dict(
    training=dict(LOCKED_SECTIONS["training"], updates=8000, check_every=400),
    extra=dict(
        windows_per_update=4,
        song_weight=0.8,
        extra_weight=0.2,
        replay_rng_seed_offset=1000,
        aam_rng_seed_offset=2000,
    ),
    normalization=dict(LOCKED_SECTIONS["normalization"], refit_check_tolerance=1e-6),
    aam=dict(
        archive=dict(
            name="0001-1000-audio-mixes.zip",
            source="Zenodo 5794629 v1.1.0, CC BY 4.0",
            path="data/raw/aux/aam/archives/0001-1000-audio-mixes.zip",
            bytes=14710551938,
            md5="55feacbd10405191098f1906174c374b",
        ),
        songs=dict(first=1, last=1000),
        same_songs=dict(
            ids=["0001", "0080", "0192", "0620", "0758", "0989"],
            small_pack="data/raw/aux/aam/unpacked/tinyAAM/audio-mixes-mp3",
            length_seconds=0.1,
            minimum_similarity=0.9,
        ),
        bad_files=dict(
            end_seconds=0.1,
            minimum_peak=0.01,
            maximum_full_scale_share=0.01,
            maximum_empty_chroma_share=0.02,
            maximum_songs=20,
            report_full_scale_share=0.001,
        ),
        pitch_check=dict(minimum_win_share=0.8, maximum_flagged_share=0.02),
        controls=dict(K1_songs=100, K1_minimum_followed_share=0.9, seed=20261223),
        minimum_labelled_hours=30.0,
        level_percentiles=[1, 99],
        excerpts=dict(count=10, seconds=20, seed=20261223),
        compute=dict(workers=6, cap_seconds=18000, smoke_songs=12),
    ),
    parity=dict(probes=dict(aam=10), maximum_absolute_difference=1e-4),
    decision=dict(
        checkpoint="last",
        effect=1.0,
        hurts=1.0,
        selected_minimum=0.0,
        limits=dict(
            guitarset=1.0,
            swd=1.0,
            maj=3.0,
            min=3.0,
            N=3.0,
            false_N=1.0,
            sevenths_time=2.5,
            dominant=5.0,
            min7=2.0,
        ),
        luck_percent=dict(
            guitarset=0.1,
            swd=2.2,
            maj=0.0,
            min=1.4,
            N=3.7,
            false_N=0.0,
            sevenths_time=5.0,
            dominant=4.5,
            min7=4.9,
        ),
        bootstrap=dict(resamples=10000, seed=20261119, interval=[2.5, 97.5]),
        billboard_dev_songs=110,
        candidate_seed=20300110,
        if_not_adopted=dict(
            protocol="f-len-v1",
            arm="L8",
            seed=20280110,
            selected_state_sha256=(
                "fa32924821e5dbca683c5ac3d17c052470662a7be5408fc4d07a0f5ca5a20094"
            ),
        ),
    ),
)

# F-RWC-v1: F-AAM-v1's design with 4 RWC-Pop windows per update. The last checkpoint decides, on the
# sevenths score at equal count. `rwc` is the local data stage on the audited chroma.
PLAN_RWC = Path("configs/teachers/f-rwc-v1.json")
ARMS_RWC = ("C0", "C1", "R")
LOCKED_RWC = dict(
    LOCKED_AAM,
    protocol="f-rwc-v1",
    stage="RWC-Pop windows at 8,000 updates",
    seeds=[20310110, 20310120, 20310130, 20310140, 20310150, 20310160],
    order=list(ARMS_RWC),
)
LOCKED_SECTIONS_RWC = dict(
    training=LOCKED_SECTIONS_AAM["training"],
    extra=dict(
        windows_per_update=4,
        song_weight=0.8,
        extra_weight=0.2,
        replay_rng_seed_offset=1000,
        source=dict(arm="R", name="rwc", rng_seed_offset=2000),
    ),
    normalization=LOCKED_SECTIONS_AAM["normalization"],
    rwc=dict(
        songs=93,
        absent=[f"RWC_P{n:03d}" for n in (30, 31, 41, 61, 62, 93, 96)],
        windows=2297,
        labelled_frames=233605,
        label_differences=0,
        hours_rounding_seconds_per_song=0.0005,
        allowed_level=[-0.53, 4.96],
        level_percentiles=[1, 99],
        overlap=dict(billboard_titles=883, shared_titles=0),
    ),
    parity=dict(probes=dict(aam=10), maximum_absolute_difference=1e-4),
    rights=dict(arms=["R"], file="NON-COMMERCIAL.txt"),
    decision=dict(
        checkpoint="last",
        effect=2.0,
        effect_over_base=2.0,
        overall_minimum=0.0,
        selected_minimum=0.0,
        hurts=dict(tetrads=1.0, sevenths_at_equal_count=2.0),
        equal_count=dict(
            outputs=["7", "min7", "maj7"],
            tolerance_points=0.01,
            maximum_replay_difference_points=0.01,
            curve_points=[10, 12, 15, 20],
        ),
        notes=dict(raw_sevenths=3.0, extra_training=2.0, overall=1.0, few_songs=5),
        limits=dict(
            guitarset=1.0,
            swd=1.0,
            maj=3.0,
            N=3.0,
            false_N=1.0,
            dominant=5.0,
            min7=2.0,
            sevenths_time=2.5,
            min=5.0,
            minor_chord=3.0,
        ),
        luck_percent=dict(
            guitarset=0.1,
            swd=2.2,
            maj=0.0,
            N=3.7,
            false_N=0.0,
            dominant=4.5,
            min7=4.9,
            sevenths_time=5.0,
            min=0.0,
            minor_chord=0.0,
        ),
        bootstrap=dict(resamples=10000, seed=20261119, interval=[2.5, 97.5]),
        billboard_dev_songs=110,
        candidate_seed=20310110,
        if_not_adopted=LOCKED_SECTIONS_AAM["decision"]["if_not_adopted"],
    ),
)

# F-MIX-v1: songs + 4 RWC windows + 4 more windows per update, replayed songs (R) or BPSD (RB). R
# and RB share the songs and the RWC draws. RWC's input is F-RWC-v1's, unchanged; `bpsd` is the
# local data stage on the audited chroma of BPSD v3.
PLAN_MIX = Path("configs/teachers/f-mix-v1.json")
ARMS_MIX = ("C0", "R", "RB")
RWC_STREAM = dict(source="rwc", windows=4, rng_seed_offset=2000)
LOCKED_MIX = dict(
    LOCKED_AAM,
    protocol="f-mix-v1",
    stage="RWC-Pop and BPSD windows at 8,000 updates",
    seeds=[20320110, 20320120, 20320130, 20320140, 20320150, 20320160],
    order=list(ARMS_MIX),
)
LOCKED_SECTIONS_MIX = dict(
    training=LOCKED_SECTIONS_AAM["training"],
    extra=dict(
        windows_per_update=8,
        song_weight=16 / 24,
        extra_weight=8 / 24,
        streams=dict(
            R=[RWC_STREAM, dict(source="replay", windows=4, rng_seed_offset=1000)],
            RB=[
                RWC_STREAM,
                dict(source="bpsd", windows=4, rng_seed_offset=3000, draw="piece by length"),
            ],
        ),
    ),
    normalization=LOCKED_SECTIONS_AAM["normalization"],
    bpsd=dict(
        recordings=124,
        works=32,
        versions=["AS35", "FG58", "FJ62", "WK64"],
        absent=[
            "Beethoven_Op049No2-01_FJ62",
            "Beethoven_Op057-01_FJ62",
            "Beethoven_Op081a-01_FG58",
            "Beethoven_Op101-01_FJ62",
        ],
        windows=5096,
        labelled_frames=535007,
        ignored=dict(type="maj7", frames=1313),
        hours_each_work_once=dict(labelled=3.550, dominant=0.987),
        label_differences=0,
        hours_rounding_seconds_per_recording=0.0005,
        allowed_level=[-0.53, 4.96],
        level_percentiles=[1, 99],
        overlap=dict(billboard_titles=883, shared_titles=0),
    ),
    parity=dict(probes=dict(aam=10), maximum_absolute_difference=1e-4),
    rights=dict(arms=["R", "RB"], file="NON-COMMERCIAL.txt"),
    decision=dict(
        checkpoint="last",
        base=dict(effect=2.0, overall_minimum=0.0),
        added=dict(effect=1.0, overall_minimum=0.0, selected_minimum=0.0),
        hurts=1.0,
        equal_count=LOCKED_SECTIONS_RWC["decision"]["equal_count"],
        few_songs=5,
        limits=LOCKED_SECTIONS_RWC["decision"]["limits"],
        luck_percent=dict(
            C0=dict(dict.fromkeys(LOCKED_SECTIONS_RWC["decision"]["limits"], 0.0), N=0.4),
            R=dict(dict.fromkeys(LOCKED_SECTIONS_RWC["decision"]["limits"], 0.0), swd=2.1, N=1.9),
        ),
        luck_of_any_limit_percent=dict(C0=0.4, R=4.0),
        bootstrap=LOCKED_SECTIONS_RWC["decision"]["bootstrap"],
        billboard_dev_songs=110,
        candidate_seed=20320110,
        if_not_adopted=LOCKED_SECTIONS_AAM["decision"]["if_not_adopted"],
    ),
)

# F-POP-v1: F-MIX-v1's arm R alone, after a first phase on songs + RWC (S), or after one on
# POP909-CL (P). The main phase is the same in all arms. `pop909` is the local data stage.
PLAN_POP = Path("configs/teachers/f-pop-v1.json")
ARMS_POP = ("R", "S", "P")
LOCKED_POP = {k: v for k, v in LOCKED_AAM.items() if k != "pretraining"} | dict(
    protocol="f-pop-v1",
    stage="a first phase on POP909-CL before songs + RWC",
    seeds=[20330110, 20330120, 20330130, 20330140, 20330150, 20330160],
    order=list(ARMS_POP),
    caps=dict(run_seconds=3000, total_seconds=36000, no_new_seed_after_session_seconds=36000),
)
LOCKED_SECTIONS_POP = dict(
    training=LOCKED_SECTIONS_MIX["training"],
    pretraining=dict(
        updates=1500,
        learning_rate=1e-4,
        windows_per_update=24,
        first_part_windows=16,
        streams=dict(
            S=[
                dict(source="songs", windows=16, rng_seed_offset=4000),
                dict(source="rwc", windows=4, rng_seed_offset=5000),
                dict(source="replay", windows=4, rng_seed_offset=6000),
            ],
            P=[dict(source="pop909", windows=24, rng_seed_offset=7000)],
        ),
    ),
    extra=dict(
        windows_per_update=8,
        song_weight=16 / 24,
        extra_weight=8 / 24,
        streams=dict.fromkeys(ARMS_POP, LOCKED_SECTIONS_MIX["extra"]["streams"]["R"]),
    ),
    normalization=LOCKED_SECTIONS_AAM["normalization"],
    pop909=POP_DATA_LIMITS,
    input_check=dict(percentiles=[1, 99]),
    parity=dict(probes=dict(aam=10), maximum_absolute_difference=1e-4),
    rights=dict(arms=list(ARMS_POP), file="NON-COMMERCIAL.txt"),
    decision=dict(
        checkpoint="last",
        effect=1.0,
        effect_over_recipe=1.0,
        overall_minimum=0.0,
        selected_minimum=0.0,
        hurts=1.0,
        equal_count=LOCKED_SECTIONS_MIX["decision"]["equal_count"],
        limits=LOCKED_SECTIONS_MIX["decision"]["limits"],
        luck_percent=LOCKED_SECTIONS_MIX["decision"]["luck_percent"]["R"],
        luck_of_any_limit_percent=4.0,
        rare_types=dict(
            maj7=dict(minimum_songs_better=10),
            sus4=dict(minimum_recall=10.0, minimum_songs_right=5, minimum_share_right=30.0),
            numbers_only=["sus2", "dim"],
        ),
        bootstrap=LOCKED_SECTIONS_MIX["decision"]["bootstrap"],
        billboard_dev_songs=110,
        candidate_seed=20330110,
        if_not_adopted=dict(
            protocol="f-mix-v1",
            arm="R",
            seed=20320110,
            checkpoint="last.pt, update 8,000",
            last_state_sha256="00b4da46efa88797a2a43e96a5ce6ac91d7d321dfa7962c03621408072777094",
        ),
    ),
)
SPECS = {
    "f-aux-v1": (LOCKED, LOCKED_SECTIONS, ARMS),
    "f-aux-v2": (LOCKED_V2, LOCKED_SECTIONS_V2, ARMS_V2),
    "f-len-v1": (LOCKED_LEN, LOCKED_SECTIONS_LEN, ARMS_LEN),
    "f-len-v2": (LOCKED_LEN_V2, LOCKED_SECTIONS_LEN_V2, ARMS_LEN_V2),
    "f-aam-v1": (LOCKED_AAM, LOCKED_SECTIONS_AAM, ARMS_AAM),
    "f-rwc-v1": (LOCKED_RWC, LOCKED_SECTIONS_RWC, ARMS_RWC),
    "f-mix-v1": (LOCKED_MIX, LOCKED_SECTIONS_MIX, ARMS_MIX),
    "f-pop-v1": (LOCKED_POP, LOCKED_SECTIONS_POP, ARMS_POP),
}


def load_plan(path=PLAN):
    plan = read_json(path)
    locked, sections, arms = SPECS.get(plan.get("protocol"), SPECS["f-aux-v1"])
    wrong = [k for k, v in locked.items() if plan.get(k) != v]
    for section, values in sections.items():
        wrong += [f"{section}.{k}" for k, v in values.items() if plan[section].get(k) != v]
    if locked is LOCKED_V2 and plan["auxiliary"] != read_json(PLAN)["auxiliary"]:
        wrong.append("auxiliary")
    if wrong or sorted(plan["arms"]) != sorted(arms):
        name = locked["protocol"].upper().replace("V", "v")
        raise ValueError(f"Config differs from the locked {name} protocol: " + ", ".join(wrong))
    for name, pin in plan["frozen_sources"].items():
        if lf_sha256(name) != pin:
            raise ValueError("Frozen source changed: " + name)
    return plan


def extra_source(plan):
    """The outside dataset of a study: dict(arm, name, rng_seed_offset), or None.

    `name` is the config section and the name of the cache file. F-AAM-v1's locked config predates
    the setting and names only its stream.
    """
    extra = plan.get("extra") or {}
    if "aam_rng_seed_offset" in extra:
        return dict(arm="A", name="aam", rng_seed_offset=extra["aam_rng_seed_offset"])
    return extra.get("source")


def source_inputs(plan, cache=None):
    """{outside dataset: (the plan that pins its input, its cache folder)}.

    F-MIX-v1 and F-POP-v1 have two: RWC exactly as F-RWC-v1 sealed it, under that study's own
    pins, and their own dataset.
    """
    if not (plan.get("extra") or {}).get("streams"):
        source = extra_source(plan)
        return {source["name"]: (plan, cache)} if source else {}
    (name,) = {
        part["source"]
        for section in (plan["extra"], plan.get("pretraining") or {})
        for parts in section.get("streams", {}).values()
        for part in parts
    } - {"rwc", "songs", "replay"}
    plans = {"rwc": load_plan(PLAN_RWC), name: dict(plan, extra=dict(source=dict(name=name)))}
    return {name: (view, Path(cache) / name if cache else None) for name, view in plans.items()}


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
