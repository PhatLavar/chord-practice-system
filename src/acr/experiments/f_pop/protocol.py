"""F-POP-v1's locked numbers of stage 1. Stage 2 adds its own when the data stage has passed."""

from pathlib import Path

from acr.common.hashing import lf_sha256
from acr.common.io import read_json

PROTOCOL = "f-pop-v1"
CONFIG = Path("configs/teachers/f-pop-v1.json")
NOTE = "80eb72b50a8286668820fe9730bc4e6f495745359f6f6ee436a8d8f9449b7f60"
LIMITS = dict(
    seed=20330100,
    inventory=dict(songs=906, other_members=["POP909_processed/metadata.csv"], tempo_events=1),
    label_code=dict(minimum_marker_share=0.999, different_frames=0),
    note_check=dict(
        minimum_share=0.7,
        minimum_hours=0.1,
        minimum_songs=10,
        must_pass=["maj", "min"],
        maximum_songs_at_another_pitch=20,
        errors=dict(
            roots_up=1,
            below_share=0.5,
            moved_songs=20,
            moved_semitones=3,
            minimum_named=18,
        ),
    ),
    preset_check=dict(minimum_per_role=2),
    pilot=dict(songs=12, maximum_hours=5.0),
    bad_files=dict(
        end_seconds=0.1,
        minimum_peak=0.01,
        maximum_full_scale_share=0.01,
        maximum_empty_chroma_share=0.02,
        maximum_songs=20,
    ),
    timing=dict(margin=0.05, within=0.1, minimum_share=0.8, minimum_caught=0.9),
    pitch_check=dict(minimum_win_share=0.8, maximum_flagged_share=0.02),
    controls=dict(K1_songs=100, K1_minimum_followed_share=0.9),
    allowed_level=[-0.53, 4.96],
    minimum_hours=dict(labelled=30.0, maj7=0.5, sus=1.0),
)
RENDERING = dict(
    tempos=[80, 90, 100, 110, 125],
    settings=dict(rms_dbfs=-20.0, maximum_peak=0.99),
    bass=dict(share=0.5, below_midi=48),
    drums=dict(share=0.75, meters=["4/4", "3/4"], patterns=3),
    piano_shares=dict(piano=0.4, electric_piano=0.2, guitar=0.2, strings=0.1, organ=0.1),
)
WORKERS = 6


def differences(plan):
    """Names of the config values that are not the protocol's."""
    spec, wrong = plan["pop909"], []
    wrong += [name for name, value in LIMITS.items() if spec.get(name) != value]
    render = spec["rendering"]
    if render["tempos"] != RENDERING["tempos"]:
        wrong.append("tempos")
    for part in ("settings", "bass", "drums"):
        wrong += [f"{part}.{k}" for k, v in RENDERING[part].items() if render[part].get(k) != v]
    piano = render["instruments"]["PIANO"]
    if {name: group["share"] for name, group in piano.items()} != RENDERING["piano_shares"]:
        wrong.append("instruments.PIANO")
    options = render["settings"]["options"]
    if not options["synth.reverb.active"] or options["synth.chorus.active"]:
        wrong.append("effects")
    if spec["compute"]["workers"] > WORKERS:
        wrong.append("workers")
    return wrong


def load(path=CONFIG):
    plan = read_json(path)
    if plan["protocol"] != PROTOCOL or plan["locked"]["protocol_notes"][0]["sha256"] != NOTE:
        raise ValueError("Not the config of the locked F-POP-v1 protocol")
    if wrong := differences(plan):
        raise ValueError("Config differs from the locked F-POP-v1 protocol: " + ", ".join(wrong))
    for name, pin in plan["frozen_sources"].items():
        if lf_sha256(name) != pin:
            raise ValueError("Frozen source changed: " + name)
    return plan
