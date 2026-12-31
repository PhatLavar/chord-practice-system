"""Names the one candidate from F-POP-v1's verified verdict and loads it from its results ZIP.

    python -m acr.experiments.t10.candidate      # after the verification: fill the config's pins

ADOPT -> arm P of F-POP-v1. NOT ADOPTED -> arm R of F-MIX-v1. A missing, INVALID, smoke or
unverified verdict names nobody. The command writes hashes only; it opens no song and no score.
"""

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import tempfile

import torch

from acr.common.archives import MemberSource
from acr.common.hashing import lf_sha256, sha256_bytes, state_sha256
from acr.common.io import read_json
from acr.experiments.f_rwc import equal_count
from acr.experiments.t10.protocol import PLAN, Invalid, NotNamed, load_plan

MEMBERS = ("run.json", "summary.json", "last.pt")
RIGHTS = "NON-COMMERCIAL.txt"


@dataclass
class System:
    """One frozen network with its own input scaling. penalty None means plain argmax."""

    name: str
    model: object
    scalar: dict
    state_sha256: str
    penalty: float | None = None
    config: dict = field(default_factory=dict)
    rights: str = ""


def verified_verdict(plan):
    """(verdict file, verification record) of F-POP-v1, or NotNamed."""
    source = plan["candidate_source"]
    verdict_path, record_path = Path(source["verdict"]), Path(source["verification"])
    for path in (verdict_path, record_path):
        if not path.is_file():
            raise NotNamed(f"The candidate is not named yet: {path.as_posix()} does not exist")
    verdict, record = read_json(verdict_path), read_json(record_path)
    if verdict.get("protocol") != source["protocol"] or verdict.get("smoke") is not False:
        raise NotNamed("This is not the verdict of a full F-POP-v1 run")
    if verdict["plan_sha256_lf"] != lf_sha256(source["plan"]):
        raise NotNamed("F-POP-v1's verdict belongs to another config")
    if verdict["verdict"] not in {c["when"] for c in plan["candidates"].values()}:
        raise NotNamed(f"F-POP-v1's verdict is {verdict['verdict']}: this study waits")
    expected = dict(
        protocol=source["protocol"],
        status="verified",
        verdict=verdict["verdict"],
        verdict_sha256_lf=lf_sha256(verdict_path),
    )
    if wrong := [key for key, value in expected.items() if record.get(key) != value]:
        raise NotNamed("F-POP-v1's verdict is not verified: " + ", ".join(wrong))
    return verdict, record


def pins(plan):
    """What F-POP-v1's verified verdict adds to the config."""
    verdict, record = verified_verdict(plan)
    source = plan["candidate_source"]
    found = dict(
        verdict_sha256_lf=lf_sha256(source["verdict"]),
        verification_sha256_lf=lf_sha256(source["verification"]),
    )
    adopted = verdict["verdict"] == plan["candidates"]["P"]["when"]
    chosen = plan["candidates"]["P" if adopted else "R"]
    model = verdict["next_model"]
    if (model["protocol"], model["seed"]) != (chosen["protocol"], chosen["seed"]):
        raise NotNamed("F-POP-v1's verdict names another model than this protocol")
    own = dict(results_sha256=None, state_sha256=None)
    if adopted:
        own = dict(results_sha256=record["results_sha256"], state_sha256=model["last_state_sha256"])
    elif model["last_state_sha256"] != chosen["state_sha256"]:
        raise NotNamed("F-POP-v1's verdict names another state of arm R")
    return found, own


def fill(path=PLAN):
    """Write the pins into the config once. Filled pins are never changed."""
    plan = load_plan(path)
    found, own = pins(plan)
    sections = (plan["candidate_source"], found), (plan["candidates"]["P"], own)
    for section, values in sections:
        old = {key: section[key] for key in values}
        if old != values and any(value is not None for value in old.values()):
            raise ValueError("The config already holds other pins")
        section.update(values)
    text = json.dumps(plan, indent=2, ensure_ascii=False) + "\n"
    Path(path).write_text(text, encoding="utf-8", newline="\n")
    return choose(plan)


def choose(plan):
    """dict(arm, ...) of the one candidate, with its recorded dev Tetrads without HMM."""
    source = plan["candidate_source"]
    if source["verdict_sha256_lf"] is None or source["verification_sha256_lf"] is None:
        raise NotNamed("The candidate is not named yet: F-POP-v1's pins are empty")
    found, own = pins(plan)
    if any(source[key] != value for key, value in found.items()):
        raise Invalid("F-POP-v1's verdict or its verification changed after it was pinned")
    if any(plan["candidates"]["P"][key] != value for key, value in own.items()):
        raise Invalid("P's pins differ from F-POP-v1's verified verdict")
    arm = "R" if own["state_sha256"] is None else "P"
    chosen = plan["candidates"][arm]
    # R's verdict file is one of the config's frozen sources; P's was just checked.
    numbers = read_json(chosen.get("verdict", source["verdict"]))["verdict_numbers"]
    recorded = numbers[str(chosen["seed"])][arm]["tetrads"]
    return dict(chosen, arm=arm, recorded_tetrads=recorded)


def load(chosen):
    """The candidate's `System` (last checkpoint, no decoder yet) from its pinned results ZIP."""
    path, arm, seed = Path(chosen["results"]), chosen["arm"], chosen["seed"]
    if not path.is_file():
        raise Invalid(f"The results ZIP is missing: {path.as_posix()}")
    with MemberSource(path, path.stem) as archive, tempfile.TemporaryDirectory() as folder:
        if archive.archive_sha256 != chosen["results_sha256"]:
            raise Invalid("The candidate's results ZIP differs from its pin")
        prefix = f"full/{seed}/{arm}/"
        content = {name: archive.read(prefix + name) for name in (*MEMBERS, RIGHTS)}
        run = json.loads(content["run.json"])
        identity = run["identity"]
        problems = [
            name
            for name in (*MEMBERS[1:], RIGHTS)
            if sha256_bytes(content[name]) != run["artifact_sha256"][name]
        ]
        wanted = dict(protocol=chosen["protocol"], arm=arm, seed=seed, smoke=False)
        problems += [key for key, value in wanted.items() if identity[key] != value]
        if run["status"] != "complete" or problems:
            raise Invalid("The candidate's run record does not fit: " + ", ".join(problems))
        for name in MEMBERS:
            (Path(folder) / name).write_bytes(content[name])
        model = equal_count.load_model(folder, "last")
        saved = torch.load(Path(folder) / "last.pt", map_location="cpu", weights_only=True)
    state = state_sha256(model.state_dict())
    if state != chosen["state_sha256"] or saved["update"] != chosen["update"]:
        raise Invalid("The candidate's checkpoint differs from its pin")
    return System(
        name=arm,
        model=model.requires_grad_(False),
        scalar=chosen["normalization"],
        state_sha256=state,
        config=identity["config"]["model"],
        rights=content[RIGHTS].decode("utf-8"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    chosen = fill(parser.parse_args().plan)
    print(f"candidate: arm {chosen['arm']} of {chosen['protocol']}, seed {chosen['seed']}")
    print("state", chosen["state_sha256"])


if __name__ == "__main__":
    main()
