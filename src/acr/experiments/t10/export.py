"""Package the new teacher: only after REPLACE, its independent verification and PhatLavar's yes.

    python -m acr.experiments.t10.export --final-yes "<PhatLavar's words>" --date YYYY-MM-DD

`--final-yes` holds PhatLavar's own words, given after seeing the verdict and its warnings (T10-D7).
It has no default, and nobody else may fill it in: the program cannot check who typed it. The ZIP is
private and never enters Git. It is kept only if a replay from the ZIP itself equals the dev result.
"""

import argparse
from datetime import date
import io
import json
from pathlib import Path
import zipfile

import torch

from acr.common.hashing import lf_sha256, sha256_bytes, sha256_file, state_sha256
from acr.common.io import read_json
from acr.experiments.s2a import verify
from acr.experiments.t10 import candidate, rules
from acr.experiments.t10.candidate import RIGHTS, System
from acr.experiments.t10.protocol import PLAN, Invalid, load_plan
from acr.experiments.t10.run import DEV, Study, decode, infer
from acr.experiments.t10.sources import LocalSources
from acr.models.btc import BTCFrame, btc_symbols

FEATURES = ("src/acr/data/chroma.py", "src/acr/data/nnls.py")
OUTPUTS = 170


class Refused(RuntimeError):
    """The export's conditions do not hold."""


def permission(plan, words, day):
    """The verdict's summary, or Refused."""
    if not isinstance(words, str) or not words.strip():
        raise Refused("PhatLavar's final yes is missing")
    date.fromisoformat(day)
    folder = Path(plan["outputs"]["analysis"])
    record_path = Path(plan["outputs"]["verification"])
    for path in (folder / "summary.json", record_path):
        if not path.is_file():
            raise Refused(f"{path.as_posix()} does not exist")
    summary, record = read_json(folder / "summary.json"), read_json(record_path)
    if summary["verdict"] != rules.REPLACE:
        raise Refused(f"The verdict is {summary['verdict']}: T stays the teacher")
    expected = dict(
        protocol=plan["protocol"],
        status="verified",
        verdict=rules.REPLACE,
        summary_sha256=sha256_file(folder / "summary.json"),
    )
    if wrong := [key for key, value in expected.items() if record.get(key) != value]:
        raise Refused("The verdict is not verified: " + ", ".join(wrong))
    return summary


def members(plan, system, summary, words, day, tools):
    """{file name: bytes} of the bundle."""
    state = io.BytesIO()
    torch.save(dict(state_dict=system.model.state_dict()), state)
    decoder = dict(
        name="argmax" if system.penalty is None else "viterbi",
        penalty=system.penalty,
        emission="log_softmax of the 170 outputs",
        objective="sum of log p minus penalty times the number of changes",
    )
    analysis = Path(plan["outputs"]["analysis"])
    info = dict(
        protocol=plan["protocol"],
        candidate=summary["candidate"],
        state_sha256=system.state_sha256,
        model_config=system.config,
        normalization=system.scalar,
        decoder=decoder,
        vocabulary=btc_symbols(torch.arange(OUTPUTS)),
        features=dict(source_sha256_lf={p: lf_sha256(p) for p in FEATURES}, tools=tools),
        source_receipts=dict(
            summary_sha256=sha256_file(analysis / "summary.json"),
            verification_sha256=sha256_file(plan["outputs"]["verification"]),
        ),
        final_yes=dict(by="PhatLavar", words=words.strip(), date=day),
        rights="private and non-commercial, and so is every student of this teacher",
    )
    return {
        "teacher.pt": state.getvalue(),
        "teacher.json": (json.dumps(info, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        RIGHTS: (system.rights.strip() + "\n").encode("utf-8"),
    }


def write(path, content):
    root = Path(path).name.split(".")[0]
    manifest = {name: sha256_bytes(raw) for name, raw in content.items()}
    text = json.dumps(manifest, indent=2) + "\n"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in dict(content, **{"manifest.json": text.encode()}).items():
            archive.writestr(f"{root}/{name}", raw)


def load_bundle(path):
    """The teacher from the ZIP alone, every file checked against its manifest."""
    root = Path(path).name.split(".")[0]
    with zipfile.ZipFile(path) as archive:
        content = {n.removeprefix(root + "/"): archive.read(n) for n in archive.namelist()}
    manifest = json.loads(content.pop("manifest.json"))
    if {name: sha256_bytes(raw) for name, raw in content.items()} != manifest:
        raise Invalid("The bundle differs from its manifest")
    info = json.loads(content["teacher.json"])
    model = BTCFrame(info["model_config"])
    saved = torch.load(io.BytesIO(content["teacher.pt"]), map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"], strict=True)
    if state_sha256(model.state_dict()) != info["state_sha256"]:
        raise Invalid("The bundle holds another state")
    return System(
        name=info["candidate"]["arm"],
        model=model.eval().requires_grad_(False),
        scalar=info["normalization"],
        state_sha256=info["state_sha256"],
        penalty=info["decoder"]["penalty"],
        config=info["model_config"],
        rights=content[RIGHTS].decode("utf-8"),
    )


def replays(study, system, summary):
    """Does the bundle give the dev numbers of the study again?"""
    references = study.references(DEV)
    items = infer(system, study.sources.folder(DEV), references)
    scorer = study.scorer(DEV, references)
    found = study.measure(DEV, "bundle", scorer, decode(items, system.penalty))["points"]
    name = "candidate argmax" if system.penalty is None else "candidate + HMM"
    expected = summary["systems"][DEV][name]["points"]
    return all(abs(found[key] - value) <= 1e-9 for key, value in expected.items())


def export(plan, sources, words, day):
    """Returns the ZIP's path and sha256."""
    summary = permission(plan, words, day)
    target = Path(plan["outputs"]["bundle"])
    if target.exists():
        raise FileExistsError("Refusing to overwrite " + target.as_posix())
    system = sources.systems(verify.Checks())["candidate"]
    if system.state_sha256 != summary["candidate"]["state_sha256"]:
        raise Invalid("The candidate is not the one of the verdict")
    system.penalty = summary["decoder"]["penalty"]
    tools = read_json(sources.folder(DEV) / "metadata.json").get("identity", {}).get("tools")
    target.parent.mkdir(parents=True, exist_ok=True)
    draft = target.with_name(target.name + ".draft")
    write(draft, members(plan, system, summary, words, day, tools))
    study = Study(plan, sources, access=None, frozen=None)
    if not replays(study, load_bundle(draft), summary):
        draft.unlink()
        raise Invalid("A replay from the bundle does not give the dev result")
    draft.replace(target)
    return dict(path=target.as_posix(), sha256=sha256_file(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--final-yes", required=True, metavar="WORDS", help="PhatLavar's own words")
    parser.add_argument("--date", required=True, metavar="YYYY-MM-DD")
    args = parser.parse_args()
    plan = load_plan(args.plan)
    permission(plan, args.final_yes, args.date)  # before anything is loaded
    sources = LocalSources(plan, candidate.choose(plan))
    print(json.dumps(export(plan, sources, args.final_yes, args.date), indent=2))


if __name__ == "__main__":
    main()
