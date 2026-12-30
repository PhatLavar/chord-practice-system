"""One results ZIP of an F-AUX study and restore of its finished runs in a new session.

    python -m acr.experiments.f_aux.export --work runs/f-aux-v1 --output <...>/f-aux-v1-results.zip

The ZIP holds predictions, logs, checkpoints and receipts; no audio and no clip or dataset features.
"""

import argparse
import json
from pathlib import Path
import shutil
import zipfile

from acr.common.archives import check_names
from acr.common.hashing import sha256_file
from acr.common.io import read_json
from acr.experiments.f_aux.protocol import PLAN, load_plan
from acr.experiments.f_aux.score import missing_runs

SOURCES = ("src/acr/**/*.py", "splits/*.csv", "pyproject.toml", "requirements-*.txt")
STUDY_SOURCES = {
    "f-aux-v1": ("configs/teachers/f-aux-v1.json", "notebooks/teachers/t02_f_aux.ipynb"),
    # v2's config repeats v1's auxiliary section and is checked against it.
    "f-aux-v2": (
        "configs/teachers/f-aux-v1.json",
        "configs/teachers/f-aux-v2.json",
        "notebooks/teachers/t03_f_aux_confirm.ipynb",
    ),
    "f-len-v1": ("configs/teachers/f-len-v1.json", "notebooks/teachers/t04_f_len.ipynb"),
    "f-len-v2": ("configs/teachers/f-len-v2.json", "notebooks/teachers/t05_f_len_16k.ipynb"),
    "f-aam-v1": (
        "configs/teachers/f-aam-v1.json",
        "notebooks/teachers/t06_f_aam.ipynb",
        "reports/teachers/f-aam-v1/data-s*.*",
    ),
    "f-rwc-v1": (
        "configs/teachers/f-rwc-v1.json",
        "notebooks/teachers/t07_f_rwc.ipynb",
        "reports/teachers/f-rwc-v1/data-stage.json",
    ),
    # RWC's input is checked against F-RWC-v1's config.
    "f-mix-v1": (
        "configs/teachers/f-rwc-v1.json",
        "configs/teachers/f-mix-v1.json",
        "notebooks/teachers/t08_f_mix.ipynb",
        "reports/teachers/f-mix-v1/data-stage.json",
    ),
    "f-pop-v1": (
        "configs/teachers/f-rwc-v1.json",
        "configs/teachers/f-pop-v1.json",
        "notebooks/teachers/t09_f_pop.ipynb",
        "reports/teachers/f-pop-v1/data-stage.json",
        "reports/teachers/f-pop-v1/draws.json",
    ),
}
FORBIDDEN = (".wav", ".mp3", ".flac")


def export(work, output, plan_path=PLAN):
    """`work` holds full/, smoke/, checks/. Returns the ZIP and the runs still missing."""
    work, output, plan = Path(work), Path(output), load_plan(plan_path)
    name = plan["results"]["name"]
    if output.name != name or output.exists() or output.resolve().is_relative_to(work.resolve()):
        raise ValueError("Use a fresh output outside the runs, named " + name)
    root, manifest = Path(name).stem, {}
    missing = missing_runs(work / "full", plan)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".part")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:

        def add(path, member):
            if path.suffix in FORBIDDEN:
                raise ValueError("Audio must not be exported: " + str(path))
            archive.write(path, f"{root}/{member}")
            manifest[member] = sha256_file(path)

        for part in ("full", "smoke", "checks"):
            for path in sorted((work / part).rglob("*")):
                # Toy checkpoints only double the download.
                if path.is_file() and not (part == "smoke" and path.suffix == ".pt"):
                    add(path, path.relative_to(work).as_posix())
        for pattern in (*SOURCES, *STUDY_SOURCES[plan["protocol"]]):
            for path in sorted(Path().glob(pattern)):
                add(path, "inputs/" + path.as_posix())
        if rights := plan.get("rights"):
            archive.writestr(f"{root}/{rights['file']}", rights["text"] + "\n")
        record = dict(protocol=plan["protocol"], missing_runs=missing, files=manifest)
        archive.writestr(f"{root}/export_manifest.json", json.dumps(record, indent=2) + "\n")
    temporary.replace(output)
    return output, missing


def restore(input_root, work, plan_path=PLAN):
    """Copy finished runs of an attached earlier results ZIP (or its expanded folder).

    Only this study's own results count: another study's ZIP has another name and is ignored.
    """
    plan, work = load_plan(plan_path), Path(work)
    root = Path(plan["results"]["name"]).stem
    zips = sorted(Path(input_root).rglob(plan["results"]["name"]))
    folders = sorted(p.parent for p in Path(input_root).rglob("export_manifest.json"))
    folders = [p for p in folders if p.name == root]
    if len(zips) + len(folders) > 1:
        raise ValueError("Attach at most one earlier results archive")
    if not zips and not folders:
        return []
    staging = work.with_name(work.name + ".restore")
    if staging.exists():
        shutil.rmtree(staging)
    if zips:
        with zipfile.ZipFile(zips[0]) as archive:
            check_names(archive.namelist(), root + "/")
            archive.extractall(staging)
        source = staging / root
    else:
        source = folders[0]
    files = read_json(source / "export_manifest.json")["files"]
    restored, seeds = [], {str(seed) for seed in plan["seeds"]}
    for folder in sorted((source / "full").glob("*/*")):
        target = work / "full" / folder.parent.name / folder.name
        record = read_json(folder / "run.json") if (folder / "run.json").is_file() else {}
        finished = folder.name in plan["order"] and record.get("status") == "complete"
        finished = finished and folder.parent.name in seeds
        for path in (folder, *folder.rglob("*")):
            member = path.relative_to(source).as_posix()
            if path.is_file() and sha256_file(path) != files.get(member):
                raise ValueError("Restored file differs from its manifest: " + member)
        if target.exists():
            continue
        # Stopped runs come along too: their seconds count and their cause must be recorded.
        if folder.is_file():  # the recorded cause of a whole seed set aside
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(folder, target)
            continue
        shutil.copytree(folder, target)
        if finished:
            restored.append(f"{folder.parent.name}/{folder.name}")
    if staging.exists():
        shutil.rmtree(staging)
    return restored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path, missing = export(args.work, args.output, args.plan)
    print(path, round(path.stat().st_size / 2**20, 1), "MiB; missing runs:", missing or "none")


if __name__ == "__main__":
    main()
