"""Restore exact B13 teachers and generate auditable train-only hard targets once."""

from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import time
import zipfile

import numpy as np
import torch

from acr.data.student import align_predictions, load_inputs, project_components
from acr.data.event_tokens import decode_events
from acr.data.guitarset.cqt import digest
from acr.data.multicorpus import read
from acr.evaluation.ted import merge_timeline
from acr.models.btc import BTCFrame, btc_to_project, predict_frames, verify_vendor
from acr.models.ted import greedy_tokens, load_author
from acr.training.btc import device_info, state_hash, write_json
from acr.training.student import load_plan

INPUT_NAME = "s1-frozen-fe-teachers-v1.zip"


def input_members():
    """Only original pinned metadata and the two selected weights are required."""
    return {"export_manifest.json"} | {
        f"full/billboard/{family}/train/{name}"
        for family in ("btc", "ted")
        for name in ("run.json", "metrics.json", "inputs.json", "best.pt")
    }


class Bundle:
    """Original/compact pinned ZIP or expanded directory; never extract files."""

    def __init__(self, path, spec, kind):
        self.path, self.archive = Path(path), None
        self.compact, self.archive_sha256 = False, None
        self.root = spec["root"] + "/"
        if self.path.is_file():
            self.archive_sha256 = digest(self.path)
            self.archive = zipfile.ZipFile(self.path)
            for name in self.archive.namelist():
                p = PurePosixPath(name)
                if (
                    p.is_absolute()
                    or ".." in p.parts
                    or "\\" in name
                    or not name.startswith(self.root)
                ):
                    self.archive.close()
                    raise ValueError("Unsafe/unexpected input archive path")
            if (
                len(set(self.archive.namelist())) != len(self.archive.namelist())
                or self.archive.testzip()
            ):
                self.archive.close()
                raise ValueError("Duplicate or corrupt input ZIP")
            if self.archive_sha256 != spec[kind + "_sha256"]:
                try:
                    expected = {self.root + name for name in input_members()}
                    if set(self.archive.namelist()) != expected:
                        raise ValueError("Not an original archive or exact compact teacher bundle")
                    manifest_raw = self.read("export_manifest.json")
                    if hashlib.sha256(manifest_raw).hexdigest() != spec["manifest_sha256"]:
                        raise ValueError("Compact bundle original manifest differs")
                    manifest = json.loads(manifest_raw)
                    for family in ("btc", "ted"):
                        stem = f"full/billboard/{family}/train/"
                        for name in ("run.json", "metrics.json", "inputs.json"):
                            if (
                                hashlib.sha256(self.read(stem + name)).hexdigest()
                                != manifest[stem + name]
                            ):
                                raise ValueError("Compact bundle metadata differs: " + stem + name)
                        run = json.loads(self.read(stem + "run.json"))
                        if (
                            hashlib.sha256(self.read(stem + "best.pt")).hexdigest()
                            != run["artifact_sha256"]["best.pt"]
                        ):
                            raise ValueError("Compact bundle selected weight differs")
                    self.compact = True
                except Exception:
                    self.archive.close()
                    raise
        elif self.path.is_dir():
            if (self.path / spec["root"]).is_dir():
                self.path = self.path / spec["root"]
        else:
            raise FileNotFoundError(path)

    def read(self, relative):
        return (
            self.archive.read(self.root + relative)
            if self.archive
            else (self.path / relative).read_bytes()
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self.archive:
            self.archive.close()


def find_inputs(root, plan):
    """Prefer the Kaggle-safe compact ZIP; expanded/original inputs also retain pins."""
    root, spec = Path(root), plan["teachers"]
    compact = sorted(p for p in root.rglob(INPUT_NAME) if p.is_file())
    if compact:
        if len(compact) != 1:
            raise FileNotFoundError("Attach exactly one " + INPUT_NAME)
        with Bundle(compact[0], spec, "results") as bundle:
            if not bundle.compact:
                raise ValueError("Expected the compact nine-member teacher bundle")
        return dict(results=compact[0], checkpoints=compact[0])
    evidence = read(plan["teacher_evidence"])["teachers"]
    found = {}
    for kind in ("results", "checkpoints"):
        files = [
            p
            for p in root.rglob(Path(spec[kind]).name)
            if p.is_file() and digest(p) == spec[kind + "_sha256"]
        ]
        if files:
            candidates = files
        elif kind == "results":
            candidates = [
                p.parent
                for p in root.rglob("export_manifest.json")
                if digest(p) == spec["manifest_sha256"]
            ]
        else:
            candidates = [
                p.parents[4]
                for p in root.rglob("full/billboard/btc/train/best.pt")
                if digest(p) == evidence["F"]["checkpoint_sha256"]
                and (p.parents[4] / "full/billboard/ted/train/best.pt").is_file()
                and digest(p.parents[4] / "full/billboard/ted/train/best.pt")
                == evidence["E"]["checkpoint_sha256"]
            ]
        unique = sorted(set(p.resolve() for p in candidates))
        if len(unique) != 1:
            raise FileNotFoundError(
                f"Attach {INPUT_NAME} (recommended), or original B13 {Path(spec[kind]).name}/expanded contents; matched: {unique}"
            )
        found[kind] = unique[0]
    return found


def restore(plan_path, output, results_source=None, checkpoints_source=None):
    plan, output = load_plan(plan_path), Path(output)
    if output.exists():
        info = read(output / "info.json")
        if info["plan_sha256"] != digest(Path(plan_path)):
            raise ValueError("Restored teachers belong to another protocol")
        for teacher in ("F", "E"):
            if digest(output / (teacher + ".pt")) != info[teacher]["checkpoint_sha256"]:
                raise ValueError("Restored teacher bytes changed")
        return info
    spec = plan["teachers"]
    evidence = read(plan["teacher_evidence"])["teachers"]
    payloads, info = {}, dict(plan_sha256=digest(Path(plan_path)), sources={}, consumed={})
    with ExitStack() as stack:
        result = stack.enter_context(Bundle(results_source or spec["results"], spec, "results"))
        weights = stack.enter_context(
            Bundle(checkpoints_source or spec["checkpoints"], spec, "checkpoints")
        )
        raw_manifest = result.read("export_manifest.json")
        if hashlib.sha256(raw_manifest).hexdigest() != spec["manifest_sha256"]:
            raise ValueError("Frozen result manifest differs")
        manifest = json.loads(raw_manifest)

        def get(path):
            raw = result.read(path)
            if hashlib.sha256(raw).hexdigest() != manifest[path]:
                raise ValueError("Consumed original result member changed: " + path)
            info["consumed"][path] = manifest[path]
            return json.loads(raw)

        for teacher, family in (("F", "btc"), ("E", "ted")):
            prefix = f"full/billboard/{family}/train/"
            run, metrics, inputs = [get(prefix + n + ".json") for n in ("run", "metrics", "inputs")]
            pin = evidence[teacher]
            payload = weights.read(prefix + "best.pt")
            if (
                run["status"] != "complete"
                or run["identity"]["arm"] != "billboard"
                or metrics["selected_state_sha256"] != pin["state_sha256"]
                or metrics["selected_update"] != pin["update"]
                or hashlib.sha256(payload).hexdigest() != pin["checkpoint_sha256"]
            ):
                raise ValueError("Selected teacher differs from frozen B13 evidence")
            info[teacher] = dict(
                pin,
                parameter_count=run["parameter_count"],
                model_config=run["identity"]["frontend"]["model_config"],
                normalization=inputs["normalization"],
                seed=run["identity"]["plan"]["seed"],
            )
            payloads[teacher] = payload
        for kind, bundle in (("results", result), ("checkpoints", weights)):
            info["sources"][kind] = dict(
                path=str(bundle.path),
                format="compact_zip" if bundle.compact else "zip" if bundle.archive else "expanded",
                archive_sha256=bundle.archive_sha256,
                original_archive_sha256=spec[kind + "_sha256"],
                verification="Pinned original manifest/consumed members and both selected checkpoint bytes; compact archive has its own hash, expanded input has no archive-level hash",
            )
    output.mkdir(parents=True)
    for teacher, payload in payloads.items():
        (output / (teacher + ".pt")).write_bytes(payload)
    write_json(output / "info.json", info)
    return info


def package_inputs(plan_path, output):
    """Copy nine original members unchanged; do not rename record IDs or alter models."""
    plan, output = load_plan(plan_path), Path(output)
    if output.name != INPUT_NAME or output.exists() or output.with_suffix(".zip.part").exists():
        raise ValueError("Use a fresh output path named " + INPUT_NAME)
    spec = plan["teachers"]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.part")
    with Bundle(spec["results"], spec, "results") as results, Bundle(
        spec["checkpoints"], spec, "checkpoints"
    ) as weights:
        with zipfile.ZipFile(temporary, "x", zipfile.ZIP_DEFLATED) as archive:
            for name in sorted(input_members()):
                source = weights if name.endswith(".pt") else results
                archive.writestr(spec["root"] + "/" + name, source.read(name))
    # Verify complete compact inventory, original metadata and selected weight bytes.
    with Bundle(temporary, spec, "results") as verified:
        if not verified.compact:
            raise ValueError("Packaging did not produce a compact bundle")
    temporary.replace(output)
    return output


def frozen_model(folder, teacher, plan, device):
    info = read(Path(folder) / "info.json")[teacher]
    path = Path(folder) / (teacher + ".pt")
    if digest(path) != info["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint bytes changed")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if teacher == "F":
        verify_vendor()
        model = BTCFrame(info["model_config"])
    else:
        model = load_author(plan["upstream"], vocabulary_size=289).ChordTransformer(
            **info["model_config"]
        )
    model.load_state_dict(saved["state_dict"], strict=True)
    if state_hash(model) != info["state_sha256"] or saved["update"] != info["update"]:
        raise ValueError("Restored model state differs")
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def predict_events(model, features, rows, device, max_tokens):
    intervals, labels, generated = [], [], []
    for row in sorted(rows, key=lambda r: r["start"]):
        observed = row["observed_duration"]
        if observed:
            x = (
                torch.from_numpy(np.array(features[row["feature"]], copy=True))
                .unsqueeze(0)
                .to(device)
            )
            output = greedy_tokens(model, x, observed, max_tokens=max_tokens, vocabulary_size=289)
            decoded = decode_events(output["tokens"], observed, vocabulary_size=289)
            for a, b, label in decoded:
                intervals.append([row["start"] + a, row["start"] + b])
                labels.append(label)
        else:
            output = dict(tokens=[], forced_stop=False)
        if observed < row["duration"]:
            intervals.append([row["start"] + observed, row["start"] + row["duration"]])
            labels.append(-100)
        generated.append(
            {k: row[k] for k in ("crop", "start", "duration", "observed_duration")} | output
        )
    return (*merge_timeline(intervals, labels), generated)


def target_identity(plan_path, info, data, smoke, device="cpu"):
    files = [
        "src/acr/data/student.py",
        "src/acr/experiments/student_targets.py",
        "src/acr/models/btc.py",
        "src/acr/models/ted.py",
        "src/acr/data/event_tokens.py",
        "src/acr/vocabulary.py",
    ]
    return dict(
        protocol="s1-train-only-target-bank-v1",
        plan_sha256=digest(Path(plan_path)),
        smoke=smoke,
        device=device_info(device),
        torch=torch.__version__,
        numpy=np.__version__,
        teachers={
            t: {k: info[t][k] for k in ("checkpoint_sha256", "state_sha256", "update")}
            for t in ("F", "E")
        },
        normalization=info["F"]["normalization"],
        cache_metadata_sha256=data["cache_metadata_sha256"],
        roster={c: sorted(songs) for c, songs in data["train"].items()},
        source_sha256_lf={
            f: hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in files
        },
    )


def validate_targets(folder, expected):
    folder = Path(folder)
    meta = read(folder / "metadata.json")
    if meta["status"] != "complete" or meta["identity"] != expected:
        raise ValueError("Train target bank identity/status differs")
    roster = {c + "/" + rid for c, ids in expected["roster"].items() for rid in ids}
    if set(meta["records"]) != roster or any(
        r["partition"] != "train" for r in meta["records"].values()
    ):
        raise ValueError("Target bank contains missing or non-train recordings")
    for name, checksum in meta["artifact_sha256"].items():
        if digest(folder / name) != checksum:
            raise ValueError("Teacher target artifact changed: " + name)
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    if actual != set(meta["artifact_sha256"]) | {"metadata.json"}:
        raise ValueError("Unexpected target-bank files")
    return meta


def generate(plan_path, teachers, output, device="cpu", smoke=False):
    plan, output = load_plan(plan_path), Path(output)
    torch.set_num_threads(4)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    info = read(Path(teachers) / "info.json")
    if info["plan_sha256"] != digest(Path(plan_path)):
        raise ValueError("Teacher restoration protocol differs")
    data = load_inputs(plan, info["F"]["normalization"], smoke)
    expected = target_identity(plan_path, info, data, smoke, device)
    if output.exists():
        meta = read(output / "metadata.json")
        if meta["identity"] != expected:
            raise ValueError("Partial target bank belongs to different teachers/data/code")
        if meta["status"] == "complete":
            return validate_targets(output, expected)
        if meta["status"] not in ("generating", "failed"):
            raise ValueError("Unknown target cache state")
        for name, checksum in meta["artifact_sha256"].items():
            if digest(output / name) != checksum:
                raise ValueError("Sealed partial target changed")
    else:
        output.mkdir(parents=True)
        meta = dict(
            status="generating",
            identity=expected,
            artifact_sha256={},
            records={},
            elapsed_seconds=0.0,
        )
    models = {t: frozen_model(teachers, t, plan, device) for t in ("F", "E")}
    before = {t: state_hash(m) for t, m in models.items()}
    started, previous = time.monotonic(), meta["elapsed_seconds"]

    def seal():
        temporary = output / "metadata.json.part"
        write_json(temporary, meta)
        temporary.replace(output / "metadata.json")

    meta["status"] = "generating"
    meta.pop("error", None)
    seal()
    count = 0
    try:
        for corpus, songs in data["train"].items():
            (output / corpus).mkdir(exist_ok=True)
            for rid, song in sorted(songs.items()):
                count += 1
                name = corpus + "/" + rid
                if name in meta["records"]:
                    continue
                elapsed = previous + time.monotonic() - started
                if elapsed > plan["target_runtime_cap_seconds"]:
                    raise TimeoutError("Target-generation cap reached; preserve bank and review")
                rows = [r for r in data["crops"][corpus] if r["recording"] == rid]
                if not rows or any(r["partition"] != "train" for r in rows):
                    raise ValueError("Targets require all and only training feature crops")
                f = btc_to_project(predict_frames(models["F"], song["x"]).argmax(0)).numpy()
                intervals, labels, crops = predict_events(
                    models["E"], data["features"], rows, device, plan["max_tokens"]
                )
                e = align_predictions(intervals, labels, song["times"])
                arrays = dict(
                    times=song["times"],
                    F=project_components(f),
                    E=project_components(e),
                    F_project=f,
                    E_project=e,
                )
                temporary = output / (name + ".npz.part")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, **arrays)
                temporary.replace(output / (name + ".npz"))
                write_json(
                    output / (name + ".json"),
                    dict(corpus=corpus, recording=rid, partition="train", E_crops=crops),
                )
                for suffix in (".npz", ".json"):
                    meta["artifact_sha256"][name + suffix] = digest(output / (name + suffix))
                weights = song["weights"]
                meta["records"][name] = dict(
                    partition="train",
                    frames=len(weights),
                    observed_seconds=float(weights.sum()),
                    forced_stops=sum(c["forced_stop"] for c in crops),
                    crops=len(crops),
                    component_seconds={
                        t: [float(weights[arrays[t][:, j] >= 0].sum()) for j in range(2)]
                        for t in ("F", "E")
                    },
                )
                meta["elapsed_seconds"] = previous + time.monotonic() - started
                seal()
                print(
                    f"Generated train targets {count}/{sum(len(s) for s in data['train'].values())}: {name}",
                    flush=True,
                )
        if any(state_hash(m) != before[t] for t, m in models.items()):
            raise ValueError("Target inference changed frozen weights")
        meta.update(
            status="complete",
            elapsed_seconds=previous + time.monotonic() - started,
            frozen_states_before=before,
            frozen_states_after={t: state_hash(m) for t, m in models.items()},
        )
        seal()
        return validate_targets(output, expected)
    except Exception as error:
        meta.update(
            status="failed", error=str(error), elapsed_seconds=previous + time.monotonic() - started
        )
        seal()
        raise
