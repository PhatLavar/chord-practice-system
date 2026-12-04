"""Read-only diagnosis of unknown-289 output, using a frozen B3 teacher pair.

No training, replacement decoding, checkpoint selection or pseudo-label generation.
Teacher-forced probabilities are conditional diagnostics, not calibrated confidence.
"""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from acr.data.event_tokens import allowed_next, decode_events
from acr.data.guitarset.labels import map_symbol
from acr.models.ted import load_author
from acr.training.ted import batch, state_hash


def events(row):
    return decode_events(row["tokens"], row["duration"], vocabulary_size=289)


def target_summary(rows):
    admitted = [r for r in rows if r["tokens"] is not None]
    decoded = [events(r) for r in admitted]
    return dict(
        crops=len(rows),
        encodable_crops=len(admitted),
        excluded_target_crops=len(rows) - len(admitted),
        events=sum(map(len, decoded)),
        unknown_events=sum(c == -100 for seq in decoded for _, _, c in seq),
        no_chord_events=sum(c == 0 for seq in decoded for _, _, c in seq),
        all_unknown_crops=sum(all(c == -100 for _, _, c in seq) for seq in decoded),
        first_unknown_crops=sum(seq[0][2] == -100 for seq in decoded),
        short_crops=sum(r["duration"] < 25.6 - 1e-8 for r in admitted),
        seconds=sum(r["duration"] for r in admitted),
        unknown_seconds=sum(b - a for seq in decoded for a, b, c in seq if c == -100),
    )


@lru_cache(maxsize=None)
def reference_group(symbol):
    return {
        "exact_pitch_set": "supported_chord",
        "root_gate_only": "oov_known_root",
        "unknown": "annotation_X",
        "no_chord": "no_chord_N",
    }[map_symbol(symbol)["status"]]


def reference_slices(reference, start, duration):
    """Cover a crop continuously; actual annotation X and missing coverage stay separate."""
    end = start + duration
    cursor = start
    result = []
    for event in reference["events"]:
        left = max(start, event["time"])
        right = min(end, event["time"] + event["duration"])
        if right <= left:
            continue
        if left < cursor - 1e-7:
            raise ValueError("Overlapping reference intervals")
        if left > cursor + 1e-7:
            result.append((cursor - start, left - start, "missing_annotation"))
        result.append((max(cursor, left) - start, right - start, reference_group(event["value"])))
        cursor = right
    if cursor < end - 1e-7:
        result.append((cursor - start, duration, "missing_annotation"))
    if abs(sum(b - a for a, b, _ in result) - duration) > 1e-6:
        raise ValueError("Reference coverage mismatch")
    return result


def free_summary(predictions, references, index):
    confusion = defaultdict(Counter)
    counts = Counter()
    details = []
    targets = {(r["recording"], r["crop"]): r for r in index if r["partition"] == "validation"}
    if set(targets) != {(r["recording"], r["crop"]) for r in predictions}:
        raise ValueError("Predictions do not cover validation audio crops")
    for row in predictions:
        decoded = events(row)
        target = targets[row["recording"], row["crop"]]
        if (row["start"], row["duration"]) != (target["start"], target["duration"]):
            raise ValueError("Prediction and target crop geometry differ")
        raw = reference_slices(references[row["recording"]], row["start"], row["duration"])
        unknown = sum(b - a for a, b, c in decoded if c == -100)
        all_unknown = all(c == -100 for _, _, c in decoded)
        for a, b, c in decoded:
            predicted = "X" if c == -100 else ("N" if c == 0 else "known_chord")
            for left, right, group in raw:
                overlap = max(0, min(b, right) - max(a, left))
                confusion[group][predicted] += overlap
        counts.update(
            crops=1,
            events=len(decoded),
            first_X=int(decoded[0][2] == -100),
            all_X=int(all_unknown),
            single_X=int(all_unknown and len(decoded) == 1),
            forced_stop=int(row["forced_stop"]),
        )
        counts["seconds"] += row["duration"]
        counts["X_seconds"] += unknown
        if decoded[-1][2] == -100:
            counts["final_X_hold_seconds"] += decoded[-1][1] - decoded[-1][0]
        if target["tokens"] is not None:
            gold = events(target)
            counts["encodable_crops"] += 1
            counts["first_X_target_known"] += int(decoded[0][2] == -100 and gold[0][2] > 0)
            counts["first_X_target_X"] += int(decoded[0][2] == -100 and gold[0][2] == -100)
            counts["target_onset_after_last_prediction"] += int(gold[-1][0] > decoded[-1][0])
        details.append(
            dict(
                recording=row["recording"],
                crop=row["crop"],
                duration=row["duration"],
                short=row["duration"] < 25.6 - 1e-8,
                X_seconds=unknown,
                all_X=all_unknown,
                first_X=decoded[0][2] == -100,
                events=len(decoded),
            )
        )
    return dict(counts=dict(counts), raw_reference_seconds=dict(confusion)), details


def phase(position, token):
    if token == 287:
        return "eos"
    if position == 0:
        return "initial_time"
    return ("next_time", "root", "quality")[position % 3]


def add_token(groups, extras, logits, tokens, position, duration):
    wanted = tokens[position + 1]
    name = phase(position, wanted)
    allowed = allowed_next(tokens[: position + 1], duration, vocabulary_size=289)
    if wanted not in allowed:
        raise ValueError("Target violates the inference grammar")
    predicted = allowed[int(logits[allowed].argmax())]
    group = groups[name]
    group["tokens"] += 1
    group["ce_sum"] += float(F.cross_entropy(logits.unsqueeze(0), torch.tensor([wanted])))
    group["grammar_correct"] += int(predicted == wanted)
    if name == "root":
        bucket = ("first" if position == 1 else "later") + (
            "_special_root" if wanted == 269 else "_known_root"
        )
        extra = extras[bucket]
        extra["tokens"] += 1
        extra["correct"] += int(predicted == wanted)
        extra["predicted_special_root"] += int(predicted == 269)
    if name == "next_time":
        extra = extras["continuation"]
        probability = float(logits[allowed].softmax(-1)[-1])
        extra["tokens"] += 1
        extra["premature_eos_top1"] += int(predicted == 287)
        extra["eos_probability_sum"] += probability
        extra["continuation_mass_exceeds_eos"] += int(1 - probability > probability)
    return predicted


@torch.no_grad()
def teacher_forced(model, features, rows, saved):
    groups, extras = defaultdict(Counter), defaultdict(Counter)
    counts = Counter()
    for offset in range(0, len(rows), 4):
        selected = rows[offset : offset + 4]
        x, tokens = batch(features, selected, "cpu")
        memory = model._encoding(model.enc_embedding(spec_seq=x))
        _, logits = model._decoding(memory, model.dec_embedding(dec_seq=tokens[:, :-1]))
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite teacher-forced logits")
        for j, row in enumerate(selected):
            for position in range(len(row["tokens"]) - 1):
                predicted = add_token(
                    groups, extras, logits[j, position], row["tokens"], position, row["duration"]
                )
                if position == 1 and saved is not None:
                    original = saved[row["recording"], row["crop"]]["tokens"][2]
                    counts["first_root_replay_checked"] += 1
                    counts["first_root_replay_mismatches"] += int(predicted != original)
    for group in groups.values():
        group["ce"] = group["ce_sum"] / group["tokens"]
        group["grammar_accuracy"] = group["grammar_correct"] / group["tokens"]
    total_tokens = sum(g["tokens"] for g in groups.values())
    return dict(
        crops=len(rows),
        tokens=total_tokens,
        ce=sum(g["ce_sum"] for g in groups.values()) / total_tokens,
        groups=dict(groups),
        extras=dict(extras),
        replay=dict(counts),
    )


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(plan_path, output, details_path, probe):
    if output.exists() or details_path.exists():
        raise FileExistsError("Preserve prior evidence; use fresh output paths")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    archive = Path(plan["archive"])
    with archive.open("rb") as handle:
        archive_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    if archive_hash != plan["archive_sha256"]:
        raise ValueError("Archive differs from the frozen pair")
    result = dict(
        protocol="b3-ted-unknown-diagnosis-v1",
        frozen_plan=plan,
        runtime=dict(torch=torch.__version__, numpy=np.__version__),
        training=False,
        reselection=False,
        saved={},
        targets={},
        controls={},
        teacher_forced={},
    )
    details = {}
    with zipfile.ZipFile(archive) as z:
        root = plan["root"] + "/"

        def read(path):
            return json.loads(z.read(root + path))

        mixture = read("inputs/configs/baselines/mixture.json")
        model = None
        if probe:
            torch.set_num_threads(4)
            checkpoint = z.read(root + plan["models"]["E"]["run"] + "/best.pt")
            if hashlib.sha256(checkpoint).hexdigest() != plan["models"]["E"]["checkpoint_sha256"]:
                raise ValueError("Wrong E checkpoint")
            cfg = read("inputs/" + mixture["sources"]["guitarset"]["ted_config"])
            model = load_author(Path(cfg["upstream"]), vocabulary_size=289).ChordTransformer(
                **cfg["model"]
            )
            model.load_state_dict(
                torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)[
                    "state_dict"
                ],
                strict=True,
            )
            model.eval()
            before = state_hash(model)
            if before != plan["models"]["E"]["state_sha256"]:
                raise ValueError("Wrong E state")
        for corpus in plan["corpora"]:
            source = "inputs/sources/" + corpus + "/ted/"
            index, refs = read(source + "index.json"), read(source + "references.json")
            predictions = read(plan["models"]["E"]["run"] + "/selected/" + corpus + "/crops.json")
            result["saved"][corpus], details[corpus] = free_summary(predictions, refs, index)
            result["targets"][corpus] = {
                part: target_summary([r for r in index if r["partition"] == part])
                for part in ("train", "validation")
            }
            result["controls"][corpus] = {}
            for arm in mixture["arms"]:
                for ending in ("selected", "terminal"):
                    rows = read(f"full/ted/{arm}/train/{ending}/{corpus}/crops.json")
                    result["controls"][corpus][arm + "/" + ending] = dict(
                        all_X_crops=sum(all(c == -100 for _, _, c in events(r)) for r in rows),
                        X_seconds=sum(b - a for r in rows for a, b, c in events(r) if c == -100),
                        seconds=sum(r["duration"] for r in rows),
                    )
            if probe:
                cache = Path(mixture["sources"][corpus]["ted_cache"])
                for name, expected in (("index.json", index), ("references.json", refs)):
                    if json.loads((cache / name).read_text(encoding="utf-8")) != expected:
                        raise ValueError("Local cache labels differ from exported labels")
                features = np.load(cache / "features.npy", mmap_mode="r", allow_pickle=False)
                result.setdefault("local_feature_sha256", {})[corpus] = hashlib.sha256(
                    (cache / "features.npy").read_bytes()
                ).hexdigest()
                saved = {(r["recording"], r["crop"]): r for r in predictions}
                result["teacher_forced"][corpus] = {}
                for part in ("train", "validation"):
                    rows = [r for r in index if r["partition"] == part and r["tokens"] is not None]
                    measured = teacher_forced(
                        model, features, rows, saved if part == "validation" else None
                    )
                    result["teacher_forced"][corpus][part] = measured
                    print(corpus, part, "crops", len(rows), "CE", measured["ce"], flush=True)
        if probe:
            result["state_sha256_after"] = state_hash(model)
            if before != result["state_sha256_after"] or any(
                p.grad is not None for p in model.parameters()
            ):
                raise ValueError("Read-only probe changed state or produced gradients")
            result["state_unchanged"] = True
            result["no_optimizer_created"] = True
    write(output, result)
    write(details_path, details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, default=Path("configs/baselines/component-agreement.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument(
        "--probe", action="store_true", help="Read-only CPU teacher forcing, no optimizer"
    )
    args = parser.parse_args()
    run(args.plan, args.output, args.details, args.probe)
