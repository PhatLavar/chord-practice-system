"""Train-only long-sequence fitting gate for the admitted native SWD event model."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from acr.data.event_tokens import decode_events
from acr.data.guitarset.cqt import digest
from acr.data.swd_cache import load_cache
from acr.models.ted import greedy_tokens
from acr.training.ted import initialize, state_hash, token_loss
from acr.training.btc import write_json


def select_rows(index, seed):
    """Four distinct train compositions; no model outputs or validation data select clips."""
    eligible = []
    for row in index:
        if row["partition"] != "train" or row["tokens"] is None or row["duration"] != 25.6:
            continue
        events = decode_events(row["tokens"], row["duration"], vocabulary_size=289)
        supported = [label for _, _, label in events if label > 0]
        if (
            8 <= len(events) <= 20
            and len({(label - 1) // 14 for label in supported}) >= 3
            and len({(label - 1) % 14 for label in supported}) >= 2
        ):
            eligible.append(row)
    eligible.sort(
        key=lambda r: hashlib.sha256(
            f"swd-long-fit-v1|{seed}|{r['recording']}|{r['crop']}".encode()
        ).hexdigest()
    )
    selected, works = [], set()
    for row in eligible:
        work = row["recording"].split("_")[1]
        if work not in works:
            selected.append(row)
            works.add(work)
        if len(selected) == 4:
            return selected
    raise ValueError("Need four distinct eligible train compositions")


@torch.no_grad()
def generated_sequences(model, features, rows, device):
    generated = []
    for row in rows:
        x = torch.tensor(features[row["feature"]]).unsqueeze(0).to(device)
        value = greedy_tokens(model, x, row["duration"], max_tokens=512, vocabulary_size=289)
        generated.append(
            dict(
                recording=row["recording"],
                crop=row["crop"],
                **value,
                exact_match=value["tokens"] == row["tokens"],
            )
        )
    return generated


def run(cache, config, output, device):
    if output.exists():
        raise FileExistsError("Use a fresh long-fit output")
    cfg = json.loads(config.read_text())
    if cfg["protocol"] != "ted-swd-long-fit-v1" or cfg["diagnostic"] != dict(
        max_updates=300,
        check_every=25,
        microbatch=2,
        selection="first 4/4 exact free-running sequences without forced stops",
    ):
        raise ValueError("Unsupported long-fit gate")
    features, index, _, meta = load_cache(cache, cfg)
    rows = select_rows(index, cfg["seed"])
    model, optimizer = initialize(cfg, device)
    initial = state_hash(model)
    output.mkdir(parents=True)
    write_json(output / "selection.json", rows)
    start = time.perf_counter()
    history, passed = [], False
    for update in range(1, 301):
        loss = token_loss(model, features, rows, device, 2, optimizer, 4)
        if update == 1 or update % 25 == 0:
            generated = generated_sequences(model, features, rows, device)
            matched = sum(row["exact_match"] and not row["forced_stop"] for row in generated)
            passed = matched == 4
            item = dict(
                update=update, training=loss, free_running_exact_matches=matched, passed=passed
            )
            history.append(item)
            write_json(output / "history.json", history)
            print(json.dumps(item), flush=True)
            if passed:
                break
    torch.save(
        dict(state_dict=model.state_dict(), update=update, config=cfg), output / "diagnostic.pt"
    )
    checkpoint = torch.load(output / "diagnostic.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    replay = generated_sequences(model, features, rows, device)
    assert replay == generated
    result = dict(
        protocol=cfg["protocol"],
        config=cfg,
        rows=rows,
        history=history,
        generated=replay,
        fit_passed=passed,
        updates=update,
        initial_state_sha256=initial,
        final_state_sha256=state_hash(model),
        checkpoint_sha256=digest(output / "diagnostic.pt"),
        cache_metadata_sha256=digest(cache / "metadata.json"),
        elapsed_seconds=time.perf_counter() - start,
        device=device,
        torch=torch.__version__,
        scope="Fresh native full-size model; four full 25.6-s train crops from distinct works. Same Adam recipe; global batch 4/microbatch 2; no validation selection/scheduler or pretrained checkpoint. Fit gate, not recognition/generalization.",
    )
    write_json(output / "verification.json", result)
    if not passed:
        raise RuntimeError("Long-fit cap reached without 4/4 exact sequences; preserve this result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/processed/swd-ted"))
    parser.add_argument(
        "--config", type=Path, default=Path("configs/baselines/ted-swd-long-fit.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run(args.cache, args.config, args.output, args.device)
