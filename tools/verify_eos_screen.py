"""Audit/rescore B17 and verify exact B16 zero-control replay; no inference/training."""

import hashlib
import json
from pathlib import Path
import zipfile

from acr.data.event_target_policy import paired_rows
from acr.data.event_tokens import decode_events
from acr.data.multicorpus import read
from verify_frontends import checksum, safe_members
from verify_billboard_mixture import rescore
from verify_mixture import close


def verify():
    destination = Path("reports/baselines/e-augmentation/b17-result.json")
    if destination.exists():
        raise FileExistsError("Preserve completed audit")
    archive = Path("runs/imports/b17-frozen-eos-screen.zip")
    original = Path("runs/imports/b16-e-target-policy-full-prefix-seed20261119-results.zip")
    audit = read("reports/baselines/e-augmentation/b16-result.json")
    assert audit["status"] == "passed" and checksum(original) == audit["results_sha256"]
    report = dict(
        archive_sha256=checksum(archive),
        endpoints={},
        control_sequences=0,
        verifier_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
    )
    with zipfile.ZipFile(archive) as z, zipfile.ZipFile(original) as prior:
        root, old = safe_members(z), safe_members(prior)
        get = lambda p: json.loads(z.read(root + p))
        previous = lambda p: json.loads(prior.read(old + p))
        manifest = get("manifest.json")
        assert set(z.namelist()) == {root + p for p in manifest} | {root + "manifest.json"}
        for path, sha in manifest.items():
            assert hashlib.sha256(z.read(root + path)).hexdigest() == sha
        s = get("summary.json")
        assert s["protocol"] == "b17-frozen-eos-logit-v1" and s["training"] is False
        assert s["alphas"] == [0, 0.5, 1]
        assert s["input_results_sha256"] == audit["results_sha256"]
        assert s["input_checkpoints_sha256"] == audit["checkpoints_sha256"]
        for name, sha in s["source_sha256_lf"].items():
            local = (
                Path("tools/screen_eos.py") if name.endswith("/tools/screen_eos.py") else Path(name)
            )
            assert hashlib.sha256(local.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == sha
        banks = {}
        for c in ("guitarset", "swd"):
            prefix = f"inputs/data/processed/e-augmentation/full/{c}/"
            refs = previous(prefix + "references.json")
            index = previous(prefix + "index.json")
            rows = paired_rows(index, refs)["strict"]["validation"]
            roster = {r["recording"] for r in rows}
            banks[c] = dict(rows=rows, refs={rid: refs[rid] for rid in roster})
        keys = {str((c, r["recording"], r["crop"])) for c, b in banks.items() for r in b["rows"]}
        assert set(s["features"]) == keys and all(
            len(v["sha256"]) == 64 for v in s["features"].values()
        )
        assert set(s["models"]) == {"strict", "backoff"}
        for policy, model in s["models"].items():
            assert model["state_unchanged"]
            assert (
                model["checkpoint_sha256"]
                == audit["summaries"]["full"]["diagnostics"][policy]["checkpoint_sha256"]
            )
            assert set(model["recognition"]) == {"0.0", "0.5", "1.0"}
            for alpha, corpora in model["recognition"].items():
                for c, metrics in corpora.items():
                    prefix = f"{policy}/{alpha}/{c}/"
                    assert get(prefix + "metrics.json") == metrics
                    rows = get(prefix + "crops.json")
                    report["endpoints"][prefix] = rescore(
                        z, root + prefix, "ted", banks[c]["refs"], metrics, banks[c]["rows"]
                    )
                    assert metrics["forced_stop_crops"] == sum(r["forced_stop"] for r in rows)
                    assert metrics["generated_events"] == sum(
                        (len(r["tokens"]) - 2) // 3 for r in rows
                    )
                    x_seconds = sum(
                        b - a
                        for r in rows
                        for a, b, label in decode_events(
                            r["tokens"], r["duration"], vocabulary_size=289
                        )
                        if label < 0
                    )
                    close(x_seconds, metrics["predicted_X_seconds"])
                    if alpha == "0.0":
                        saved = {
                            (r["recording"], r["crop"]): r
                            for r in previous(f"full/{policy}/train/selected/{c}/crops.json")
                        }
                        assert len(saved) == len(rows)
                        for r in rows:
                            other = saved[r["recording"], r["crop"]]
                            assert all(
                                r[k] == other[k]
                                for k in ("tokens", "forced_stop", "start", "duration")
                            )
                        report["control_sequences"] += len(rows)
            for c, probes in model["common_strict_stop_probe"].items():
                eligible = [r for r in banks[c]["rows"] if r["tokens"] is not None]
                continuations = sum((len(r["tokens"]) - 2) // 3 - 1 for r in eligible)
                for alpha, value in probes.items():
                    assert value["terminals"] == len(eligible)
                    assert value["continuations"] == continuations
                    assert 0 <= value["premature_eos"] <= continuations
                    assert 0 <= value["correct_eos"] <= len(eligible)
                assert (
                    probes["0.0"]["premature_eos"]
                    == audit["common_prefix"]["models"][policy]["measured"][c]["extras"][
                        "continuation"
                    ]["premature_eos_top1"]
                )
                assert (
                    probes["0.0"]["premature_eos"]
                    >= probes["0.5"]["premature_eos"]
                    >= probes["1.0"]["premature_eos"]
                )
                assert (
                    probes["0.0"]["correct_eos"]
                    >= probes["0.5"]["correct_eos"]
                    >= probes["1.0"]["correct_eos"]
                )
        report.update(
            status="passed",
            independently_rescored_endpoints=len(report["endpoints"]),
            summary=s,
            limitations=[
                "No local checkpoint forward or all-prefix logit replay; probability/conditional counts checked for binding and consistency.",
                "Development sweep with fixed checkpoints and one seed; alpha selection is not independent benchmark evidence.",
            ],
        )
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        "Passed",
        report["control_sequences"],
        "control sequences and",
        report["independently_rescored_endpoints"],
        "rescored endpoints",
    )


if __name__ == "__main__":
    verify()
