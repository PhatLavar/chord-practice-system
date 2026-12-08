"""Audit B18 event identities and independently recount conditional metrics."""

from collections import Counter
import hashlib
import json
import math
import subprocess
from pathlib import Path
import zipfile

from acr.data.event_target_policy import paired_rows
from acr.data.event_tokens import allowed_next, TOKEN_QUALITIES
from acr.data.multicorpus import read
from acr.vocabulary import COMPONENTS
from verify_frontends import checksum, safe_members
from verify_mixture import close


def check_aggregate(rows, result):
    n = len(rows)
    assert result["events"] == n
    if not n:
        assert result == {"events": 0}
        return
    assert result["recordings"] == len({r["recording"] for r in rows})
    assert result["crops"] == len({(r["recording"], r["crop"]) for r in rows})
    for name in ("root", "quality"):
        values = [r["measured"][name] for r in rows]
        close(result[name + "_accuracy"], sum(v["prediction"] == v["target"] for v in values) / n)
        close(result[name + "_ce"], sum(v["target_ce"] for v in values) / n)
        assert result[name + "_confusion"] == dict(
            Counter(f"{v['target']}->{v['prediction']}" for v in values)
        )
    for name in ("triad_correct", "extension_correct", "joint_conditional_correct"):
        close(result[name], sum(r["measured"][name] for r in rows) / n)
    assert result["special_root_errors"] == sum(
        r["measured"]["root"]["prediction"] == 269 for r in rows
    )
    assert result["with_previous_X"] == sum(r["measured"]["previous_X"] for r in rows)
    assert result["with_any_X_history"] == sum(r["measured"]["any_X_history"] for r in rows)
    close(
        result["mean_root_prefix_length"],
        sum(r["measured"]["root"]["prefix_length"] for r in rows) / n,
    )
    assert result["first_root_replay_checked"] == sum(
        "first_root_replay_matches" in r["measured"] for r in rows
    )
    assert result["first_root_replay_mismatches"] == sum(
        r["measured"].get("first_root_replay_matches") is False for r in rows
    )


def run():
    output = Path("reports/baselines/e-augmentation/b18-result.json")
    if output.exists():
        raise FileExistsError("Preserve completed audit")
    archive = Path("runs/imports/b18-matched-component-probe.zip")
    source = Path("runs/imports/b16-e-target-policy-full-prefix-seed20261119-results.zip")
    audit = read("reports/baselines/e-augmentation/b16-result.json")
    selection_path = Path("reports/baselines/e-augmentation/component-probe-plan.json")
    plan = read(selection_path)
    checked = 0
    with zipfile.ZipFile(archive) as z, zipfile.ZipFile(source) as raw:
        root, prior = safe_members(z), safe_members(raw)
        get = lambda p: json.loads(z.read(root + p))
        manifest = get("manifest.json")
        assert set(z.namelist()) == {root + p for p in manifest} | {root + "manifest.json"}
        for name, sha in manifest.items():
            assert hashlib.sha256(z.read(root + name)).hexdigest() == sha
        s = get("summary.json")
        assert get("selection.json") == plan
        assert (
            s["protocol"] == "b18-frozen-matched-component-v1"
            and not s["training"]
            and not s["reselection"]
        )
        assert checksum(source) == s["input_results_sha256"] == audit["results_sha256"]
        assert s["input_checkpoints_sha256"] == audit["checkpoints_sha256"]
        exported_selection = z.read(root + "selection.json")
        assert s["selection_sha256"] == hashlib.sha256(exported_selection).hexdigest()
        local_selection = selection_path.read_bytes()
        committed_selection = subprocess.check_output(
            ["git", "show", "HEAD:" + selection_path.as_posix()]
        )
        assert exported_selection == committed_selection == local_selection.replace(b"\r\n", b"\n")
        assert (
            s["source_sha256_lf"]
            == hashlib.sha256(
                Path("tools/probe_components.py").read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
        )
        expected_features = {}
        for c, spec in plan["corpora"].items():
            prefix = prior + f"inputs/data/processed/e-augmentation/full/{c}/"
            refs = json.loads(raw.read(prefix + "references.json"))
            target_rows = paired_rows(json.loads(raw.read(prefix + "index.json")), refs)["strict"]
            for part in ("train", "validation"):
                indexed = {(r["recording"], r["crop"]): r for r in target_rows[part]}
                expected = [
                    dict(r, cell=key) for key, v in spec["matched_cells"].items() for r in v[part]
                ]
                for e in expected:
                    expected_features[str((c, e["recording"], e["crop"]))] = part
                for policy in ("strict", "backoff"):
                    model = s["models"][policy]
                    assert (
                        model["state_unchanged"]
                        and model["checkpoint_sha256"]
                        == audit["summaries"]["full"]["diagnostics"][policy]["checkpoint_sha256"]
                    )
                    measured = model["measured"][c][part]
                    rows = measured["events"]
                    assert [
                        {k: v for k, v in r.items() if k != "measured"} for r in rows
                    ] == expected
                    for e in rows:
                        row = indexed[e["recording"], e["crop"]]
                        tokens, value = row["tokens"], e["measured"]
                        assert (
                            hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
                            == e["strict_tokens_sha256"]
                        )
                        for name in ("root", "quality"):
                            p = e[name + "_logit_position"]
                            v = value[name]
                            assert p == (1 if name == "root" else 2) + 3 * e["event"]
                            assert v["target"] == tokens[p + 1] and v["prefix_length"] == p + 1
                            assert v["prediction"] in allowed_next(
                                tokens[: p + 1], row["duration"], vocabulary_size=289
                            )
                            assert v["correct"] == (v["prediction"] == v["target"])
                            assert math.isfinite(v["target_ce"]) and v["target_ce"] >= 0
                        rt, re = COMPONENTS[e["quality"]]
                        pt, pe = COMPONENTS[TOKEN_QUALITIES[value["quality"]["prediction"] - 270]]
                        assert value["triad_correct"] == (rt == pt) and value[
                            "extension_correct"
                        ] == (re == pe)
                        assert value["joint_conditional_correct"] == (
                            value["root"]["correct"] and value["quality"]["correct"]
                        )
                        assert value["previous_X"] == (
                            e["event"] > 0 and tokens[3 * e["event"]] == 285
                        )
                        assert value["any_X_history"] == (285 in tokens[1 : 2 + 3 * e["event"]])
                        if part == "validation" and e["event"] == 0:
                            saved = json.loads(
                                raw.read(prior + f"full/{policy}/train/selected/{c}/crops.json")
                            )
                            original = next(
                                r
                                for r in saved
                                if r["recording"] == e["recording"] and r["crop"] == e["crop"]
                            )
                            assert value["first_root_replay_matches"] == (
                                value["root"]["prediction"] == original["tokens"][2]
                            )
                        checked += 1
                    check_aggregate(rows, measured["overall"])
                    for key in ("root", "quality", "phase", "cell"):
                        assert set(measured["strata"][key]) == {str(r[key]) for r in rows}
                        for v, summary in measured["strata"][key].items():
                            check_aggregate([r for r in rows if str(r[key]) == v], summary)
                    for v in (False, True):
                        check_aggregate(
                            [r for r in rows if r["measured"]["previous_X"] == v],
                            measured["strata"]["previous_X"][str(v)],
                        )
                    for key, group in (("macro_quality", "quality"), ("matched_cell_mean", "cell")):
                        for metric, score in measured[key].items():
                            close(
                                score,
                                sum(v[metric] for v in measured["strata"][group].values())
                                / len(measured["strata"][group]),
                            )
        assert set(s["features"]) == set(expected_features) and len(expected_features) == 316
        for key, part in expected_features.items():
            assert (
                s["features"][key]["partition"] == part and len(s["features"][key]["sha256"]) == 64
            )
        result = dict(
            status="passed",
            archive_sha256=checksum(archive),
            selected_model_event_probes=checked,
            selection_serialization=dict(
                committed_bytes_match=True,
                local_CRLF_differs=local_selection != exported_selection,
                JSON_content_equal=True,
            ),
            verifier_sha256_lf=hashlib.sha256(
                Path(__file__).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest(),
            summary=s,
            limitations=[
                "No local model/logit or feature-array replay; identities, grammar, labels, aggregates and source binding checked.",
                "Conditional quality sees the gold root; correlated matched events on reused development data are not an independent benchmark.",
            ],
        )
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Verified", checked, "model-event probes and 316 crop feature identities")


if __name__ == "__main__":
    run()
