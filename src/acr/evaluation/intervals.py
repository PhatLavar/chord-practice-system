"""Command-line scorer for two LAB files; the scoring itself lives in `acr.evaluation.metrics`."""

import argparse
import json
from pathlib import Path

from acr.evaluation.metrics import METRICS, score, validate  # noqa: F401  (legacy importers)


def read_lab(path):
    rows = [line.split(maxsplit=2) for line in path.read_text().splitlines() if line.strip()]
    return [[float(a), float(b)] for a, b, _ in rows], [label for _, _, label in rows]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--estimate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Use a fresh report path")
    result = score(*read_lab(a.reference), *read_lab(a.estimate))
    result["protocol"] = (
        "Full explicit timelines; mir_eval metric-specific exclusions. Corpus scores sum correct/eligible seconds per metric, not unweighted song scores."
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
