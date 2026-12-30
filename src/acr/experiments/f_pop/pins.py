"""F-POP-v1: fill the config's input pins from the finished data stage.

    python -m acr.experiments.f_pop.pins

Pins come only from a complete data stage with 13 passed checks, never from the trial. Training
refuses to start while one of them is empty.
"""

import argparse
import json
from pathlib import Path

from acr.data.clip_cache import section_sha256
from acr.experiments.f_aam import inputs
from acr.experiments.f_aux.protocol import PLAN_POP, load_plan
from acr.experiments.f_pop.run import CHECKS
from acr.experiments.f_pop.sealing import SOURCE


def pins_from(receipt, archive, plan):
    if receipt.get("rehearsal") is not False or receipt.get("status") != "complete":
        raise ValueError("Pins come only from a complete data stage, never from the trial")
    if (receipt["protocol"], receipt[SOURCE + "_sha256"]) != (
        plan["protocol"],
        section_sha256(plan[SOURCE]),
    ):
        raise ValueError("The receipt belongs to another protocol or recipe")
    if [(row["check"], row["status"]) for row in receipt["checks"]] != [
        (n, "pass") for n in CHECKS
    ]:
        raise ValueError("Not every check of the data stage passed")
    return inputs.archive_pins(receipt, archive, plan, "cache/" + SOURCE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN_POP)
    args = parser.parse_args()
    paths = load_plan(args.plan)["data_stage"]
    receipt = Path(paths["reports"]) / "data-stage.json"
    print(json.dumps(inputs.pin(args.plan, receipt, Path(paths["input"]), pins_from), indent=2))


if __name__ == "__main__":
    main()
