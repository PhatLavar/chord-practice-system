"""T, the candidate and the exposed songs, from the pinned local files. Never the sealed songs."""

from pathlib import Path

import numpy as np

from acr.common.hashing import sha256_file
from acr.common.io import read_json
from acr.experiments.f_aux.protocol import refuse_protected
from acr.experiments.step0 import run as step0
from acr.experiments.t01 import run as t01
from acr.experiments.t10 import candidate
from acr.experiments.t10.candidate import System
from acr.experiments.t10.protocol import CORPORA, Invalid


class LocalSources:
    def __init__(self, plan, chosen):
        self.plan, self.chosen = plan, chosen
        self.t1 = read_json(plan["teacher"]["t1_plan"])
        self.found = None

    def systems(self, checks):
        """{"T": System, "candidate": System} after every pin of the exposed files."""
        self.found = t01.load_sources(self.t1)
        teacher = self.teacher()
        self.check_caches(checks)
        new = candidate.load(self.chosen)
        checks.record("candidate", True, arm=new.name, state_sha256=new.state_sha256)
        return dict(T=teacher, candidate=new)

    def teacher(self):
        spec = self.plan["teacher"]
        normalization = self.found["normalization"]
        model, identity = step0.load_f(self.t1, normalization)
        for key in ("bundle_sha256", "checkpoint_sha256", "state_sha256", "update"):
            if identity[key] != spec[key]:
                raise Invalid("T differs from its pin: " + key)
        if any(normalization[k] != v for k, v in spec["normalization"].items()):
            raise Invalid("T's input scaling differs from its pin")
        return System("T", model, spec["normalization"], spec["state_sha256"], spec["penalty"])

    def check_caches(self, checks):
        """T1's own content check, and this PC's metadata pins, which seal every cached file."""
        roles = {c: self.found["corpora"][c]["metadata"]["identity"]["roles"] for c in CORPORA}
        refuse_protected(self.plan, roles)
        reports = t01.check_caches(self.t1, self.found, True)
        for corpus in CORPORA:
            metadata = Path(self.t1["sources"]["caches"][corpus]) / "metadata.json"
            if sha256_file(metadata) != self.plan["sources"]["cache_metadata_sha256"][corpus]:
                raise Invalid("Song cache differs from its pin: " + corpus)
        checks.record(
            "song_caches", True, accepted={c: r["accepted_by"] for c, r in reports.items()}
        )

    def ids(self, split):
        corpus, part = split.rsplit("_", 1)
        return self.found["corpora"][corpus][part]

    def folder(self, split):
        return Path(self.t1["sources"]["caches"][split.rsplit("_", 1)[0]])

    def references(self, split):
        references = self.found["corpora"][split.rsplit("_", 1)[0]]["references"]
        return {rid: references[rid] for rid in self.ids(split)}

    def frame_labels(self, split):
        """Label numbers per frame, for the counts that are only reported."""
        labels = {}
        for rid in self.ids(split):
            with np.load(self.folder(split) / (rid + ".npz"), allow_pickle=False) as data:
                labels[rid] = data["y"][:: self.t1["data"]["frame_stride"]]
        return labels
