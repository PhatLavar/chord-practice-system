import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from acr.data.guitarset.ted_cache import load_cache
from acr.data.guitarset.cqt import digest


class TEDTraining(unittest.TestCase):
    def test_cache_rejects_changed_mode_missing_or_extra_and_modified_files(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            np.save(cache / "features.npy", np.zeros((1, 257, 144), dtype=np.float32))
            original = json.dumps([dict(feature=0)])
            (cache / "index.json").write_text(original)
            (cache / "references.json").write_text("{}")
            meta = dict(
                status="complete",
                identity=dict(smoke=False),
                artifact_sha256={p.name: digest(p) for p in cache.iterdir()},
            )
            (cache / "metadata.json").write_text(json.dumps(meta))
            with patch(
                "acr.data.guitarset.ted_cache.cache_identity",
                side_effect=lambda cfg, smoke: dict(smoke=smoke),
            ):
                x, _, _, _ = load_cache(cache, {}, False)
                x._mmap.close()
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    load_cache(cache, {}, True)
                (cache / "index.json").write_text(original + " ")
                with self.assertRaisesRegex(ValueError, "artifact changed"):
                    load_cache(cache, {}, False)
                (cache / "index.json").write_text(original)
                (cache / "extra").write_text("unexpected")
                with self.assertRaisesRegex(ValueError, "inventory"):
                    load_cache(cache, {}, False)
                (cache / "extra").unlink()
                (cache / "index.json").unlink()
                with self.assertRaisesRegex(ValueError, "inventory"):
                    load_cache(cache, {}, False)


if __name__ == "__main__":
    unittest.main()
