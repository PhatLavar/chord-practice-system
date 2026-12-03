from pathlib import Path
import tempfile
import unittest

from acr.data.guitarset.labels import map_symbol
from acr.data.swd import ARCHIVE, inventory, normalize_symbol


class SWDInventory(unittest.TestCase):
    def test_absolute_bass_conversion_preserves_extended_degrees(self):
        self.assertEqual(normalize_symbol("B:dim7/C"), "B:dim7/b2")
        self.assertEqual(normalize_symbol("F:(b3,5,b7)/G#"), "F:(b3,5,b7)/b3")
        self.assertEqual(normalize_symbol("A#/D"), "A#/3")
        self.assertEqual(normalize_symbol("N"), "N")
        self.assertEqual(normalize_symbol("G"), "G")
        self.assertGreaterEqual(map_symbol(normalize_symbol("B:dim7/C"))["complete"], 1)
        self.assertEqual(map_symbol(normalize_symbol("A#:(3,b7)"))["quality"], "OOV")
        with self.assertRaises(ValueError):
            normalize_symbol("C:maj/3")

    def test_wrong_release_is_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            (raw / ARCHIVE).write_bytes(b"wrong release")
            output = raw / "out"
            with self.assertRaisesRegex(ValueError, "Unpinned SWD"):
                inventory(raw, output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
