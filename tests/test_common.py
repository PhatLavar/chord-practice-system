"""Known answers for the shared JSON, hashing and archive helpers in acr.common."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import torch

from acr.common import archives
from acr.common.hashing import lf_sha256, sha256_bytes, sha256_file, state_sha256
from acr.common.io import read_json, write_json, write_rows


def make_zip(path, members):
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


class JsonTests(unittest.TestCase):
    def test_write_json_bytes_match_the_historical_writer(self):
        value = {"b": [1, 2.5], "a": {"x": None, "y": "é"}}
        with tempfile.TemporaryDirectory() as folder:
            new, old = Path(folder) / "new.json", Path(folder) / "old.json"
            write_json(new, value)
            old.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            self.assertEqual(new.read_bytes(), old.read_bytes())
            self.assertEqual(read_json(new), value)
            self.assertEqual(
                sorted(p.name for p in Path(folder).iterdir()), ["new.json", "old.json"]
            )

    def test_write_json_rejects_nan_and_keeps_the_old_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.json"
            write_json(path, {"ok": 1})
            with self.assertRaises(ValueError):
                write_json(path, {"bad": float("nan")})
            self.assertEqual(read_json(path), {"ok": 1})
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["a.json"])

    def test_write_rows_header_and_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.csv"
            write_rows(path, [dict(b=1, a=2), dict(b=3, a=4)])
            self.assertEqual(path.read_bytes(), b"b,a\r\n1,2\r\n3,4\r\n")


class HashingTests(unittest.TestCase):
    def test_file_bytes_and_lf_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            crlf, lf = Path(folder) / "crlf.txt", Path(folder) / "lf.txt"
            crlf.write_bytes(b"a\r\nb\r\n")
            lf.write_bytes(b"a\nb\n")
            self.assertEqual(sha256_file(crlf), hashlib.sha256(b"a\r\nb\r\n").hexdigest())
            self.assertEqual(sha256_bytes(b"a\nb\n"), hashlib.sha256(b"a\nb\n").hexdigest())
            self.assertEqual(lf_sha256(crlf), lf_sha256(lf))
            self.assertNotEqual(sha256_file(crlf), sha256_file(lf))

    def test_state_hash_is_names_then_raw_bytes(self):
        state = {"w": torch.tensor([1.0, 2.0]), "b": torch.tensor([3], dtype=torch.int64)}
        expected = hashlib.sha256()
        for name, tensor in state.items():
            expected.update(name.encode())
            expected.update(tensor.numpy().tobytes())
        self.assertEqual(state_sha256(state), expected.hexdigest())


class ArchiveTests(unittest.TestCase):
    def test_check_names(self):
        archives.check_names(["r/a", "r/b/c"], "r/")
        for names in (["r/a", "r/a"], ["/r/a"], ["r/../a"], ["r\\a"]):
            with self.assertRaises(ValueError):
                archives.check_names(names)
        with self.assertRaises(ValueError):
            archives.check_names(["r/a", "s/b"], "r/")

    def test_safe_members_single_root_and_crc(self):
        with tempfile.TemporaryDirectory() as folder:
            good, two = Path(folder) / "good.zip", Path(folder) / "two.zip"
            make_zip(good, {"root/a.txt": b"x", "root/b/c.txt": b"y"})
            make_zip(two, {"root/a.txt": b"x", "other/b.txt": b"y"})
            with zipfile.ZipFile(good) as archive:
                self.assertEqual(archives.safe_members(archive), "root/")
            with zipfile.ZipFile(two) as archive, self.assertRaises(ValueError):
                archives.safe_members(archive)
            stored = Path(folder) / "stored.zip"
            with zipfile.ZipFile(stored, "w", zipfile.ZIP_STORED) as archive:
                archive.writestr("root/a.txt", b"hello world")
            raw = bytearray(stored.read_bytes())
            raw[raw.index(b"hello world")] = ord("j")
            with zipfile.ZipFile(io.BytesIO(bytes(raw))) as archive:
                with self.assertRaises(ValueError):
                    archives.safe_members(archive)

    def test_extract_strips_root_and_rejects_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            make_zip(folder / "a.zip", {"bank/full/x.bin": b"1", "bank/smoke/y.bin": b"2"})
            with zipfile.ZipFile(folder / "a.zip") as archive:
                archives.extract(archive, folder / "out", "bank")
            self.assertEqual((folder / "out/full/x.bin").read_bytes(), b"1")
            self.assertEqual((folder / "out/smoke/y.bin").read_bytes(), b"2")
            make_zip(folder / "b.zip", {"bank/x": b"1", "other/y": b"2"})
            with zipfile.ZipFile(folder / "b.zip") as archive, self.assertRaises(ValueError):
                archives.extract(archive, folder / "out2", "bank")

    def test_manifest_archive_checks_archive_and_member_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "export.zip"
            manifest = {"a.json": sha256_bytes(b'{"v": 1}'), "b.json": "0" * 64}
            make_zip(
                path,
                {
                    "root/export_manifest.json": json.dumps(manifest),
                    "root/a.json": b'{"v": 1}',
                    "root/b.json": b"{}",
                },
            )
            with self.assertRaises(ValueError):
                archives.ManifestArchive(path, "root/", "0" * 64)
            archive = archives.ManifestArchive(path, "root/", sha256_file(path))
            self.assertEqual(archive.json("a.json"), {"v": 1})
            self.assertEqual(archive.consumed, {"a.json": manifest["a.json"]})
            self.assertEqual(archive.names("", ".json"), {"a", "b"})
            with self.assertRaises(ValueError):
                archive.raw("b.json")
            archive.zip.close()

    def test_member_source_zip_and_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            make_zip(folder / "a.zip", {"root/x/y.txt": b"zip"})
            (folder / "expanded/root/x").mkdir(parents=True)
            (folder / "expanded/root/x/y.txt").write_bytes(b"dir")
            with archives.MemberSource(folder / "a.zip", "root") as source:
                self.assertEqual(source.read("x/y.txt"), b"zip")
                self.assertEqual(source.archive_sha256, sha256_file(folder / "a.zip"))
            with archives.MemberSource(folder / "expanded", "root") as source:
                self.assertEqual(source.read("x/y.txt"), b"dir")
            make_zip(folder / "bad.zip", {"root/x": b"1", "elsewhere/y": b"2"})
            with self.assertRaises(ValueError):
                archives.MemberSource(folder / "bad.zip", "root")
            with self.assertRaises(FileNotFoundError):
                archives.MemberSource(folder / "missing.zip", "root")


if __name__ == "__main__":
    unittest.main()
