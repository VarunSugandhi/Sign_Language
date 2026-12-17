"""Check the portable file list without building another Python runtime."""
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import build_portable


class PortableTests(unittest.TestCase):
    def test_package_uses_fresh_folder_and_preserves_existing_archive(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "Windows.zip"
            (output.parent / "history.md").write_text("private")

            def build(folder):
                folder.mkdir()
                (folder / "app.py").write_text("demo")

            with patch.object(build_portable, "build", side_effect=build):
                build_portable.package(output)
                with self.assertRaises(FileExistsError):
                    build_portable.package(output)
            with ZipFile(output) as archive:
                self.assertEqual(archive.namelist(), ["Sign Language/app.py"])
                self.assertEqual(archive.read("Sign Language/app.py"), b"demo")

    def test_distribution_uses_only_required_files(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            copied = []
            with patch.object(shutil, "copy2", side_effect=lambda src, dst: copied.append(dst.relative_to(folder))):
                build_portable.copy_app(folder)
            self.assertTrue((folder / "START HERE.txt").is_file())
            self.assertEqual([p.name for p in copied if p.suffix == ".keras"], ["public_signs.keras"])
            self.assertIn(Path("Sign Language.exe"), copied)
            self.assertFalse(any(p.parts[0] in {"data", "results", "AGENTS.md", "history.md"} for p in copied))
            self.assertEqual(sum(p.suffix == ".gif" for p in copied), 5)
            for path in copied:
                if path.name != "Sign Language.exe":
                    self.assertTrue((build_portable.ROOT / path).is_file(), path)
