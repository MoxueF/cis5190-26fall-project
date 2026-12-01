"""Regression checks for mixed-resolution projection and safe incremental runs."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from tools import panorama_split as split
from tools.extract_phone_gps import photo_labels


class PanoramaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sources = self.root / "input"
        self.sources.mkdir()

    def create_source(self, name, size):
        w, h = size
        x, y = np.meshgrid(np.linspace(0, 255, w), np.linspace(0, 255, h))
        pixels = np.stack([x, y, (x + y) / 2], axis=-1).astype(np.uint8)
        path = self.sources / name
        Image.fromarray(pixels).save(path)
        return path

    def args(self, source=None, output="views"):
        return split.parse_args([
            "--input", str(source or self.sources), "--output", str(self.root / output),
            "--yaws", "0", "180", "--pitches", "0", "--size", "32", "32",
        ])

    def run_batch(self, args):
        with patch.object(split, "SUPPORTED_INPUT_SIZES", {(64, 32), (128, 64)}):
            with contextlib.redirect_stdout(io.StringIO()):
                split.run_batch(args)

    def test_mixed_resolution_cache_matches_independent_projection(self):
        self.create_source("a.png", (64, 32))
        large = self.create_source("b.png", (128, 64))
        self.run_batch(self.args())
        self.run_batch(self.args(large, "independent"))
        for batch_file in (self.root / "views" / "b").glob("*.jpg"):
            self.assertEqual(batch_file.read_bytes(),
                             (self.root / "independent" / "b" / batch_file.name).read_bytes())

    def test_resume_checks_hash_parameters_and_missing_views(self):
        source = self.create_source("a.png", (64, 32))
        args = self.args()
        self.run_batch(args)
        view = next((self.root / "views" / "a").glob("*.jpg"))
        before = view.stat().st_mtime_ns
        self.run_batch(args)
        self.assertEqual(before, view.stat().st_mtime_ns)
        args.supersample = 1
        with self.assertRaisesRegex(ValueError, "new --output"):
            self.run_batch(args)
        args.supersample = 2
        original = source.read_bytes()
        Image.new("RGB", (64, 32), "red").save(source)
        with self.assertRaisesRegex(ValueError, "new --output"):
            self.run_batch(args)
        source.write_bytes(original)
        view.unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.run_batch(args)

    def test_seam_wrap_and_pole_clamp(self):
        image = np.array([[[0, 0, 0], [100, 100, 100]],
                          [[200, 200, 200], [240, 240, 240]]], dtype=np.uint8)
        u = np.array([[-0.5, 1.5, 2.0]], dtype=np.float32)
        v = np.array([[0, 0, 99]], dtype=np.float32)
        result = split.sample_bilinear(image, u, v)
        np.testing.assert_array_equal(result[0, :, 0], [50, 50, 200])

    def test_phone_and_rotated_panorama_rejected(self):
        phone = self.create_source("phone.png", (64, 48))
        with self.assertRaisesRegex(ValueError, "phone photos"):
            split.validate_images([phone])
        exif = Image.Exif()
        exif[274] = 6
        source = self.sources / "rotated.jpg"
        Image.new("RGB", (64, 32)).save(source, exif=exif)
        with patch.object(split, "SUPPORTED_INPUT_SIZES", {(64, 32)}):
            with self.assertRaisesRegex(ValueError, "upright"):
                split.validate_images([source])

    def test_old_and_date_qualified_phone_labels(self):
        self.assertEqual(photo_labels(Path("A06-E-A.HEIC")),
                         ("A06", "A06-E", "evening", "A"))
        self.assertEqual(photo_labels(Path("B01-20261115-M-A.JPG")),
                         ("B01", "B01-20261115-M", "morning", "A"))

    def test_publish_retries_transient_lock_without_overwrite(self):
        partial = self.root / ".partial-test"
        final = self.root / "finished"
        partial.mkdir()
        (partial / "complete.txt").write_text("complete")
        rename = Path.rename
        attempts = []

        def locked_once(path, target):
            attempts.append(path)
            if len(attempts) == 1:
                raise PermissionError("Simulated Windows sharing lock")
            return rename(path, target)

        with patch.object(Path, "rename", locked_once), patch.object(split, "sleep"):
            split.publish_output(partial, final)
        self.assertEqual(len(attempts), 2)
        self.assertTrue((final / "complete.txt").is_file())
        partial.mkdir()
        with self.assertRaises(FileExistsError):
            split.publish_output(partial, final)


if __name__ == "__main__":
    unittest.main()
