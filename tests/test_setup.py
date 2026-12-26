from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from scripts.verify_assets import FILES, problems
from scripts.verify_environment import pins


class SetupTests(unittest.TestCase):
    def test_separate_stacks(self):
        self.assertEqual(dict(pins("reward"))["torch"], "2.5.1")
        self.assertEqual(dict(pins("rgb"))["torch"], "2.16.0")

    def test_empty_directory(self):
        with TemporaryDirectory() as folder:
            for key in FILES:
                self.assertTrue(list(problems(Path(folder), key)))
            self.assertFalse(list(Path(folder).iterdir()))

    def test_rgb_headers_and_names(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for key in FILES["rgb"]:
                path = root / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            with wave.open(str(root / "audios/test_audio.wav"), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(64000))
            for name in ("gt", "cf", "sham_blur", "nonbilabial"):
                track = root / "rgb_sync_inputs" / name
                track.mkdir(parents=True)
                for i in range(40):
                    (track / f"{i:04}.png").write_bytes(
                        b"\x89PNG\r\n\x1a\n" + bytes(8) + (224).to_bytes(4, "big") * 2)
            self.assertEqual(list(problems(root, "rgb")), [])
            (track / "0000.png").rename(track / "extra.png")
            self.assertIn("nonbilabial filenames differ from gt", list(problems(root, "rgb")))
            (track / "extra.png").write_bytes(b"bad")
            self.assertTrue(any("dimensions" in e for e in problems(root, "rgb")))
