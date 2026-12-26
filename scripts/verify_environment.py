"""Check the active interpreter against one captured Mac profile."""
import argparse
import importlib
import importlib.metadata
from pathlib import Path
import platform
import shutil
import sys

PROFILES = Path(__file__).resolve().parents[1] / "environments"
MODULES = {"pillow": "PIL", "opencv-python": "cv2", "tensorboardx": "tensorboardX",
           "python-speech-features": "python_speech_features"}


def pins(profile):
    # Read the restricted pin format in our five recipes without needing PyYAML.
    for line in (PROFILES / f"{profile}.yml").read_text().splitlines():
        item = line.strip()
        if item.startswith("- ") and "=" in item:
            name, version = item[2:].replace("==", "=").split("=")
            yield name, version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=sorted(p.stem for p in PROFILES.glob("*.yml")))
    args = parser.parse_args()
    failed = False
    for name, expected in pins(args.profile):
        try:
            if name == "python":
                actual = platform.python_version()
            elif name in ("ffmpeg", "montreal-forced-aligner"):
                cmd = "mfa" if name != "ffmpeg" else name
                executable = shutil.which(cmd)
                if not executable or Path(executable).parent != Path(sys.prefix) / "bin":
                    raise RuntimeError(f"{cmd} missing from active environment bin")
                if cmd == "ffmpeg":
                    print("FOUND ffmpeg (version unchecked)")
                    continue
                actual = importlib.metadata.version(name)
            else:
                actual = importlib.metadata.version(name)
                module = importlib.import_module(MODULES.get(name, name))
                if name == "diffusers":
                    getattr(module, "AutoencoderKLLTX2Video")
            ok = actual == expected
            print("OK" if ok else "DIFF", name, actual, "" if ok else f"expected {expected}")
            failed |= not ok
        except Exception as exc:
            print("FAIL", name, type(exc).__name__, str(exc).replace(str(Path.home()), "~"))
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
