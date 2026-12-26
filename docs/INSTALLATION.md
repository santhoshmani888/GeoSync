# Setup and environment checks

For the saved-score analysis, Python 3.12 alone supports `make reproduce`. The root environment.yml is deliberately minimal. The replay profile adds NumPy for the scoring tests and Matplotlib for plots. Run commands from the release root.

## Existing installations

```sh
conda activate geosync-replay
make test
make reproduce
make verify-environment
for profile in replay align reward rgb latent; do
  conda run -n "geosync-$profile" python scripts/verify_environment.py "$profile"
done
```

Each check compares direct package versions and imports against a Mac snapshot. The align profile checks for MFA and FFmpeg executables under the active prefix and compares MFA package metadata. Verify the FFmpeg version separately with `ffmpeg -version`. The latent profile also checks the decoder class. A mismatch signals a difference from the snapshot. It does not establish incompatibility.

## New installations

Choose one recipe. For example, to regenerate figures in isolation run

```sh
conda env create -f environments/replay.yml
conda activate geosync-replay-check
make verify-environment
make test
make figures
```

| Recipe in environments/ | Purpose |
|---|---|
| replay.yml | CPU tests, figures and analysis |
| align.yml | Montreal Forced Aligner and FFmpeg |
| reward.yml | Mesh preprocessing and PLRS model dependencies |
| rgb.yml | SyncNet inference on prepared crops |
| latent.yml | OpenCV rendering and frozen LTX-2 decoder |

The five recipes use separate names ending in -check. They reconstruct selected direct dependencies from an installed package inventory. It contained no channel provenance, platform builds, hashes or install history. Conda-forge and pip are proposed sources. Exact packages may be unavailable for a given platform. These are candidate recipes, not validated locks. The replay environment was successfully installed and tested from a fresh clone on macOS. Fresh model environment installations and GPU builds remain pending. The original Python 3.14 exploratory venv is outside the supported workflow.

If a solve fails, preserve the working installation. Record the failed package, platform and solver output privately, then test changes in a copy of the recipe. Do not upgrade the PLRS stack to match RGB. Use [dataset instructions](DATASETS.md) before model runs.
