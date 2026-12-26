# Validation order

1. Check archived evidence using `shasum -a 256 -c SHA256SUMS`. Run `make test` and `make reproduce`. Expect 5/20 strict reversals, 6/117 affected RGB windows and +2.896 percentage points for the donor comparison.
2. Run the [environment checks](INSTALLATION.md) and [asset inventory](DATASETS.md). Preserve working environments.
3. For a new RGB run use the commands below from the release root. The output directory must be new. Keep the existing pilot baseline unchanged.

```sh
export PRIVATE_ROOT="$HOME/research/geosync/Perceptual-3D-Talking-Head"
conda activate geosync-rgb
make verify-environment PROFILE=rgb &&
make verify-assets EXPERIMENT=rgb &&
python -m rgb --root "$PRIVATE_ROOT" --out build/rgb-validation &&
python checks/compare_rgb.py build/rgb-validation
```

The comparison checks both offset choices, changed frame sets, affected counts, outside leakage, 12 offset means and the saved bilabial trace. If it fails, inspect the filenames, source preprocessing, audio origin and checkpoint before changing any tolerance.

4. Use [mesh and reward instructions](RERUN.md) and [decoder instructions](REPRODUCE.md) with private inputs. PLRS inference was reproduced from prepared mesh and audio inputs. Raw mesh preprocessing and frozen decoder inference remain pending independent validation.
5. Resume multi-speaker work only after documenting discrepancies. Freeze the speaker split and pose bins before measuring responses. Track excluded cases and calibration failures.
