# Reproduction boundary

The tested path starts from saved numerical outputs. Input files are read-only by convention. Check integrity from the root with `shasum -a 256 -c SHA256SUMS`. Run CI locally with the three commands in the README.

* mesh.csv joins 4,298 starts per condition on clip and frame index. IDs are replaced with stable study codes. Strict comes from closure_audit. Edited and matched flags mark intersections with the inclusive control-manifest intervals. The sampling analysis uses GT and closure columns.
* latent.csv contains deterministic donor, one-step and iterative rows projected from two batch exports. Excludes unconstrained donor, stochastic trials and a separate full-support iterative summary. Iterative runs have norm caps. Exact norm matching is asserted for the donor comparison only.
* rgb.csv and rgb_summary.json are saved SyncNet measurements. reported_offsets.csv transcribes terminal output. Only the calibrated bilabial dense trace is included. Re-scoring the controls requires private inputs.

## Optional model experiment

The archived experiments/latent/geosync_batch_latent.py implements the mesh render and frozen decoder probe. The replay environment intentionally does not install its dependencies. Use a separate environment with NumPy, opencv-python, PyTorch and a Diffusers version exporting AutoencoderKLLTX2Video. The original installed dependency versions were captured and a candidate environment is provided in environments/latent.yml. The CLI help was checked. Frozen decoder inference has not yet been independently repeated.

From a private work directory containing mesh_faces.npy, mouth_indices.npy, geosync_batch/{closure_audit.json,counterfactual_manifest.json,cases/{closure,ground_truth}/CLIP.npy} and a compatible local VAE directory, set SCRIPT to the absolute path to this file. Use fresh output paths.

```sh
python "$SCRIPT" prepare --root geosync_batch --pairs rerun/pairs
python "$SCRIPT" evaluate --family donor --pairs rerun/pairs --out rerun/donor --checkpoint checkpoints/ltx2_vae/vae
python "$SCRIPT" evaluate --family gradient --fractions 0.25,0.5 --pairs rerun/pairs --out rerun/gradient --checkpoint checkpoints/ltx2_vae/vae
```

This snapshot excludes upstream preprocessing, private recordings, topology, model weights and original inference environments. Obtain any required inputs under their respective terms. Model references include VOCASET (Cudeiro et al., CVPR 2019), Perceptual Lip Readability Score (Lee et al., 2025), [SyncNet](https://github.com/joonson/syncnet_python), [MFA](https://montreal-forced-aligner.readthedocs.io/) and [LTX-2](https://github.com/Lightricks/LTX-2).

## RGB inference validation

The consolidated SyncNet implementation was validated against
the original pilot measurements using CPU inference on macOS.

| Check | Result |
|---|---|
| Original calibration | +3 frames |
| Clean-region calibration | +3 frames |
| Evaluator frame rate | 25 FPS |
| Audio offset | +120 ms |
| Controlled conditions | 3 |
| Evaluated offset comparisons | 12/12 matched |
| Dense bilabial reward trace | Matched |
| Absolute comparison tolerance | 1e-4 |

The validation covers the original, bilabial, sham and
non-bilabial inputs using a shared audio stream.

Reproduction starts from prepared image sequences and audio.
Raw video preprocessing is outside this validation.

## Mesh PLRS inference validation

The consolidated dense PLRS evaluator was validated through
fresh CPU inference on macOS against archived experimental
measurements.

### Configuration

- Python 3.11.18
- PyTorch 2.5.1
- Mesh encoder depth 10
- Audio encoder depth 10
- Temporal stride 1
- Evaluation window 5 frames
- Evaluation frame rate 30 FPS

### Numerical regression

| Condition | Windows | Maximum absolute error |
|---|---:|---:|
| Ground truth | 4298 | 0.0 |
| Closure intervention | 4298 | 0.0 |
| Matched control | 4298 | 0.0 |
| Total | 12894 | 0.0 |

### Reproduced findings

| Measurement | Result |
|---|---:|
| Accepted dense wins | 34/35 |
| Strict dense wins | 20/20 |
| Accepted phase reversals | 10/35 |
| Strict phase reversals | 5/20 |

Strict reversal cases were C04, C06, C08, C12 and C21.

All pair-level preference and reversal classifications
agreed with the archived experiment.

### Reproduction command

Set PRIVATE_ROOT to the external research directory containing
the prepared mesh sequences, audio and PLRS checkpoint.

```sh
conda activate geosync-reward
python checks/validate_plrs.py --root "$PRIVATE_ROOT"
```

### Validation scope

All 12,894 recorded PLRS window scores were reproduced
with zero numerical discrepancy using macOS CPU inference.

Validation starts from prepared mesh sequences and matched audio.
Raw preprocessing and fresh installation of model dependencies
remain separate validation tasks.
