# Inputs and acquisition

CPU replay needs only the evidence committed here. Keep all external downloads in a separate private directory. Use provider access procedures and record the exact file revision, checksum and accepted terms privately. See [usage restrictions](LICENSING.md).

| Stage | Source and preparation |
|---|---|
| Mesh | Request [VOCASET](https://voca.is.tue.mpg.de/) access. Use the training vertices, index and fixed audio plus sentence archive. Obtain the compatible [FLAME](https://flame.is.tue.mpg.de/) template and 68-point embedding. The original mesh edges, mouth index selection and topology files are required. Their generation from raw assets is pending. |
| Alignment | In the align environment run `mfa model download dictionary english_us_mfa` and `mfa model download acoustic english_mfa` if missing. Check each with `mfa model list dictionary` and `mfa model list acoustic`. |
| Reward | Follow [PLRS](https://github.com/kaist-ami/Perceptual-3D-Talking-Head) evaluation instructions for model_eval.pth and its matching architecture. The checker assumes that upstream checkout is the private root. |
| RGB | Obtain [SyncNet](https://github.com/joonson/syncnet_python) separately. The original run used an external modern state dictionary and four prepared PNG tracks. Raw video conversion, cropping, edit generation and legacy checkpoint conversion are outside this release. No recording is included. |
| Latent | Obtain the compatible [LTX-2](https://huggingface.co/Lightricks/LTX-2) VAE in Diffusers format. Keep its config and safetensors under checkpoints/ltx2_vae/vae. Prepare the mesh cases first. |

## Check default paths

```sh
export PRIVATE_ROOT="$HOME/research/geosync/Perceptual-3D-Talking-Head"
for stage in mesh reward rgb latent; do
  make verify-assets EXPERIMENT="$stage"
done
```

The verifier reads file metadata, PNG headers and the WAV header. It never unpickles data or loads checkpoints. It checks default pilot paths, including a nonempty sample in each case group. Alternate checkpoint layouts may need manual inspection. Passing does not verify file integrity, frame timing, model provenance, case pairing or permission to use assets.

Use [RERUN](RERUN.md) for paths and sequence and [REPRODUCE](REPRODUCE.md) for decoder commands. Run mesh scripts in a fresh private working copy. Use the reward environment for mesh scripts and switch to align only for MFA.
