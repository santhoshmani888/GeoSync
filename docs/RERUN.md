# Resume the pilot

Use the original geosync-rgb environment on the Mac. From the release root, run the following in a fresh output directory.

```sh
conda activate geosync-rgb
python -m unittest discover -s checks -v
python -m rgb --root "$HOME/research/geosync/Perceptual-3D-Talking-Head" --out build/pilot
python checks/compare_rgb.py build/pilot
```

The private root must contain third_party/syncnet_python/SyncNetModel.py and its data/syncnet_v2_modern.pt state dict, audios/test_audio.wav and rgb_sync_inputs/{gt,cf,sham_blur,nonbilabial}. Supply identical zero-padded PNG filenames across tracks in temporal order, 224 square pixels at 25 fps. Use a trusted upstream checkout. Python needs NumPy, Pillow, SciPy, python_speech_features and PyTorch. Save exact versions privately with python -m pip freeze. The existing replay Conda environment covers analysis only.

Positive shift s pairs video k with audio k+s. The original search uses starts 15 through n−16 inclusive. The second search removes starts overlapping the bilabial edit. Both use smallest absolute shift for tied costs. All conditions share the resulting shift sweep and use every valid start. Phase summaries drop the unbalanced tail. The comparison command checks the full saved trace and all 12 reported local means with absolute tolerance 0.0001. Investigate deviations before scaling. The pilot uses a fixed crop without pose correction.

## Mesh experiment

Use a fresh private working directory. The mesh scripts run at top level and may overwrite previous outputs. Set G to the absolute release directory. Supply trusted VOCASET trainingdata files under data/trainingdata (data_verts.npy, subj_seq_to_idx.pkl, raw_audio_fixed.pkl), data/sentencestext.zip, assets/flame_template.ply, assets/flame_static_embedding_68.pkl, mesh_edges.npy and mouth_indices.npy. Pickle inputs must be trusted. Use NumPy, SciPy and trimesh. With the local MFA models installed, the proposed sequence is

```sh
python "$G/experiments/mesh/prepare_batch.py"
conda run -n geosync-align mfa align geosync_batch/corpus english_us_mfa english_mfa geosync_batch/aligned
python "$G/experiments/mesh/generate_batch.py"
python "$G/experiments/mesh/audit_closure.py"
python "$G/experiments/mesh/generate_matched_controls.py"
```

Set PLRS_ROOT to the upstream repository with evaluation/evaluate_PLRS.py. Use its environment, trusted checkpoint and matching architecture settings. The adapter overrides compute_plrs. If upstream imports are unavailable, restore the original local environment before proceeding.

```sh
for condition in ground_truth closure control; do
  PYTHONPATH="$PLRS_ROOT/evaluation:$PLRS_ROOT" python "$G/experiments/rewards/evaluate_PLRS_dense.py" \
    --eval_data_path "geosync_batch/cases/$condition" --wav_path geosync_batch/wav \
    --model_path "${CHECKPOINT:?}" --depth "${DEPTH:?}" --depth_audio "${DEPTH_AUDIO:?}" \
    --device cpu --stride 1 --scores_csv "scores/$condition.csv" || break
done
```

These are research entry points. The original architecture settings, asset versions and export to anonymized evidence still need independent verification. See REPRODUCE.md for decoder commands.
