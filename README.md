# GeoSync · When does a lip-sync evaluator change its mind?

A speaker closes their lips for a **/b/**. Open the lips slightly for just two frames and leave the audio unchanged. Can a lip-sync evaluator spot the edit? Will it give the same answer if we start scoring one frame later?

GeoSync tests those questions with controlled changes to 3D face meshes and video. **In 5 of 20 screened mesh pairs, moving the sampling grid reversed which version scored higher.** The audio and both candidate sequences stayed fixed.

[Reference sheet](#reference-sheet) · [Mesh experiment](#1-does-the-starting-frame-change-the-winner) · [Video experiment](#2-can-a-short-error-disappear-in-a-clip-average) · [Decoder experiment](#3-which-latent-positions-should-we-change) · [CPU replay](#reproduce-the-analysis)

## Reference sheet

![Illustrated original and edited mouths at frames 94 through 103. The two edited frames overlap windows starting at 94 through 99.](figures/reference.png)

Read across the first two rows to compare the original and edited sequence. The mouth shapes are **illustrations**. The frame indices and scores come from the [recorded SyncNet trace](evidence/rgb.csv). Each colored row below them is a five-frame window. Orange marks the edited frames.

For each window, compute **reward drop = original reward − edited reward**. A positive drop means the evaluator prefers the original. A negative drop means it prefers the edit. Each evaluator has its own scale.

| Experiment | What changes | What stays fixed | Main observation |
|---|---|---|---|
| 3D mesh | First sampled window | Mesh pair and audio | 5/20 strict pairs reversed |
| RGB video | Audio index and edit type | Source clip and crop | Closure drop ranged from −1.031 to +3.627 |
| Frozen decoder | Which four latent positions receive an update | Reference, decoder and update norm | Mean recovery improved by 2.90 percentage points, with uncertainty spanning zero |

## 1. Does the starting frame change the winner?

**Hypothesis.** A brief closure near a window boundary can receive different scores depending on where it falls within the window. Sampling every fifth frame could make the comparison depend on the starting frame.

We evaluated original and perturbed VOCASET mesh sequences at 30 fps using PLRS. Dense evaluation scores every valid five-frame window. For sparse evaluation, phase 0 uses starts 0, 5, 10 and so on. Phase 1 uses 1, 6, 11. We repeat this for all five phases, trimming the tail to give each phase the same number of starts.

![Preference signs for every strict mesh pair. C04, C06, C08, C12 and C21 reverse across sparse phases.](figures/phases.png)

**Read column C06.** Its average drop was +0.00161 over all starts. Phase 1 gave +0.00567 and phase 2 gave −0.00569. Shifting the starting grid by one frame changed the winner.

Of 48 attempted utterances, 35 passed initial screening across 10 speakers. Twenty passed the stricter lip-aperture check at evaluator frame rate. Dense scoring preferred the original in 34/35 accepted pairs and 20/20 strict pairs. Sparse scoring reversed in 10/35 and 5/20 respectively.

**How much do small differences matter?** Count a reversal only if one phase exceeds +m and another falls below −m.

| Margin m in PLRS units | Accepted pairs | Strict pairs |
|---:|---:|---:|
| 0 | 10/35 | 5/20 |
| 0.001 | 7/35 | 3/20 |
| 0.005 | 3/35 | 2/20 |

These exploratory margins have no established perceptual meaning. The matched non-bilabial mesh control also produced a substantial penalty. The experiment establishes sensitivity to sampling in these selected examples. It leaves open whether people would agree with the rankings.

[Mesh scores](evidence/mesh.csv) · [Sampling analysis](replay.py) · [Margin sweep](margins.py)

## 2. Can a short error disappear in a clip average?

**Hypothesis.** Averaging over a whole clip can hide a strong local response. Audio alignment may also change the direction of that response.

In one five-second clip, three edited source frames became frames 98 and 99 after conversion to 25 fps. SyncNet compared the same audio against the original, a weakened closure, a blur control and an edit at a vowel. The controls closely matched the per-frame RMS pixel change.

![At zero shift the closure edit scored above the original. The original scored higher at 80, 120 and 160 ms.](figures/offsets.png)

The original clip alone selected an audio shift of +3 frames. This pairs video window k with audio window k+3. Excluding the affected starts from calibration gave the same shift. This does not establish a physical recording delay.

* **At +120 ms**, the closure drop averaged +3.627 across six overlapping windows. The blur control gave −0.509 and the vowel edit +1.413.
* **Across all 117 windows**, the closure drop averaged +0.186. The other 111 windows had zero change, so the 19.5-fold difference follows directly from averaging.
* **At zero shift**, the closure drop was −1.031. The same visual edit now scored better than the original.

The six windows describe one event. The vowel edit also used a different resizing order. More speakers, consistent preprocessing and pose checks are needed before drawing conclusions about phoneme specificity.

[Recorded offsets](evidence/reported_offsets.csv) · [RGB scoring](rgb/scoring.py) · [Rerun instructions](docs/RERUN.md)

## 3. Which latent positions should we change?

**Hypothesis.** When only four latent positions can change, ranking them by their effect on decoded pixels may recover more of the target region than selecting by spatial coordinates alone.

Using a frozen LTX-2 decoder, we applied clean-reference corrections with the same update norm per pair. Recovery measures the fraction of the original local mean squared error removed by the correction. The chart shows the difference between decoder-based selection and coordinate pooling for each case.

![Twenty paired recovery differences sorted from lowest to highest. Six favor pooling, three tie and eleven favor decoder sensitivity.](figures/decoder.png)

Mean recovery rose from **62.77% to 65.67%**. The paired improvement was **+2.90 percentage points**, with an exploratory 95% speaker-bootstrap interval of **−0.18 to +5.69** across 10 speakers. A direct energy baseline changed outside pixels less on average. The clean target was available during correction, so the experiment cannot establish better audiovisual synchronization or policy learning.

[Decoder measurements](evidence/latent.csv) · [Paired bootstrap](paired.py) · [Full comparison](docs/FINDINGS.md)

## Reproduce the analysis

[Environment setup](docs/INSTALLATION.md) · [Dataset access](docs/DATASETS.md) · [Usage restrictions](docs/LICENSING.md) · [Experiment guide](docs/EXPERIMENTS.md)

From the repository root, use Python 3.12. These commands replay saved numerical evidence with the standard library. No model downloads or GPU are required.

```sh
python3 -m unittest discover -s tests -v
python3 replay.py
python3 margins.py
python3 paired.py
```

Optional Conda setup uses `conda env create -f environment.yml` followed by `conda activate geosync-replay`. Inspect `build/mesh.csv`, `build/latent.csv` and `build/report.json` for the replay outputs.

To run the four synthetic scoring tests and regenerate every figure, use the following in a Python 3.12 environment.

```sh
python3 -m pip install numpy==2.3.5 matplotlib==3.10.8
python3 -m unittest discover -s checks -v
python3 generate_figures.py
```

## Scope and next experiments

The contribution is the controlled edit design, paired evaluation and sensitivity analysis. PLRS, SyncNet and LTX-2 are external models. Raw recordings, licensed meshes and model weights are excluded. Recomputing scores from raw inputs requires separate assets and environment validation.

Next, repeat the video experiment on held-out speakers, stratify by head pose and compare the rankings with blinded human judgments.

[Findings](docs/FINDINGS.md) · [Reproduction boundaries](docs/REPRODUCE.md) · [Provenance](docs/PROVENANCE.md) · [Research plan](docs/TODO.md)
