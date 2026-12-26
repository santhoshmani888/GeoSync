# GeoSync | When does a lip-sync evaluator reverse its preference?

**Independent research by Santhosh Mani · v0.2 · pilot study**

A brief lip closure can fall at different positions in a five-frame scoring window. Does moving the sampling grid change which video wins, even when both videos and the audio stay fixed?

In 20 mesh pairs that passed a stricter closure audit, dense evaluation preferred the original every time. **Five pairs reversed preference across sparse sampling phases.** The result concerns these screened examples. It is not an estimate of failure rates in generated videos.

## Reproduce the tables on CPU

Run from this directory with Python 3.12. The score analysis uses only the standard library. No downloads, credentials, weights or GPU are needed.

```sh
python3 -m unittest discover -s tests -v
python3 replay.py
python3 paired.py
python3 margins.py
```

Alternatively run `conda env create -f environment.yml` and `conda activate geosync-replay` first. Inspect individual clips in `build/mesh.csv`, all saved deterministic budget comparisons in `build/latent.csv` and counts in `build/report.json`. The paired analysis resamples speakers. The margin sweep checks how much reversals depend on small score differences.

| Analysis | Evidence | Main limitation |
|---|---|---|
| Mesh sampling | 10/35 accepted pairs reverse, 5/20 in the strict subset | Selected interventions, correlated windows |
| RGB sensitivity | One lip edit gives +3.627 at +120 ms and −1.031 at zero shift | One speaker, fixed crop, alignment and edit artifacts |
| Frozen video decoder | Equal-budget recovery difference +2.90 percentage points | Exploratory interval spans zero, privileged reference |

The original work combines controlled articulation edits, paired scoring, temporal alignment checks and constrained decoder interventions. PLRS, SyncNet and the pretrained LTX-2 decoder are external models. No policy was trained. See [findings](docs/FINDINGS.md), [reproduction boundaries](docs/REPRODUCE.md) and [open questions](docs/TODO.md).

## How large are the reversals?

Requiring one phase below −m and another above +m gives 5/20 strict pairs at m = 0, 3/20 at 0.001 and 2/20 at 0.005. These post hoc thresholds have no established perceptual interpretation.

## Source and verification

The CPU replay above is self-contained. [Model rerun instructions](docs/RERUN.md) cover the optional RGB CLI, mesh interventions and PLRS adapter. The frozen decoder script lives in experiments/latent. Model inference requires separately obtained private inputs. The scoring tests use synthetic embeddings. See [provenance](docs/PROVENANCE.md).
