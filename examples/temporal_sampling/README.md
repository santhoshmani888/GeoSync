# GeoSync Research · Can a one-frame shift change the winner?

A lip closure lasts two frames. Compare it with a slightly open mouth, then move the starting point of a five-frame sampling grid. In this constructed example, moving the grid by one frame flips which sequence scores higher.

![Synthetic lip aperture and five phase means under three scoring conditions](docs/comparison.svg)

## Run locally

Use Python 3.12 and the standard library. No weights, downloads or accelerator are required.

```sh
make test
make demo
```

Without Make, run `python3 -m unittest discover -s tests -v` and `python3 demo.py`. Open `build/comparison.svg` in a browser. The JSON file in the same directory contains the signals, weights and summary. Each CSV contains the paired window scores.

## Why the reversal happens

Both sequences have 24 frames. The edit changes aperture from 0 to 0.3 at frames 10 and 11. Delay the target by one frame and its values at those positions become 0.4 and 0. The edit now helps at frame 10 and hurts at frame 11. The evaluator scores each window by the negative weighted mean squared error against that target. Center weighting uses [1, 2, 4, 2, 1].

The dense score averages all 20 original-minus-edited differences. Phase p averages starts p, p+5, p+10 and p+15. Positive means the original wins. At phase 0 the two changed frames get weights 1 and 2. At phase 1 they fall in different windows with equal weight 1. The resulting means are +0.00075 and −0.00150.

| Scoring rule | Dense difference | Preference across five phases |
|---|---:|---|
| Delayed, center weighted | −0.003 | Changes sign |
| Delayed, uniform weights | −0.003 | Edit wins throughout |
| Aligned, center weighted | +0.009 | Original wins throughout |

The delayed conditions have the same dense average but different stability. These deterministic controls illustrate a possible mechanism. They do not measure a trained model, establish the cause of any observed model behavior or estimate a population failure rate.

## Audit your own scores

```sh
python3 phase_audit.py build/delayed.csv --stride 5 --margin 0.002
```

Use one clip per CSV with columns `start,original,edited`. Supply every consecutive zero-based start and higher-is-better scores. For distances, negate both columns first. The audit reports a reversal only when one phase exceeds the margin and another falls below its negative. The example above no longer counts as a reversal at 0.002. The dense mean includes all starts. Balanced phase means discard the incomplete tail and report its length.

## Scope

This standalone demonstration implements the sampling question from the GeoSync project. It was developed with AI assistance. All data are generated locally. The private model experiments, recordings, third-party checkpoints and empirical score exports are excluded.
