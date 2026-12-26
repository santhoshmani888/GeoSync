# Findings and caveats

## Sampling phase

48 attempted VOCASET utterances yielded 35 accepted pairs across 10 speakers. Eleven failed screening and two lacked a target. Twenty passed a stricter aperture check at evaluator rate. Strict labels are supplied from that audit. At 30 fps, each PLRS window covers five frames. Compute original minus edited score at each start. Dense uses every start. For the phase test, truncate the tail to a multiple of five, then average starts congruent to each phase modulo five. A reversal requires a strictly positive and a strictly negative phase mean for the same pair. This definition is sensitive to tiny differences. See the exploratory margin sweep in the README.

Dense wins were 34/35 overall and 20/20 strict. Sparse reversals were 10/35 and 5/20. The matched non-bilabial mesh control also incurred substantial penalties. In the chapter the strict mean local control drop (0.1558) exceeded the closure drop (0.1285). No general bilabial specificity follows.

## RGB development case

A 5 s clip was scored at 25 fps with 224-pixel fixed face crops and a shared 16 kHz WAV. Three source edits became two evaluator frames (98–99). Six windows starting at 94–99 intersected those frames. With reward equal to negative Euclidean embedding distance, the drop equals edited distance minus original distance. At k the implementation uses audio index k+3. Original-only calibration also selected +3 when affected visual windows were excluded. This is a scoring convention, not verified physical lag.

The local mean was +3.6272 and the 117-window mean +0.1860. Every other difference was zero. The 19.5 ratio follows exactly from 117/6. At zero shift the preference reversed. At +120 ms the blur control gave −0.5089 and vowel perturbation +1.4127. At +160 ms blur gave +0.4953. The vowel edit reversed under sparse phase 4 (−0.12554). RMS distortion matched closely but the vowel was edited after resizing, unlike the bilabial edit. The two events differ in context. The controls are reported run outputs, not independent replicates or proof of phonetic specificity.

## Frozen LTX-2 decoder

The chapter described an earlier single-pair probe with unequal update norms. The later saved donor rows cover 20 pairs and 10 speakers. On each pair, rank four tokens, take the selected clean-minus-edited latent direction and scale it to the smallest available norm across deterministic selections. Recovery is 1 − local MSE after / local MSE before. Outside RMSE measures changes beyond the target mask. Full common budget results follow.

| Selection | Recovery | Outside RMSE |
|---|---:|---:|
| Coordinate pooling | 62.77% | 0.01537 |
| Decoder sensitivity | 65.67% | 0.01376 |
| Direct delta energy | 62.01% | 0.01334 |
| Directional oracle | 63.88% | 0.01333 |

Decoder sensitivity versus pooling had 11 wins, 6 losses and 3 exact ties. The paired clip mean difference was +2.90 pp. An exploratory 95% percentile interval was −0.18 to +5.69 pp (10,000 speaker-cluster draws, seed 42, all clips of each drawn speaker retained). Ten speaker clusters and selection on successful edits limit inference. Delta energy preserves outside pixels better on average. The directional score is a first-order proxy.

At half budget the one-step full gradient recovered 68.14% using 48 positions versus 56.98% using four decoder-selected positions. Support differs. The reference-based pixel objective cannot demonstrate better audiovisual reward, human preference or RL performance.
