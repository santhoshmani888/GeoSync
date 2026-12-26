# Next experiments

- [ ] Capture upstream commits, local patch, model hashes, environment locks and per-run commands. Test from a fresh clone.
- [ ] Verify the consolidated RGB command on the private clip. Keep a common crop track, resampling order and offset per clip. Unit-test frame-to-PTS mapping, audio shift sign, interpolation boundaries and mask leakage.
- [ ] Freeze speaker splits before inspecting rewards. Run 5–10 engineering clips first. Log all failures, pose, visible closure, donor quality and matching tolerance. Use held-out speakers and report uncertainty by speaker.
- [ ] Compare multiple evaluators and blinded visual judgements. Include held-out phase margin sensitivity, known offset injections and matched sham controls at both events.
- [ ] Repeat decoder comparisons on unseen events with equal support and norm, repeated random and direct-energy baselines. Measure recovery and leakage together. Test audiovisual gradients separately from privileged pixel gradients.
- [ ] Defer policy optimization until controlled experiments justify it.
