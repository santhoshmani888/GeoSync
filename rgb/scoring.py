"""Score all valid starts at a common audio shift. Indices are zero-based."""
import numpy as np

WINDOW = 5
FPS = 25


def window_count(frames, samples, features):
    # Preserve the pilot's conservative final-start convention.
    return min(min(frames, samples // 640) - WINDOW, (features - 20) // 4 + 1)


def overlap(starts, edits):
    return np.isin(starts[:, None] + np.arange(WINDOW), edits).any(axis=1)


def calibrate(gt, audio, exclude=(), radius=15):
    if gt.shape != audio.shape or radius < 0:
        raise ValueError("Invalid embedding shapes or search radius")
    core = np.arange(radius, len(gt) - radius)
    core = core[~overlap(core, exclude)]
    if not len(core):
        raise ValueError("No calibration windows remain")
    costs = {s: float(np.linalg.norm(gt[core] - audio[core+s], axis=1).mean())
             for s in range(-radius, radius+1)}
    return min(costs, key=lambda s: (costs[s], abs(s))), costs


def score(gt, edited, audio, edits, shift):
    if gt.shape != edited.shape or gt.shape != audio.shape:
        raise ValueError("Embedding dimensions differ")
    n = len(gt)
    k = np.arange(max(0, -shift), min(n, n-shift))
    hit = overlap(k, edits)
    if not hit.any():
        raise ValueError(f"No affected window at shift {shift}")
    a = audio[k+shift]
    original = -np.linalg.norm(gt[k]-a, axis=1)
    variant = -np.linalg.norm(edited[k]-a, axis=1)
    drop = original - variant
    balanced = k[:len(k)//WINDOW*WINDOW]
    phases = []
    for p in range(WINDOW):
        indices = np.flatnonzero(balanced % WINDOW == p)
        if indices.size:
            phases.append(dict(phase=p, mean_drop=float(drop[indices].mean()),
                               affected_windows=int(hit[indices].sum())))
    summary = dict(audio_shift_frames=shift, audio_shift_ms=40*shift,
                   valid_windows=len(k), affected_windows=int(hit.sum()),
                   positive_windows=int((drop[hit] > 0).sum()),
                   mean_local_drop=float(drop[hit].mean()),
                   mean_global_drop=float(drop.mean()),
                   max_outside_abs_drop=float(abs(drop[~hit]).max()) if (~hit).any() else None,
                   sparse_phases=phases)
    return summary, zip(k, k/FPS, original, variant, drop, hit.astype(int))
