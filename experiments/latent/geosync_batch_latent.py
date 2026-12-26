#!/usr/bin/env python3
"""GeoSync step 4: reproduce mesh renders and compare frozen-VAE interventions.

Run from the Perceptual-3D-Talking-Head repository root.
No weights are trained. Donor and gradient experiments both use privileged
clean-reference *pixel loss*; neither is an audiovisual reward experiment.

Dependencies: numpy, opencv-python (prepare); torch, diffusers (evaluate).
"""
import argparse
import csv
import json
import zlib
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


def dump_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                        for k, v in row.items()})


def prepare(args):
    import cv2

    root, out = args.root, args.pairs
    out.mkdir(parents=True, exist_ok=True)
    audit = json.loads((root / "closure_audit.json").read_text())
    manifest = {x["clip"]: x for x in json.loads(
        (root / "counterfactual_manifest.json").read_text())}
    faces = np.load("mesh_faces.npy", allow_pickle=False).astype(np.int64)
    mouth = np.unique(np.load("mouth_indices.npy", allow_pickle=False))
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert faces.min() >= 0 and faces.max() < 5023
    lip_faces = np.isin(faces, mouth).all(axis=1)
    F, H, W = 17, 128, 128
    eligible = [a for a in audit if a["closure_removed"]]
    if args.limit is not None:
        eligible = eligible[:args.limit]
    records = []
    for a in eligible:
        clip = a["clip"]
        row = {"clip": clip, "phoneme": a["phoneme"]}
        try:
            meta = manifest[clip]
            gt = np.load(root / "cases/ground_truth" / f"{clip}.npy",
                         allow_pickle=False).reshape(-1, 5023, 3)
            neg = np.load(root / "cases/closure" / f"{clip}.npy",
                          allow_pickle=False).reshape(-1, 5023, 3)
            if gt.shape != neg.shape or len(gt) < F:
                raise ValueError(f"Mesh pair has incompatible shapes {gt.shape}, {neg.shape}")
            if not (np.isfinite(gt).all() and np.isfinite(neg).all()):
                raise ValueError("Non-finite mesh")
            # Match the user's previous renderer: cases are 30 FPS, manifest is 60 FPS.
            peak = int(meta["peak_frame60"]) // 2
            start = max(0, min(peak - F // 2, len(gt) - F))
            changed = np.flatnonzero(np.any(gt != neg, axis=(1, 2)))
            n_inside = int(((changed >= start) & (changed < start + F)).sum())
            gt, neg = gt[start:start + F], neg[start:start + F]
            center = gt[:, mouth, :2].mean(axis=(0, 1))
            span = 1.8 * np.ptp(gt[:, mouth, 0])
            if not span > 0:
                raise ValueError("Zero mouth span")

            def render(v):
                xy = v[:, :2] - center
                xy[:, 0] = xy[:, 0] * W / span + W / 2
                xy[:, 1] = -xy[:, 1] * H / span + H / 2
                xy = np.rint(xy).astype(np.int32)
                depth = v[faces, 2].mean(axis=1)
                image = np.full((H, W, 3), 30, dtype=np.uint8)
                # Same painter order and triangle coloring as original.
                polys = xy[faces]
                lo, hi = polys.min(axis=1), polys.max(axis=1)
                visible = ((hi[:, 0] >= 0) & (lo[:, 0] < W) &
                           (hi[:, 1] >= 0) & (lo[:, 1] < H))
                for i in np.argsort(depth):
                    if visible[i]:
                        cv2.fillConvexPoly(
                            image, polys[i], (135, 100, 100) if lip_faces[i]
                            else (200, 200, 200), lineType=cv2.LINE_8)
                return image

            positive = np.stack([render(v) for v in gt])
            negative = np.stack([render(v) for v in neg])
            diff = np.abs(positive.astype(np.float32) - negative.astype(np.float32))
            mask = (diff.max(axis=-1) > 4).astype(np.uint8)
            mask = np.stack([cv2.dilate(m, np.ones((3, 3), np.uint8)) for m in mask])
            if not mask.any():
                raise ValueError("Empty rendered intervention mask")
            path = out / f"{clip}.npz"
            np.savez_compressed(path, positive=positive, negative=negative, mask=mask)
            row.update(status="ok", subject=meta["subject"], crop_start30=start,
                       peak30=peak, crop_end30_exclusive=start + F,
                       changed_mesh_frames_total=len(changed),
                       changed_mesh_frames_in_crop=n_inside,
                       covers_all_changed_frames=n_inside == len(changed),
                       changed_render_frames=np.flatnonzero(mask.any(axis=(1, 2))).tolist(),
                       mask_fraction=float(mask.mean()), pair=str(path))
            print(clip, "frames", row["changed_render_frames"],
                  "mask fraction", round(row["mask_fraction"], 5),
                  "full event", row["covers_all_changed_frames"], flush=True)
        except (OSError, KeyError, ValueError) as exc:
            row.update(status="failed", error=str(exc))
            print("FAILED", clip, exc, flush=True)
        records.append(row)
        dump_json(out / "prepare_manifest.json", records)
    print("Prepared", sum(x["status"] == "ok" for x in records), "/", len(eligible))


def read_pair(path):
    with np.load(path, allow_pickle=False) as d:
        p, n, m = (d[k] for k in ("positive", "negative", "mask"))
    if p.shape != n.shape or p.ndim != 4 or p.shape[-1] != 3:
        raise ValueError(f"{path}: expected matching (F,H,W,3) RGB arrays")
    if m.shape != p.shape[:-1] or not np.isin(m, (0, 1)).all():
        raise ValueError(f"{path}: mask must be binary (F,H,W)")
    if p.dtype != np.uint8 or n.dtype != np.uint8:
        raise ValueError(f"{path}: expected uint8 RGB as in original renderer")
    if not m.any() or m.all():
        raise ValueError(f"{path}: need both edited and preserved pixels")
    f, h, w = m.shape
    if (f - 1) % 8 or h % 32 or w % 32:
        raise ValueError(f"{path}: shape incompatible with nominal LTX-2 pooling")
    return p, n, m


def summarize(rows, out):
    valid = [r for r in rows if r.get("feasible")]
    # Aggregate repeated random masks within a clip first, never as independent clips.
    per_clip = defaultdict(list)
    for r in valid:
        key = (r["clip"], r["family"], r["method"], r["tokens"], r["fraction"])
        per_clip[key].append(r)
    groups = defaultdict(list)
    for (clip, fam, method, k, frac), vals in per_clip.items():
        groups[(fam, method, k, frac)].append({
            "clip": clip, "subject": vals[0]["subject"],
            "actual_support": vals[0].get("actual_support", k),
            **{col: float(np.mean([v[col] for v in vals])) for col in
               ("recovery", "outside_rmse", "latent_norm", "budget")},
        })
    summary = []
    for (fam, method, k, frac), vals in sorted(groups.items()):
        all_rows = [r for r in rows if
                    (r["family"], r["method"], r["tokens"], r["fraction"])
                    == (fam, method, k, frac)]
        summary.append({"family": fam, "method": method, "tokens": k,
                        "fraction": frac, "clips": len(vals),
                        "actual_support_mean": float(np.mean([v["actual_support"] for v in vals])),
                        "subjects": len({v["subject"] for v in vals}),
                        "feasible_rows": sum(r["feasible"] for r in all_rows),
                        "attempted_rows": len(all_rows),
                        **{f"mean_{c}": float(np.mean([v[c] for v in vals]))
                           for c in ("recovery", "outside_rmse", "latent_norm", "budget")}})
    write_csv(out / "summary.csv", summary)

    comparisons = []
    for fam, preferred, baseline in [
        ("donor", "decoder_aware", "coordinate_pooling"),
        ("one_step", "decoder_gradient", "pool_gradient"),
        ("iterative", "preserve_decoder", "plain_decoder"),
    ]:
        for k, frac in sorted({(key[2], key[3]) for key in groups if key[0] == fam}):
            aa = {r["clip"]: r for r in groups.get((fam, preferred, k, frac), [])}
            bb = {r["clip"]: r for r in groups.get((fam, baseline, k, frac), [])}
            common = sorted(aa.keys() & bb.keys())
            if not common:
                continue
            dr = np.array([aa[c]["recovery"] - bb[c]["recovery"] for c in common])
            dl = np.array([aa[c]["outside_rmse"] - bb[c]["outside_rmse"] for c in common])
            comparisons.append({"family": fam, "method": preferred, "baseline": baseline,
                                "tokens": k, "fraction": frac, "n_clips": len(common),
                                "n_subjects": len({aa[c]["subject"] for c in common}),
                                "mean_recovery_delta_pp": float(dr.mean() * 100),
                                "median_recovery_delta_pp": float(np.median(dr) * 100),
                                "mean_outside_rmse_delta": float(dl.mean()),
                                "recovery_wins": int((dr > 1e-6).sum()),
                                "recovery_losses": int((dr < -1e-6).sum()),
                                "pareto_wins": int(((dr >= 0) & (dl <= 0) &
                                                    ((dr > 1e-6) | (dl < -1e-8))).sum())})
    write_csv(out / "paired_summary.csv", comparisons)


def evaluate(args):
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKLLTX2Video

    out = args.out
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is nonempty. Use a new --out to preserve past results.")
    out.mkdir(parents=True, exist_ok=True)
    if args.pairs.is_file():
        files = [args.pairs]
        metadata = {}
    else:
        metadata_path = args.pairs / "prepare_manifest.json"
        if metadata_path.exists():
            audit = json.loads(metadata_path.read_text())
            metadata = {r["clip"]: r for r in audit if r["status"] == "ok"}
            files = [args.pairs / f"{c}.npz" for c in metadata]
        else:
            metadata = {}
            files = sorted(args.pairs.glob("*.npz"))
    if args.limit is not None:
        files = files[:args.limit]
    if not files:
        raise FileNotFoundError(f"No prepared .npz pairs in {args.pairs}")
    device = args.device or os.getenv("DEVICE") or (
        "mps" if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    print("Device:", device, "Pairs:", len(files), "Loading VAE...", flush=True)
    vae = AutoencoderKLLTX2Video.from_pretrained(
        str(args.checkpoint), torch_dtype=torch.float32).to(device)
    vae.eval().requires_grad_(False)
    mean = vae.latents_mean.to(device).reshape(1, -1, 1, 1, 1)
    std = vae.latents_std.to(device).reshape(1, -1, 1, 1, 1)
    scale = vae.config.scaling_factor

    def encode(x):
        return (vae.encode(x).latent_dist.mode() - mean) * scale / std

    def decode(z):
        return vae.decode(z * std / scale + mean).sample

    dump_json(out / "config.json", {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "resolved_device": device, "torch_version": torch.__version__,
        "decoder_causal": bool(vae.config.decoder_causal),
        "loss": "privileged local pixel MSE against clean VAE reconstruction",
        "donor_budget": "minimum full donor norm across four deterministic rankings per pair and K",
        "random_policy": "no extrapolation beyond donor; infeasible rows recorded",
        "iterative_budget": "L2 ball (upper bound), not equality",
        "tokens_column": "matched comparison K; full_gradient uses all actual_support tokens",
    })
    rows, case_rows, failures = [], [], []

    def sync():
        if device.startswith("mps"):
            torch.mps.synchronize()
        elif device.startswith("cuda"):
            torch.cuda.synchronize()

    for pair_no, path in enumerate(files):
        clip = path.stem
        meta = metadata.get(clip, {})
        subject = meta.get("subject", clip.rsplit("_sentence", 1)[0])
        begin = time.time()
        print(f"[{pair_no + 1}/{len(files)}] {clip}", flush=True)
        try:
            p, n, m = read_pair(path)

            def video_tensor(x):
                return (torch.from_numpy(x).permute(3, 0, 1, 2).unsqueeze(0)
                        .to(device, dtype=torch.float32) / 127.5 - 1)

            mask = torch.from_numpy(m).to(device, dtype=torch.float32)[None, None]
            outside = 1.0 - mask
            with torch.no_grad():
                zp, zn = encode(video_tensor(p)), encode(video_tensor(n))
                yp, yn = decode(zp), decode(zn)
            if not all(bool(torch.isfinite(t).all()) for t in (zp, zn, yp, yn)):
                raise ValueError("Non-finite latent or reconstruction")
            if yn.shape[2:] != mask.shape[2:]:
                raise ValueError(f"Decoder output {tuple(yn.shape)} mismatches mask {tuple(mask.shape)}")

            def local(y):
                return ((y - yp).square() * mask).sum() / (3 * mask.sum())

            def preserve(y):
                return ((y - yn).square() * outside).sum() / (3 * outside.sum())

            start_err = float(local(yn).item())
            if start_err <= 1e-10:
                raise ValueError(f"Negligible decoded local error: {start_err}")
            delta = (zp - zn).detach()
            z = zn.detach().requires_grad_(True)
            sync()
            t0 = time.time()
            g = torch.autograd.grad(-local(decode(z)), z)[0].detach()
            sync()
            grad_time = time.time() - t0
            del z
            if not bool(torch.isfinite(g).all()):
                raise ValueError("Non-finite decoder gradient")
            credit = g.norm(dim=1)
            oracle = (g * delta).sum(dim=1)
            energy = delta.norm(dim=1)
            chunks = [mask[:, :, :1]] + [
                mask[:, :, t:t + 8].mean(dim=2, keepdim=True)
                for t in range(1, mask.shape[2], 8)]
            pooled = F.avg_pool3d(torch.cat(chunks, dim=2),
                                  kernel_size=(1, 32, 32)).squeeze(1)
            if pooled.shape != credit.shape:
                raise ValueError("Coordinate pooling shape differs from latent grid")
            masses = credit.sum(dim=(0, 2, 3))
            masses = masses / masses.sum().clamp_min(1e-12)
            outside_mass = float((credit * (pooled == 0)).sum().item() /
                                 max(credit.sum().item(), 1e-12))
            case_row = {"clip": clip, "subject": subject, "phoneme": meta.get("phoneme"),
                        "initial_error": start_err, "total_delta_norm": delta.norm().item(),
                        "latent_shape": list(zn.shape), "mask_fraction": float(m.mean()),
                        "gradient_seconds": grad_time, "temporal_credit": masses.cpu().tolist(),
                        "gradient_mass_outside_pool": outside_mass,
                        "nonzero_gradient_tokens": int((credit > 0).sum().item()),
                        "nonzero_pool_tokens": int((pooled > 0).sum().item()),
                        "covers_all_changed_frames": meta.get("covers_all_changed_frames")}

            def selected(score, k):
                # Use the same topk convention as user's original script.
                ids = score.flatten().topk(k).indices
                s = torch.zeros_like(score)
                s.flatten()[ids] = 1
                return s.unsqueeze(1), sorted(ids.cpu().tolist())

            def record(family, name, k, frac, budget, update, ids, repeat=0, **extra):
                base = dict(clip=clip, subject=subject, phoneme=meta.get("phoneme"),
                            family=family, method=name, tokens=k, fraction=frac,
                            budget=budget, selected_indices=ids, repeat=repeat,
                            initial_error=start_err, **extra)
                base.setdefault("actual_support", len(ids))
                if update is None:
                    rows.append(dict(base, feasible=False))
                    return
                with torch.no_grad():
                    y = decode(zn + update)
                    e, p = local(y).item(), preserve(y).item()
                    norm = update.norm().item()
                if not np.isfinite([e, p, norm]).all():
                    raise ValueError(f"Non-finite correction result: {name}")
                rows.append(dict(base, feasible=True, local_error=e,
                                 recovery=1 - e / start_err,
                                 outside_rmse=float(np.sqrt(max(0., p))),
                                 latent_norm=norm))

            def normalized(direction, budget):
                norm = float(direction.norm().item())
                if norm <= 1e-12:
                    return None
                return direction * (budget / norm)

            def iterative(s, budget, preservation_weight):
                # Same optimizer, step count and budget for all iterative methods.
                # The preservation penalty is zero on the starting image, so a
                # one-step comparison cannot test this penalty meaningfully.
                d = torch.zeros_like(zn)
                for _ in range(args.iters):
                    d = d.detach().requires_grad_(True)
                    y = decode(zn + d)
                    loss = local(y) + preservation_weight * preserve(y)
                    grad = torch.autograd.grad(loss, d)[0].detach() * s
                    del y, loss
                    d0 = d.detach()
                    if not bool(torch.isfinite(grad).all()):
                        raise ValueError("Non-finite iterative gradient")
                    gn = grad.norm().item()
                    if gn <= 1e-12:
                        d = d0
                        break
                    # Project onto the L2 ball centered at the initial latent.
                    d = d0 - (budget / args.iters) * grad / gn
                    d = d * min(1.0, budget / max(d.norm().item(), 1e-12))
                return d.detach()

            rankings = {"coordinate_pooling": pooled, "decoder_aware": credit,
                        "oracle_directional": oracle, "delta_energy": energy}
            for k in args.ks:
                if not 1 <= k <= credit.numel():
                    raise ValueError(f"K={k} invalid for {credit.numel()} latent tokens")
                masks = {name: selected(score, k) for name, score in rankings.items()}
                donors = {name: s * delta for name, (s, _) in masks.items()}
                donor_norms = {name: patch.norm().item() for name, patch in donors.items()}
                common = min(donor_norms.values())
                case_row[f"common_budget_k{k}"] = common
                case_row[f"selected_k{k}"] = {name: idx for name, (_, idx) in masks.items()}
                case_row[f"donor_norms_k{k}"] = donor_norms
                case_row[f"decoder_oracle_same_k{k}"] = (
                    masks["decoder_aware"][1] == masks["oracle_directional"][1])
                case_row[f"decoder_energy_same_k{k}"] = (
                    masks["decoder_aware"][1] == masks["delta_energy"][1])
                if common <= 1e-10:
                    raise ValueError(f"Common donor norm too small at K={k}")

                # Keep full-donor results separate: matched token count, unequal norm.
                if args.family in ("donor", "both"):
                    for name, patch in donors.items():
                        record("full_donor", name, k, 1.0, donor_norms[name],
                               patch, masks[name][1])

                # Repeat random masks with an identical seed sequence per clip;
                # no resampling to find favorable or feasible subsets.
                rng = np.random.default_rng(args.seed + zlib.crc32(clip.encode()) + k)
                random_masks = []
                for r in range(args.random_repeats):
                    ri = torch.from_numpy(rng.choice(credit.numel(), k, replace=False).astype(np.int64)).to(device)
                    rs = torch.zeros_like(credit)
                    rs.flatten()[ri] = 1
                    random_masks.append((rs.unsqueeze(1), sorted(ri.cpu().tolist())))

                for frac in args.fractions:
                    b = common * frac
                    if args.family in ("donor", "both"):
                        for name, patch in donors.items():
                            record("donor", name, k, frac, b,
                                   normalized(patch, b), masks[name][1])
                        for r, (s, ids) in enumerate(random_masks):
                            patch = s * delta
                            pn = patch.norm().item()
                            # Never scale beyond the clean donor in these controls.
                            record("donor", "random", k, frac, b,
                                   normalized(patch, b) if pn >= b - 1e-7 else None,
                                   ids, repeat=r, donor_norm=pn)
                    if args.family in ("gradient", "both"):
                        # Reference loss supplies the direction; no donor vector
                        # is copied. B is still calibrated by privileged donors,
                        # so this is diagnostic, not real reference-free editing.
                        for name, rank in [("pool_gradient", "coordinate_pooling"),
                                           ("decoder_gradient", "decoder_aware")]:
                            s, ids = masks[rank]
                            record("one_step", name, k, frac, b, normalized(s * g, b), ids)
                        # Full support is a separate baseline, not equal token count.
                        record("one_step", "full_gradient", k, frac, b,
                               normalized(g, b), list(range(credit.numel())),
                               actual_support=credit.numel())
                        for name, rank, lam in [
                            ("plain_pool", "coordinate_pooling", 0.0),
                            ("preserve_pool", "coordinate_pooling", args.weight),
                            ("plain_decoder", "decoder_aware", 0.0),
                            ("preserve_decoder", "decoder_aware", args.weight),
                        ]:
                            s, ids = masks[rank]
                            record("iterative", name, k, frac, b,
                                   iterative(s, b, lam), ids,
                                   preservation_weight=lam, iterations=args.iters)
            case_row["elapsed_seconds"] = time.time() - begin
            case_rows.append(case_row)
            print("  initial error", round(start_err, 6), "elapsed",
                  round(case_row["elapsed_seconds"], 1), "s", flush=True)
        except (ValueError, OSError, RuntimeError, KeyError) as exc:
            # If case failed after earlier methods, exclude all partial rows
            # rather than silently comparing only the methods that succeeded.
            rows = [r for r in rows if r["clip"] != clip]
            failures.append({"clip": clip, "error": str(exc)})
            print("FAILED", clip, repr(exc), flush=True)
            # CUDA/MPS OOM may leave allocator state unsuitable for a retry.
            if "out of memory" in str(exc).lower():
                dump_json(out / "failures.json", failures)
                write_csv(out / "results.csv", rows)
                raise
        finally:
            write_csv(out / "results.csv", rows)
            dump_json(out / "case_metrics.json", case_rows)
            dump_json(out / "failures.json", failures)
            summarize(rows, out)
            if device.startswith("mps"):
                torch.mps.empty_cache()
            elif device.startswith("cuda"):
                torch.cuda.empty_cache()
    print(f"Completed {len(case_rows)}/{len(files)} cases; outputs: {out}")
    if not case_rows:
        raise RuntimeError("No cases completed; inspect failures.json")


def parse_list(s, dtype):
    return [dtype(x.strip()) for x in s.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Render strict-audit pairs using the original recipe")
    p.add_argument("--root", type=Path, default=Path("geosync_batch"))
    p.add_argument("--pairs", type=Path, default=Path("latent_batch/pairs"))
    p.add_argument("--limit", type=int)
    p = sub.add_parser("evaluate", help="Run matched donor / gradient experiments")
    p.add_argument("--pairs", type=Path, default=Path("latent_batch/pairs"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ltx2_vae/vae"))
    p.add_argument("--device")
    p.add_argument("--limit", type=int)
    p.add_argument("--family", choices=("donor", "gradient", "both"), default="donor")
    p.add_argument("--ks", type=lambda v: parse_list(v, int), default=[4])
    p.add_argument("--fractions", type=lambda v: parse_list(v, float), default=[.25,.5,.75,1.])
    p.add_argument("--random-repeats", type=int, default=5)
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--weight", type=float, default=10.0,
                   help="Exploratory preservation MSE weight; choose on development data")
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("check-pair", help="Verify original vs re-rendered NPZ pixel equality")
    p.add_argument("original", type=Path)
    p.add_argument("new", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "check-pair":
        a, b = read_pair(args.original), read_pair(args.new)
        ok = True
        for key, x, y in zip(("positive", "negative", "mask"), a, b):
            equal = np.array_equal(x, y)
            print(key, "exact match:", equal, "shapes:", x.shape, y.shape)
            ok = ok and equal
        if not ok:
            raise SystemExit(1)
    else:
        if (not args.ks or len(set(args.ks)) != len(args.ks) or
            not args.fractions or len(set(args.fractions)) != len(args.fractions) or
            any(not 0 < f <= 1 for f in args.fractions) or
            args.random_repeats < 0 or args.iters < 1 or args.weight < 0):
            parser.error("Use unique positive K values, unique fractions in (0,1], nonnegative repeats/weight and positive iterations.")
        evaluate(args)


if __name__ == "__main__":
    main()
