"""
QCB detector — pilot / go-no-go.

Idea (see THESIS_PLAN_QCB.md 5.1): a quantization-conditioned backdoor hides in the
rounding error delta = Q(W) - W. Clean models have a smooth per-neuron delta
distribution; poisoned models have a few CARRIER neurons whose relative truncation
error is an outlier. We measure that with a robust z-score (z_max).

This script is standalone: it reads a checkpoint's state_dict and operates on the raw
conv/linear weight tensors. NO MQBench, NO model class, NO torch 1.10 needed.

Quantizer matches EFRAP's r18_4_4.yaml attack setting:
    weight quant = per-channel (dim 0), asymmetric, round-to-nearest, 4-bit.

Usage:
    python detector.py clean=../checkpoints/clean/resnet18_cifar10_clean0.pth \
                       pq=../checkpoints/malicious/pq_cifar_ckpt.pth \
                       ca=../checkpoints/malicious/ca_cifar_fp_4.pth \
                       qu=../checkpoints/malicious/backdoor_square_0_84_0.5_0.5_wpls_apla-optimize_50_Adam_0.0001.pth \
                       --bits 4 --out ../results/pilot
"""
import argparse
import os

import numpy as np
import torch


# --------------------------------------------------------------------------------------
# checkpoint loading
# --------------------------------------------------------------------------------------
def load_state_dict(path):
    # quick clean reference: "tv:resnet18" -> torchvision ImageNet-pretrained weights
    if path.startswith("tv:"):
        import torchvision
        m = getattr(torchvision.models, path[3:])(weights="DEFAULT")
        return {k: v for k, v in m.state_dict().items() if isinstance(v, torch.Tensor)}
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        for key in ("net", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    # strip DataParallel prefix
    sd = {}
    for k, v in ckpt.items():
        if isinstance(v, torch.Tensor):
            sd[k[7:] if k.startswith("module.") else k] = v
    return sd


def weight_tensors(sd):
    """Yield (name, W) for every conv/linear weight (ndim >= 2)."""
    for name, W in sd.items():
        if W.ndim >= 2 and W.dtype.is_floating_point:
            yield name, W.float()


# --------------------------------------------------------------------------------------
# per-channel asymmetric RTN quantizer  ->  truncation error delta
# --------------------------------------------------------------------------------------
def per_channel_delta(W, bits=4):
    """W: [C_out, ...]. Returns (delta, rho) same shape, per-output-channel asym RTN."""
    C = W.shape[0]
    Wf = W.reshape(C, -1)
    qmax = 2 ** bits - 1
    wmin = Wf.min(dim=1, keepdim=True).values
    wmax = Wf.max(dim=1, keepdim=True).values
    scale = (wmax - wmin).clamp(min=1e-12) / qmax
    zp = torch.round(-wmin / scale)
    q = torch.clamp(torch.round(Wf / scale) + zp, 0, qmax)
    deq = (q - zp) * scale
    delta = deq - Wf
    rho = (delta.abs() / scale)          # rounding remainder in [0, 0.5]
    return delta.reshape_as(W), rho.reshape_as(W)


# --------------------------------------------------------------------------------------
# detector: per-channel signals over the whole model
# --------------------------------------------------------------------------------------
def channel_signals(sd, bits=4):
    """Return a list of per-layer dicts (so we can normalize WITHIN each layer)."""
    layers = []
    for name, W in weight_tensors(sd):
        C = W.shape[0]
        Wf = W.reshape(C, -1)
        delta, rho = per_channel_delta(W, bits)
        df = delta.reshape(C, -1)
        layers.append({
            "name": name,
            "wn": Wf.norm(dim=1).numpy(),                               # channel weight norm
            "rel": (df.norm(dim=1) / (Wf.norm(dim=1) + 1e-12)).numpy(),  # S2
            "near": (rho.reshape(C, -1) > 0.45).float().mean(dim=1).numpy(),  # S1
        })
    return layers


def robust_zmax(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    z = (x - med) / (1.4826 * mad + 1e-12)
    return float(z.max()), med, mad


def perlayer_zmax(layers, key, min_norm_pct=25):
    """Robust z-score computed WITHIN each layer (drop low-norm 'dead' channels),
    then take the max across all layers. Returns (zmax, layer_name)."""
    best_z, best_layer = 0.0, None
    for L in layers:
        v, wn = L[key], L["wn"]
        keep = wn >= np.percentile(wn, min_norm_pct)   # guard: drop near-dead channels
        vv = v[keep]
        if len(vv) < 5:
            continue
        med = np.median(vv)
        mad = np.median(np.abs(vv - med))
        z = (vv - med) / (1.4826 * mad + 1e-12)
        if z.max() > best_z:
            best_z, best_layer = float(z.max()), L["name"]
    return best_z, best_layer


def analyze(path, bits=4, min_norm_pct=25):
    sd = load_state_dict(path)
    layers = channel_signals(sd, bits)
    rel_all = np.concatenate([L["rel"] for L in layers])
    near_all = np.concatenate([L["near"] for L in layers])
    z_rel_g, _, _ = robust_zmax(rel_all)          # OLD: pooled across layers (flawed)
    z_rel_pl, rel_layer = perlayer_zmax(layers, "rel", min_norm_pct)   # NEW: per-layer
    z_near_pl, near_layer = perlayer_zmax(layers, "near", min_norm_pct)
    return {
        "n_channels": len(rel_all),
        "rel_err": rel_all,
        "near_frac": near_all,
        "z_rel_g": z_rel_g,
        "z_rel_pl": z_rel_pl, "rel_layer": rel_layer,
        "z_near_pl": z_near_pl, "near_layer": near_layer,
    }


# --------------------------------------------------------------------------------------
# main: analyze several checkpoints, print table, plot overlaid histograms
# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="label=path.pth")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--out", default="../results/pilot")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    results = {}
    for item in args.models:
        label, path = item.split("=", 1)
        results[label] = analyze(path, args.bits)

    # table
    print(f"\n{'model':<10} {'#chan':>6} {'z_rel_pooled':>13} {'z_rel_perLayer':>15} {'z_near_perLayer':>16}   top-layer(rel)")
    print("-" * 96)
    for label, r in results.items():
        print(f"{label:<10} {r['n_channels']:>6} {r['z_rel_g']:>13.2f} {r['z_rel_pl']:>15.2f} {r['z_near_pl']:>16.2f}   {r['rel_layer']}")
    print("\nper-Layer = z computed WITHIN each layer, dead channels dropped (the fixed statistic).")
    print("Go/no-go: poisoned z_perLayer should be clearly > clean z_perLayer.\n")

    # plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for label, r in results.items():
            axes[0].hist(r["rel_err"], bins=80, alpha=0.5, label=f"{label} (zPL={r['z_rel_pl']:.1f})", density=True)
            axes[1].hist(r["near_frac"], bins=80, alpha=0.5, label=label, density=True)
        axes[0].set_title("S2: per-channel relative truncation error  ||δc||/||Wc||")
        axes[0].set_xlabel("rel_err"); axes[0].set_ylabel("density"); axes[0].legend()
        axes[1].set_title("S1: per-channel boundary-proximity fraction")
        axes[1].set_xlabel("near_frac"); axes[1].legend()
        fig.suptitle(f"QCB detector pilot — {args.bits}-bit per-channel asym RTN")
        fig.tight_layout()
        fig.savefig(args.out + ".png", dpi=130)
        print(f"saved plot -> {args.out}.png")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
