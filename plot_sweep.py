#!/usr/bin/env python3
"""
Visualize Sweep Results for Diffusion Model Pruning & Finetuning.

Generates:
1. fid_vs_steps.png: Convergence curves of FID across training steps.
2. ssim_vs_steps.png: Recovery of structural similarity (SSIM) across steps.
3. pareto_tradeoff.png: FID vs Params (M) and MACs (G) at final step (5000).
4. qualitative_grid.png: Side-by-side training progress samples across methods.
"""

import os
import sys
import csv
import glob

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("[Error] matplotlib is required for plotting. Install with: pip install matplotlib")
    sys.exit(1)

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def load_sweep_csv(csv_path):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            def to_float(val):
                try:
                    return float(val)
                except (ValueError, TypeError):
                    return None
            rows.append({
                "method": r["method"],
                "ratio": to_float(r["ratio"]),
                "step": int(r["step"]) if r["step"].isdigit() else to_float(r["step"]),
                "params": to_float(r["params"]),
                "macs": to_float(r["macs"]),
                "ssim": to_float(r["ssim"]),
                "fid": to_float(r["fid"]),
                "elapsed_sec": to_float(r["elapsed_sec"]) if "elapsed_sec" in r else None,
            })
    return rows


METHOD_COLORS = {
    "magnitude": "#1f77b4",     # Blue
    "taylor": "#ff7f0e",        # Orange
    "diffpruning": "#2ca02c",   # Green
    "mi_adjacency": "#d62728",  # Red
    "mi_output": "#9467bd",     # Purple
    "mi_mid": "#8c564b",        # Brown
    "mi_combined": "#e377c2",   # Pink
    "mi_mid_output": "#17becf", # Cyan
    "mi_mid_output_mag": "#bcbd22", # Olive/Gold
    "mi_combined_mag": "#e377c2", # Pink
}

METHOD_MARKERS = {
    "magnitude": "o",
    "taylor": "s",
    "diffpruning": "^",
    "mi_adjacency": "D",
    "mi_output": "v",
    "mi_mid": "P",
    "mi_combined": "*",
    "mi_mid_output": "X",
    "mi_mid_output_mag": "d",
    "mi_combined_mag": "h",
}


def plot_metric_vs_steps(rows, metric="fid", output_dir="."):
    ratios = sorted(list(set(r["ratio"] for r in rows if r["ratio"] is not None)))
    methods = sorted(list(set(r["method"] for r in rows)))

    fig, axes = plt.subplots(1, len(ratios), figsize=(5.5 * len(ratios), 4.5), sharey=False)
    if len(ratios) == 1:
        axes = [axes]

    metric_name = "FID (Lower is better)" if metric == "fid" else "SSIM (Higher is better)"

    for idx, ratio in enumerate(ratios):
        ax = axes[idx]
        subset = [r for r in rows if r["ratio"] == ratio]

        for method in methods:
            m_rows = sorted([r for r in subset if r["method"] == method], key=lambda x: x["step"])
            # filter out step 0 if FID is huge for better scale readability
            if metric == "fid":
                steps = [r["step"] for r in m_rows if r["step"] > 0 and r["fid"] is not None]
                vals = [r["fid"] for r in m_rows if r["step"] > 0 and r["fid"] is not None]
            else:
                steps = [r["step"] for r in m_rows if r["step"] > 0 and r["ssim"] is not None]
                vals = [r["ssim"] for r in m_rows if r["step"] > 0 and r["ssim"] is not None]

            color = METHOD_COLORS.get(method, None)
            marker = METHOD_MARKERS.get(method, "o")
            ax.plot(steps, vals, label=method, color=color, marker=marker, linewidth=2, markersize=7)

        ax.set_title(f"Pruning Ratio = {ratio}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Finetuning Steps", fontsize=11)
        ax.set_ylabel(metric_name if idx == 0 else "", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(title="Method", loc="best" if metric == "fid" else "lower right")

    fig.suptitle(f"{metric.upper()} vs Finetuning Steps across Pruning Ratios", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_file = os.path.join(output_dir, f"{metric}_vs_steps.png")
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def plot_pareto(rows, output_dir="."):
    """Plot Pareto frontier of Final FID (at step 5000) vs Params and MACs."""
    final_rows = [r for r in rows if r["step"] == 5000 and r["fid"] is not None]
    methods = sorted(list(set(r["method"] for r in final_rows)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for method in methods:
        m_rows = sorted([r for r in final_rows if r["method"] == method], key=lambda x: x["params"])
        params = [r["params"] for r in m_rows]
        macs = [r["macs"] for r in m_rows]
        fids = [r["fid"] for r in m_rows]

        color = METHOD_COLORS.get(method, None)
        marker = METHOD_MARKERS.get(method, "o")

        ax1.plot(params, fids, label=method, color=color, marker=marker, linewidth=2, markersize=8)
        for p, f, r in zip(params, fids, [r["ratio"] for r in m_rows]):
            ax1.annotate(f"r={r}", (p, f), textcoords="offset points", xytext=(0, 7), ha='center', fontsize=9)

        ax2.plot(macs, fids, label=method, color=color, marker=marker, linewidth=2, markersize=8)
        for m, f, r in zip(macs, fids, [r["ratio"] for r in m_rows]):
            ax2.annotate(f"r={r}", (m, f), textcoords="offset points", xytext=(0, 7), ha='center', fontsize=9)

    ax1.set_title("FID vs Model Parameters (Step 5000)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Parameters (M)", fontsize=11)
    ax1.set_ylabel("FID (Lower is better)", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(title="Method")

    ax2.set_title("FID vs Computational MACs (Step 5000)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("MACs (G)", fontsize=11)
    ax2.set_ylabel("FID (Lower is better)", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(title="Method")

    plt.tight_layout()
    out_file = os.path.join(output_dir, "pareto_tradeoff.png")
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def build_qualitative_grid(sweep_dir, output_dir=".", ratio="0.2", steps=("1000", "5000")):
    """Assembles a side-by-side image comparison grid from finetuned/vis/."""
    if not HAS_PIL:
        print("[Warning] PIL (Pillow) not installed; skipping qualitative grid montage.")
        return

    methods = ["magnitude", "taylor", "diffpruning", "mi_adjacency", "mi_output", "mi_mid", "mi_combined"]
    img_list = []

    for m in methods:
        row_imgs = []
        for step in steps:
            path = os.path.join(sweep_dir, f"ratio_{ratio}", "methods", m, "finetuned", "vis", f"iter-{step}.png")
            if os.path.exists(path):
                row_imgs.append((f"{m} (step {step})", Image.open(path)))
        if row_imgs:
            img_list.append(row_imgs)

    if not img_list:
        return

    # Render montage
    n_rows = len(img_list)
    n_cols = len(steps)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.5 * n_rows))

    for r_idx, row in enumerate(img_list):
        for c_idx, (label, img) in enumerate(row):
            ax = axes[r_idx, c_idx] if n_rows > 1 and n_cols > 1 else axes[max(r_idx, c_idx)]
            ax.imshow(img)
            ax.set_title(label, fontsize=11, fontweight="bold")
            ax.axis("off")

    fig.suptitle(f"Qualitative Visual Inspection (Ratio = {ratio})", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_file = os.path.join(output_dir, f"qualitative_ratio_{ratio}.png")
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sweep_dir = os.path.join(base_dir, "sweep_results")
    csv_path = os.path.join(sweep_dir, "sweep_summary.csv")

    if not os.path.exists(csv_path):
        print(f"Could not find {csv_path}")
        sys.exit(1)

    print(f"Loading results from {csv_path}...")
    rows = load_sweep_csv(csv_path)

    print("Generating plots...")
    plot_metric_vs_steps(rows, metric="fid", output_dir=sweep_dir)
    plot_metric_vs_steps(rows, metric="ssim", output_dir=sweep_dir)
    plot_pareto(rows, output_dir=sweep_dir)

    for r in ["0.1", "0.2", "0.3"]:
        build_qualitative_grid(sweep_dir, output_dir=sweep_dir, ratio=r, steps=("1000", "5000"))

    print("\nAll visualizations created in:", sweep_dir)


if __name__ == "__main__":
    main()
