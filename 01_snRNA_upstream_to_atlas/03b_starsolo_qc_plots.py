"""Generate Stage-1 STARsolo QC deliverables:
1. Consolidated metrics_summary.csv across all 7 samples
2. Barcode Rank Plot (Knee Plot) per sample and combined panel
3. Sequencing Saturation & Mapping Rate summary plot
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_summary_csv(path: Path) -> dict[str, str]:
    metrics = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                metrics[row[0].strip()] = row[1].strip()
    return metrics


def load_umi_sorted(path: Path) -> np.ndarray:
    vals = np.loadtxt(path, dtype=np.int64)
    if vals.ndim == 0:
        vals = np.array([int(vals)], dtype=np.int64)
    return np.sort(vals)[::-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-sheet", default=r"F:\ZC4H2项目\analysis\metadata\sample_sheet.csv")
    parser.add_argument("--upstream-dir", default=r"D:\ZC4H2_Analysis\upstream")
    parser.add_argument("--out-dir", default=r"F:\ZC4H2项目\analysis\results\qc")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    upstream = Path(args.upstream_dir)
    samples = pd.read_csv(args.sample_sheet)

    rows = []
    knee_data = {}

    for _, rec in samples.iterrows():
        sid = rec["sample_id"]
        solo_dir = upstream / sid / "Solo.out" / "GeneFull"
        sum_csv = solo_dir / "Summary.csv"
        umi_txt = solo_dir / "UMIperCellSorted.txt"
        if not sum_csv.exists():
            print(f"[WARN] Missing {sum_csv}; skipping {sid}")
            continue

        m = parse_summary_csv(sum_csv)
        row = {
            "sample_id": sid,
            "group_clean": rec["group_clean"],
            "genotype": rec["genotype"],
            "sex": rec["sex"],
            "cre_status": rec["cre_status"],
            "lane_batch": rec["lane_batch"],
            **m,
        }
        rows.append(row)

        if umi_txt.exists():
            umis = load_umi_sorted(umi_txt)
            n_est = int(float(m.get("Estimated Number of Cells", 0) or 0))
            knee_data[sid] = (umis, n_est)

    if not rows:
        raise FileNotFoundError("No STARsolo Summary.csv files found.")

    df = pd.DataFrame(rows)
    out_csv = out_dir / "metrics_summary.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved consolidated metrics table: {out_csv}")

    # Plot Barcode Rank (Knee) Plots
    if knee_data:
        n = len(knee_data)
        cols = 4
        nrows = (n + cols - 1) // cols
        fig, axes = plt.subplots(nrows, cols, figsize=(4.5 * cols, 4.0 * nrows), dpi=200)
        axes = np.atleast_1d(axes).ravel()

        for ax, (sid, (umis, n_est)) in zip(axes, knee_data.items()):
            umis_pos = umis[umis > 0]
            ranks = np.arange(1, len(umis_pos) + 1)
            if n_est > 0 and n_est < len(umis_pos):
                ax.loglog(ranks[:n_est], umis_pos[:n_est], color="#1f77b4", lw=2, label="Cells")
                ax.loglog(ranks[n_est:], umis_pos[n_est:], color="#b0b0b0", lw=1.5, label="Background")
                ax.axvline(n_est, color="#d62728", ls="--", lw=1, label=f"n={n_est:,}")
            else:
                ax.loglog(ranks, umis_pos, color="#1f77b4", lw=2)
            ax.set_title(sid, fontsize=10, fontweight="bold")
            ax.set_xlabel("Barcode Rank")
            ax.set_ylabel("UMI Counts")
            ax.grid(True, which="both", ls=":", alpha=0.4)
            ax.legend(fontsize=7, frameon=False)

        for ax in axes[len(knee_data) :]:
            ax.axis("off")

        fig.suptitle("STARsolo GeneFull Barcode Rank Plots (Knee Plots)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / "01_barcode_rank_knee_plots.pdf")
        fig.savefig(out_dir / "01_barcode_rank_knee_plots.png", dpi=200)
        plt.close(fig)

    # Plot Sequencing Saturation & Key QC Rates
    sat_col = next((c for c in df.columns if "Saturation" in c), None)
    q30_col = next((c for c in df.columns if "Q30 Bases in RNA" in c), None)
    med_gene_col = next((c for c in df.columns if "Median GeneFull per Cell" in c or "Median Genes per Cell" in c), None)
    if sat_col or med_gene_col:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=200)
        x = np.arange(len(df))
        if sat_col:
            vals = pd.to_numeric(df[sat_col], errors="coerce") * (100.0 if df[sat_col].astype(float).max() <= 1.0 else 1.0)
            axes[0].bar(x, vals, color="#2ca02c", alpha=0.85)
            axes[0].set_title("Sequencing Saturation (%)")
            axes[0].set_ylim(0, 100)
        if q30_col:
            vals = pd.to_numeric(df[q30_col], errors="coerce") * (100.0 if df[q30_col].astype(float).max() <= 1.0 else 1.0)
            axes[1].bar(x, vals, color="#1f77b4", alpha=0.85)
            axes[1].set_title("Q30 Bases in RNA Read (%)")
            axes[1].set_ylim(0, 100)
        if med_gene_col:
            vals = pd.to_numeric(df[med_gene_col], errors="coerce")
            axes[2].bar(x, vals, color="#ff7f0e", alpha=0.85)
            axes[2].set_title("Median Genes / Nucleus")

        for ax in axes:
            ax.set_xticks(x)
            ax.set_xticklabels(df["sample_id"], rotation=35, ha="right", fontsize=8)
            ax.grid(axis="y", ls=":", alpha=0.4)

        fig.tight_layout()
        fig.savefig(out_dir / "01_saturation_and_qc_metrics.pdf")
        fig.savefig(out_dir / "01_saturation_and_qc_metrics.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
