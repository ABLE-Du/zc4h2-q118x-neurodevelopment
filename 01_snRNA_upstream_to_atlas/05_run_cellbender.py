"""Stage-2A: Run CellBender 0.4.0 (--cuda, RTX 4060) ambient RNA removal on all 7 samples."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd


CELLBENDER_EXE = Path(r"D:\ZC4H2_Analysis\venv_sc\Scripts\cellbender.exe")
UPSTREAM_DIR = Path(r"D:\ZC4H2_Analysis\upstream")
CB_OUT_DIR = Path(r"D:\ZC4H2_Analysis\cellbender")
METRICS_CSV = Path(r"F:\ZC4H2项目\analysis\results\qc\metrics_summary.csv")
SUMMARY_OUT = Path(r"F:\ZC4H2项目\analysis\results\qc\02_cellbender_metrics_summary.csv")


def main() -> None:
    if not CELLBENDER_EXE.exists():
        raise FileNotFoundError(f"Missing cellbender executable: {CELLBENDER_EXE}")
    metrics_df = pd.read_csv(METRICS_CSV)
    CB_OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    t_all = time.time()

    for _, row in metrics_df.iterrows():
        sid = str(row["sample_id"])
        est_cells = int(round(float(row["Estimated Number of Cells"])))
        in_h5 = UPSTREAM_DIR / sid / "raw_feature_bc_matrix.h5"
        if not in_h5.exists():
            raise FileNotFoundError(f"Missing STARsolo raw h5 for {sid}: {in_h5}")

        s_dir = CB_OUT_DIR / sid
        s_dir.mkdir(parents=True, exist_ok=True)
        out_h5 = s_dir / f"{sid}_cb.h5"
        filt_h5 = s_dir / f"{sid}_cb_filtered.h5"
        cb_metrics = s_dir / f"{sid}_cb_metrics.csv"

        elapsed_s = 0.0
        if filt_h5.exists() and filt_h5.stat().st_size > 0 and cb_metrics.exists() and cb_metrics.stat().st_size > 0:
            print(f"[SKIP] {sid}: {filt_h5.name} and metrics already exist.", flush=True)
        else:
            cmd = [
                str(CELLBENDER_EXE),
                "remove-background",
                "--cuda",
                "--input", str(in_h5),
                "--output", str(out_h5),
                "--expected-cells", str(est_cells),
                "--total-droplets-included", "35000",
                "--fpr", "0.01",
                "--epochs", "150",
                "--posterior-batch-size", "64",
                "--cpu-threads", "8",
            ]
            print(f"\n{'='*65}\n[RUN] CellBender for {sid} (expected_cells={est_cells})\n{'='*65}", flush=True)
            print("CMD:", " ".join(cmd), flush=True)
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=str(s_dir), env=env)
            elapsed_s = time.time() - t0
            if proc.returncode != 0:
                raise RuntimeError(f"CellBender failed for {sid} with exit code {proc.returncode}")
            if not (filt_h5.exists() and filt_h5.stat().st_size > 0):
                raise RuntimeError(f"CellBender did not produce expected output: {filt_h5}")
            print(f"[DONE] {sid} finished in {elapsed_s/60:.2f} min ({filt_h5.stat().st_size/1024**2:.1f} MB)", flush=True)

        m_row: dict = {
            "sample_id": sid,
            "expected_cells_starsolo": est_cells,
            "runtime_min": round(elapsed_s / 60.0, 2),
        }
        if cb_metrics.exists():
            # CellBender writes key,value two-column CSV with no header
            mdf = pd.read_csv(cb_metrics, header=None, names=["metric", "value"])
            for _, mr in mdf.iterrows():
                m_row[str(mr["metric"]).strip()] = mr["value"]
        summary_rows.append(m_row)

    out_df = pd.DataFrame(summary_rows)
    out_df.to_csv(SUMMARY_OUT, index=False, encoding="utf-8-sig")
    print(f"\nAll {len(summary_rows)} samples completed in {(time.time()-t_all)/60:.2f} min.", flush=True)
    print(f"Saved CellBender summary: {SUMMARY_OUT}", flush=True)
    show_cols = [c for c in ["sample_id", "expected_cells_starsolo", "found_cells", "fraction_counts_removed", "final_elbo", "runtime_min"] if c in out_df.columns]
    print(out_df[show_cols].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
