"""Stage-2B: Export CellBender-filtered .h5 matrices to MTX via h5py for R scDblFinder."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp


SAMPLE_SHEET = Path(r"F:\ZC4H2项目\analysis\metadata\sample_sheet.csv")
CB_DIR = Path(r"D:\ZC4H2_Analysis\cellbender")
MIN_COUNTS = 200


def read_cb_h5_csc(h5_path: Path) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(h5_path, "r") as hf:
        g = hf["matrix"]
        data = g["data"][:]
        indices = g["indices"][:]
        indptr = g["indptr"][:]
        shape = tuple(int(x) for x in g["shape"][:])
        barcodes = np.array([b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in g["barcodes"][:]])
        fg = g["features"]
        gene_ids = np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in fg["id"][:]])
        gene_names = np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in fg["name"][:]])
    mat = sp.csc_matrix((data, indices, indptr), shape=shape)
    return mat, barcodes, gene_ids, gene_names


def main() -> None:
    samples = pd.read_csv(SAMPLE_SHEET)["sample_id"].astype(str).tolist()
    for sid in samples:
        filt_h5 = CB_DIR / sid / f"{sid}_cb_filtered.h5"
        if not filt_h5.exists():
            raise FileNotFoundError(f"Missing {filt_h5}")
        mat, barcodes, gene_ids, gene_names = read_cb_h5_csc(filt_h5)
        col_sums = np.asarray(mat.sum(axis=0)).ravel()
        keep = col_sums >= MIN_COUNTS
        mat_sub = mat[:, keep].tocoo()
        bc_sub = barcodes[keep]

        out_dir = CB_DIR / sid / "filtered_mtx"
        out_dir.mkdir(parents=True, exist_ok=True)
        scipy.io.mmwrite(str(out_dir / "matrix.mtx"), mat_sub)
        (out_dir / "barcodes.tsv").write_text("\n".join(bc_sub) + "\n", encoding="utf-8")
        with open(out_dir / "features.tsv", "w", encoding="utf-8") as fh:
            for gid, gname in zip(gene_ids, gene_names):
                fh.write(f"{gid}\t{gname}\tGene Expression\n")
        print(
            f"[OK] {sid:14s}: total_cb_cells={len(barcodes):6d}, kept(>={MIN_COUNTS} UMI)={len(bc_sub):6d}, "
            f"genes={len(gene_ids)}, nnz={mat_sub.nnz:,}",
            flush=True,
        )


if __name__ == "__main__":
    main()
