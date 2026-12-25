"""Stage-1 Locus & Genotype Verification from STARsolo sliced BAMs & GeneFull matrices.

Checks across all 7 samples:
1. Sex verification via Xist/Tsix vs Y-chromosome markers (Ddx3y, Eif2s3y, Uty, Kdm5d)
2. iCre expression (total UMI & positive cell fraction) to verify Cre+/- vs Cre-/-
3. Zc4h2 exon 1-5, intron 1-4, and 3'-UTR read depth profile (wt/y vs fl/y vs hemi vs hete)
4. Dynamic GTF+FASTA lookup of Zc4h2 Exon 3 c.352C>T (p.Q118X) coordinate and BAM pileup
"""

import argparse
import gzip
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pysam
import scipy.io


def load_filtered_mtx(filt_dir: Path) -> tuple[list[str], list[str], scipy.sparse.csc_matrix]:
    def open_gz(p: Path):
        return gzip.open(p, "rt") if p.suffix == ".gz" else open(p, "rt")

    ft = filt_dir / "features.tsv.gz" if (filt_dir / "features.tsv.gz").exists() else filt_dir / "features.tsv"
    bc = filt_dir / "barcodes.tsv.gz" if (filt_dir / "barcodes.tsv.gz").exists() else filt_dir / "barcodes.tsv"
    mx = filt_dir / "matrix.mtx.gz" if (filt_dir / "matrix.mtx.gz").exists() else filt_dir / "matrix.mtx"

    with open_gz(ft) as f:
        genes = [line.rstrip("\n").split("\t")[1] for line in f]
    with open_gz(bc) as f:
        barcodes = [line.strip() for line in f if line.strip()]
    mat = scipy.io.mmread(mx).tocsr()
    return genes, barcodes, mat


def find_zc4h2_structure_and_q118x(gtf_path: Path, fasta_path: Path) -> tuple[list[tuple[int, int, int]], int | None, str]:
    """Parse Zc4h2-201 (ENSMUST00000044382) exons/CDS from GTF and locate Q118 (CAA) codon genomic position."""
    tx_exons: dict[str, list[tuple[int, int]]] = {}
    tx_cds: dict[str, list[tuple[int, int]]] = {}
    tx_strand: dict[str, str] = {}

    with open(gtf_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or "Zc4h2" not in line:
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, _, feat, start, end, _, strand, _, attrs = parts
            if 'gene_name "Zc4h2"' not in attrs:
                continue
            if feat not in ("exon", "CDS"):
                continue
            tid = None
            for kv in attrs.split(";"):
                kv = kv.strip()
                if kv.startswith("transcript_id"):
                    tid = kv.split('"')[1]
                    break
            if not tid:
                continue
            tx_strand[tid] = strand
            if feat == "exon":
                tx_exons.setdefault(tid, []).append((int(start), int(end)))
            else:
                tx_cds.setdefault(tid, []).append((int(start), int(end)))

    if not tx_exons:
        return [], None, "-"

    # Strictly prefer canonical Zc4h2-201 (ENSMUST00000044382); fallback to longest CDS transcript
    target_tx = next((tid for tid in sorted(tx_exons) if tid.startswith("ENSMUST00000044382")), None)
    if target_tx is None:
        target_tx = max(tx_cds or tx_exons, key=lambda t: sum(e - s + 1 for s, e in (tx_cds.get(t) or tx_exons[t])))

    strand = tx_strand[target_tx]
    exons = tx_exons[target_tx]
    cds_blocks = tx_cds.get(target_tx, [])
    print(f"Selected transcript {target_tx}: {len(exons)} exons, {len(cds_blocks)} CDS blocks (strand {strand})")

    # Sort 5'->3' along transcript
    exons_sorted = sorted(exons, key=lambda x: x[0], reverse=(strand == "-"))
    numbered_exons = [(idx + 1, s, e) for idx, (s, e) in enumerate(exons_sorted)]

    # Locate codon 118 (CAA -> TAA) in CDS (c.352C>T is 0-based CDS index 351)
    q118_pos_1based = None
    if cds_blocks and fasta_path.exists():
        cds_sorted = sorted(cds_blocks, key=lambda x: x[0], reverse=(strand == "-"))
        fa = pysam.FastaFile(str(fasta_path))
        cds_coords = []
        for s, e in cds_sorted:
            if strand == "-":
                cds_coords.extend(range(e, s - 1, -1))
            else:
                cds_coords.extend(range(s, e + 1))
        if len(cds_coords) >= 354:
            # 0-based CDS pos 351 = 1st base of codon 118 (C->T on sense; G->A on genomic + strand if minus strand)
            pos_list = cds_coords[351:354]
            bases = []
            comp = str.maketrans("ACGT", "TGCA")
            for gp in pos_list:
                b = fa.fetch("chrX", gp - 1, gp).upper()
                if strand == "-":
                    b = b.translate(comp)
                bases.append(b)
            codon = "".join(bases)
            print(f"Located Zc4h2 codon 118 ({codon}) at genomic chrX:{pos_list[0]} (strand {strand})")
            if codon == "CAA":
                q118_pos_1based = pos_list[0]
        fa.close()

    return numbered_exons, q118_pos_1based, strand


def pileup_position(bam_path: Path, chrom: str, pos_1based: int) -> dict[str, int]:
    counts = Counter()
    with pysam.AlignmentFile(str(bam_path), "rb") as bam:
        for col in bam.pileup(chrom, pos_1based - 1, pos_1based, truncate=True, max_depth=100000):
            if col.reference_pos == pos_1based - 1:
                for pr in col.pileups:
                    if not pr.is_del and not pr.is_refskip and pr.query_position is not None:
                        base = pr.alignment.query_sequence[pr.query_position].upper()
                        counts[base] += 1
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-sheet", default="/mnt/f/ZC4H2项目/analysis/metadata/sample_sheet.csv")
    parser.add_argument("--upstream-dir", default="/mnt/d/ZC4H2_Analysis/upstream")
    parser.add_argument("--gtf", default="/mnt/d/ZC4H2_Analysis/ref/GRCm39_iCre_merged/genes_iCre.gtf")
    parser.add_argument("--fasta", default="/mnt/d/ZC4H2_Analysis/ref/GRCm39_iCre_merged/genome_iCre.fa")
    parser.add_argument("--out-dir", default="/mnt/f/ZC4H2项目/analysis/results/qc")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = pd.read_csv(args.sample_sheet)
    exons, q118_pos, strand = find_zc4h2_structure_and_q118x(Path(args.gtf), Path(args.fasta))

    target_genes = ["Zc4h2", "iCre", "Xist", "Tsix", "Ddx3y", "Eif2s3y", "Uty", "Kdm5d"]
    qc_rows = []
    cov_profiles = {}

    for _, rec in samples.iterrows():
        sid = rec["sample_id"]
        filt_dir = Path(args.upstream_dir) / sid / "Solo.out" / "GeneFull" / "filtered"
        slice_bam = Path(args.upstream_dir) / sid / f"{sid}_zc4h2_icre.bam"
        if not filt_dir.exists() or not slice_bam.exists():
            print(f"[WARN] Missing outputs for {sid}, skipping.")
            continue

        genes, barcodes, mat = load_filtered_mtx(filt_dir)
        gene_to_idx = {g: i for i, g in enumerate(genes)}
        n_cells = len(barcodes)

        row = {
            "sample_id": sid,
            "group_clean": rec["group_clean"],
            "genotype": rec["genotype"],
            "annotated_sex": rec["sex"],
            "annotated_cre": rec["cre_status"],
            "n_cells_filtered": n_cells,
        }
        for g in target_genes:
            if g in gene_to_idx:
                vec = mat[gene_to_idx[g], :].toarray().ravel()
                row[f"{g}_total_umi"] = int(vec.sum())
                row[f"{g}_pct_cells"] = round(100.0 * np.sum(vec > 0) / max(n_cells, 1), 2)
            else:
                row[f"{g}_total_umi"] = 0
                row[f"{g}_pct_cells"] = 0.0

        # Inferred checks
        y_sum = sum(row[f"{g}_total_umi"] for g in ["Ddx3y", "Eif2s3y", "Uty", "Kdm5d"])
        row["inferred_sex"] = "F" if (row["Xist_total_umi"] > y_sum and y_sum < 100) else "M"
        row["inferred_cre"] = "Pos" if row["iCre_total_umi"] > 50 else "Neg"

        # BAM exon coverage & c.352C>T pileup
        with pysam.AlignmentFile(str(slice_bam), "rb") as bam:
            for ex_num, es, ee in exons:
                row[f"Zc4h2_exon{ex_num}_reads"] = bam.count("chrX", es - 1, ee)
            if exons:
                g_min = min(s for _, s, _ in exons)
                g_max = max(e for _, _, e in exons)
                bins = np.linspace(g_min, g_max, 101, dtype=int)
                cov = [bam.count("chrX", int(bins[i]), int(bins[i + 1])) for i in range(100)]
                cov_profiles[sid] = cov

        if q118_pos is not None:
            pu = pileup_position(slice_bam, "chrX", q118_pos)
            tot = sum(pu.values())
            # Sense c.352C>T corresponds to genomic G>A on minus strand (or C>T on plus strand)
            wt_base = "G" if strand == "-" else "C"
            mut_base = "A" if strand == "-" else "T"
            row["q118x_depth"] = tot
            row["q118x_wt_reads"] = pu.get(wt_base, 0)
            row["q118x_mut_reads"] = pu.get(mut_base, 0)
            row["q118x_vaf_pct"] = round(100.0 * row["q118x_mut_reads"] / tot, 2) if tot > 0 else 0.0

        qc_rows.append(row)

    out_df = pd.DataFrame(qc_rows)
    out_csv = out_dir / "01_locus_genotype_qc.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved Locus & Genotype QC table: {out_csv}")
    print(out_df[["sample_id", "annotated_sex", "inferred_sex", "annotated_cre", "inferred_cre", "Zc4h2_total_umi", "iCre_total_umi"]].to_string(index=False))

    if cov_profiles:
        fig, ax = plt.subplots(figsize=(10, 4.5), dpi=200)
        for sid, cov in cov_profiles.items():
            norm_cov = np.array(cov, dtype=float) / max(np.sum(cov), 1) * 100.0
            ax.plot(np.arange(1, 101), norm_cov, lw=1.6, label=sid)
        ax.set_title("Normalized Read Coverage Across Zc4h2 Genomic Locus (chrX)", fontweight="bold")
        ax.set_xlabel("Genomic Bin (5'->3' along chrX coordinates)")
        ax.set_ylabel("% of Locus Reads")
        ax.legend(fontsize=8, ncol=2, frameon=False)
        ax.grid(ls=":", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_dir / "01_zc4h2_locus_coverage.pdf")
        fig.savefig(out_dir / "01_zc4h2_locus_coverage.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
