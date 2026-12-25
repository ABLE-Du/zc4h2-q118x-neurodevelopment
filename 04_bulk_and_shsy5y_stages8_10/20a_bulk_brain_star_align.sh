#!/usr/bin/env bash
set -euo pipefail

# Stage 8 Upstream: Align & quantify 9 embryonic mouse brain Bulk RNA-seq samples (N1-N4, Z1-Z5)
# using the identical GRCm39_iCre STAR index as snRNA-seq inside ZC4H2_Ubuntu24 VM.

export PATH="${HOME}/micromamba/envs/starsolo/bin:${PATH}"

BULK_DIR="${BULK_DIR:-/mnt/bulk_brain}"
ANALYSIS_DIR="${ANALYSIS_DIR:-/mnt/analysis}"
REF_BASE="${REF_BASE:-/mnt/work/ref/GRCm39_iCre_merged}"
LOCAL_WORK="${LOCAL_WORK:-/home/ubuntu/work}"
STAR_INDEX="${STAR_INDEX:-${LOCAL_WORK}/ref/star_GRCm39_iCre}"
THREADS="${THREADS:-6}"

OUT_DIR="${ANALYSIS_DIR}/results_zc4h2_deep/stage8_bulk_triangulation/upstream_embryonic_brain"
STAR_OUT_BASE="${OUT_DIR}/star_out"
LOCUS_DIR="${OUT_DIR}/locus_bams"
TMP_BASE="${LOCAL_WORK}/tmp/bulk_brain"

mkdir -p "${OUT_DIR}" "${STAR_OUT_BASE}" "${LOCUS_DIR}" "${TMP_BASE}"

# Preflight checks
for req in "${STAR_INDEX}/SA" "${STAR_INDEX}/SAindex" "${REF_BASE}/genes_iCre.gtf" "${REF_BASE}/genome_iCre.fa"; do
  if [[ ! -s "${req}" ]]; then
    echo "ERROR: Missing required reference file: ${req}" >&2
    exit 1
  fi
done

# Dynamically find Zc4h2 locus (+/- 50 kb) and iCre contig name from GTF/FAI
read -r ZC_REGION ICRE_CONTIG <<< "$(python3 - "${REF_BASE}/genes_iCre.gtf" "${STAR_INDEX}/chrName.txt" <<'PY'
import sys
gtf, chrs_f = sys.argv[1], sys.argv[2]
mn, mx, ch = None, None, None
with open(gtf, "r", encoding="utf-8") as f:
    for line in f:
        if line.startswith("#") or 'gene_name "Zc4h2"' not in line:
            continue
        p = line.rstrip("\n").split("\t")
        if len(p) >= 9 and p[2] == "gene":
            ch, mn, mx = p[0], max(1, int(p[3]) - 50000), int(p[4]) + 50000
            break
if ch is None:
    with open(gtf, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or 'gene_name "Zc4h2"' not in line:
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) >= 9:
                ch = p[0]
                s, e = int(p[3]), int(p[4])
                mn = s if mn is None else min(mn, s)
                mx = e if mx is None else max(mx, e)
    mn = max(1, mn - 50000)
    mx = mx + 50000
icre = "NONE"
with open(chrs_f, "r", encoding="utf-8") as f:
    for line in f:
        c = line.strip()
        if "icre" in c.lower() or "ay056050" in c.lower():
            icre = c
            break
print(f"{ch}:{mn}-{mx} {icre}")
PY
)"
echo "Locus slice region: ${ZC_REGION} | iCre contig: ${ICRE_CONTIG}"

SAMPLES=(N1 N2 N3 N4 Z1 Z2 Z3 Z4 Z5)

# Use NoSharedMemory (safer inside VirtualBox; Linux page cache keeps index warm across samples)

for S in "${SAMPLES[@]}"; do
  S_OUT="${STAR_OUT_BASE}/${S}"
  S_TMP="${TMP_BASE}/${S}"
  L_BAM="${LOCUS_DIR}/${S}_zc4h2_icre.bam"
  mkdir -p "${S_OUT}"

  if [[ -s "${S_OUT}/ReadsPerGene.out.tab" ]] && [[ -s "${S_OUT}/SJ.out.tab" ]] && [[ -s "${L_BAM}.bai" ]]; then
    echo "[SKIP] ${S} already aligned & sliced."
    continue
  fi

  R1="${BULK_DIR}/${S}_1.fq.gz"
  R2="${BULK_DIR}/${S}_2.fq.gz"
  if [[ ! -s "${R1}" ]] || [[ ! -s "${R2}" ]]; then
    echo "ERROR: Missing FASTQ pair for ${S}: ${R1} / ${R2}" >&2
    exit 1
  fi

  rm -rf "${S_TMP}"
  mkdir -p "${S_TMP}"
  echo "============================================================"
  echo "[STAR] ${S} start $(date -Is)"

  STAR \
    --runThreadN "${THREADS}" \
    --genomeDir "${STAR_INDEX}" \
    --genomeLoad NoSharedMemory \
    --readFilesIn "${R1}" "${R2}" \
    --readFilesCommand zcat \
    --outFileNamePrefix "${S_TMP}/" \
    --outSAMtype BAM SortedByCoordinate \
    --outSAMattributes NH HI AS nM NM MD \
    --limitBAMsortRAM 6000000000 \
    --quantMode GeneCounts \
    --outFilterType BySJout \
    --outFilterMultimapNmax 20 \
    --alignSJoverhangMin 8 \
    --alignSJDBoverhangMin 1 \
    --outFilterMismatchNmax 999 \
    --outFilterMismatchNoverReadLmax 0.04 \
    --alignIntronMin 20 \
    --alignIntronMax 1000000 \
    --alignMatesGapMax 1000000

  BAM="${S_TMP}/Aligned.sortedByCoord.out.bam"
  samtools index -@ 4 "${BAM}"

  if [[ "${ICRE_CONTIG}" != "NONE" ]]; then
    samtools view -@ 4 -b -o "${L_BAM}" "${BAM}" "${ZC_REGION}" "${ICRE_CONTIG}"
  else
    samtools view -@ 4 -b -o "${L_BAM}" "${BAM}" "${ZC_REGION}"
  fi
  samtools index "${L_BAM}"

  cp -f "${S_TMP}/ReadsPerGene.out.tab" "${S_OUT}/"
  cp -f "${S_TMP}/Log.final.out" "${S_OUT}/"
  cp -f "${S_TMP}/SJ.out.tab" "${S_OUT}/"

  # Immediately drop full GB-scale scratch BAM to preserve SSD space
  rm -rf "${S_TMP}"
  echo "[STAR] ${S} done $(date -Is)"
done

echo "All 9 STAR alignments finished."

echo "============================================================"
echo "[EXPORT] Building counts, TPM, locus/genotype QC, and merged SJ table..."

python3 - "${OUT_DIR}" "${REF_BASE}/genes_iCre.gtf" "${REF_BASE}/genome_iCre.fa" <<'PY'
import gzip
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

out_dir = Path(sys.argv[1])
gtf_path = Path(sys.argv[2])
fasta_path = Path(sys.argv[3])
star_base = out_dir / "star_out"
locus_dir = out_dir / "locus_bams"

samples = ["N1", "N2", "N3", "N4", "Z1", "Z2", "Z3", "Z4", "Z5"]

# 1. Parse GTF: gene metadata + union exonic length + Zc4h2 canonical exons/CDS
print("Parsing GTF metadata and union exon lengths...", flush=True)
gene_meta = {}
gene_exons = {}
zc_exons = {}
zc_cds = {}
zc_strand = {}

re_gid = re.compile(r'gene_id "([^"]+)"')
re_gnm = re.compile(r'gene_name "([^"]+)"')
re_bio = re.compile(r'gene_biotype "([^"]+)"')
re_tid = re.compile(r'transcript_id "([^"]+)"')

with open(gtf_path, "r", encoding="utf-8") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 9:
            continue
        chrom, _, feat, s_str, e_str, _, strand, _, attrs = p
        if feat not in ("gene", "exon", "CDS"):
            continue
        m_gid = re_gid.search(attrs)
        if not m_gid:
            continue
        gid = m_gid.group(1)
        m_gnm = re_gnm.search(attrs)
        gnm = m_gnm.group(1) if m_gnm else gid
        m_bio = re_bio.search(attrs)
        bio = m_bio.group(1) if m_bio else ""
        s, e = int(s_str), int(e_str)
        if feat == "gene":
            gene_meta[gid] = (gnm, chrom, bio, strand)
        elif feat == "exon":
            if gid not in gene_meta:
                gene_meta[gid] = (gnm, chrom, bio, strand)
            gene_exons.setdefault(gid, []).append((s, e))
            if gnm == "Zc4h2":
                m_tid = re_tid.search(attrs)
                if m_tid:
                    tid = m_tid.group(1)
                    zc_strand[tid] = strand
                    zc_exons.setdefault(tid, []).append((s, e))
        elif feat == "CDS" and gnm == "Zc4h2":
            m_tid = re_tid.search(attrs)
            if m_tid:
                tid = m_tid.group(1)
                zc_strand[tid] = strand
                zc_cds.setdefault(tid, []).append((s, e))

def union_len(intervals):
    if not intervals:
        return 1
    ivs = sorted(intervals)
    cur_s, cur_e = ivs[0]
    tot = 0
    for s, e in ivs[1:]:
        if s <= cur_e + 1:
            cur_e = max(cur_e, e)
        else:
            tot += cur_e - cur_s + 1
            cur_s, cur_e = s, e
    tot += cur_e - cur_s + 1
    return tot

exonic_len = {gid: union_len(ivs) for gid, ivs in gene_exons.items()}

# Locate Zc4h2-201 exons and Q118 (c.352C>T) genomic coordinate
zc_tx = next((t for t in sorted(zc_exons) if t.startswith("ENSMUST00000044382")), None)
if zc_tx is None and zc_exons:
    zc_tx = max(zc_cds or zc_exons, key=lambda t: sum(e - s + 1 for s, e in (zc_cds.get(t) or zc_exons[t])))
zc_chrom = next((v[1] for v in gene_meta.values() if v[0] == "Zc4h2"), "chrX")
zc_st = zc_strand.get(zc_tx, "-") if zc_tx else "-"
numbered_exons = []
q118_pos_1based = None
if zc_tx:
    exs_sorted = sorted(zc_exons[zc_tx], key=lambda x: x[0], reverse=(zc_st == "-"))
    numbered_exons = [(i + 1, s, e) for i, (s, e) in enumerate(exs_sorted)]
    cds_sorted = sorted(zc_cds.get(zc_tx, []), key=lambda x: x[0], reverse=(zc_st == "-"))
    cds_coords = []
    for s, e in cds_sorted:
        if zc_st == "-":
            cds_coords.extend(range(e, s - 1, -1))
        else:
            cds_coords.extend(range(s, e + 1))
    if len(cds_coords) >= 354:
        q118_pos_1based = cds_coords[351]  # 0-based CDS index 351 = c.352
        # Verify reference base & codon via FASTA
        fa = pysam.FastaFile(str(fasta_path))
        comp = str.maketrans("ACGTNacgtn", "TGCANtgcan")
        codon_bases = []
        for idx in (351, 352, 353):
            b = fa.fetch(zc_chrom, cds_coords[idx] - 1, cds_coords[idx]).upper()
            if zc_st == "-":
                b = b.translate(comp)
            codon_bases.append(b)
        fa.close()
        print(f"Zc4h2 canonical tx={zc_tx} ({zc_chrom}, strand={zc_st}): codon 118={''.join(codon_bases)} at {zc_chrom}:{q118_pos_1based}", flush=True)

# 2. Read ReadsPerGene.out.tab & auto-detect strandedness
col_totals = Counter()
raw_tables = {}
map_stats = {}

for s in samples:
    rpg = star_base / s / "ReadsPerGene.out.tab"
    df = pd.read_csv(rpg, sep="\t", header=None, names=["gene_id", "unstranded", "strand1", "strand2"])
    body = df[~df["gene_id"].str.startswith("N_")].set_index("gene_id")
    raw_tables[s] = body
    col_totals["unstranded"] += int(body["unstranded"].sum())
    col_totals["strand1"] += int(body["strand1"].sum())
    col_totals["strand2"] += int(body["strand2"].sum())

    # Parse Log.final.out
    lf = (star_base / s / "Log.final.out").read_text(encoding="utf-8", errors="ignore")
    st = {}
    for line in lf.splitlines():
        if "|" in line:
            k, v = [x.strip() for x in line.split("|", 1)]
            st[k] = v
    map_stats[s] = {
        "input_reads": int(st.get("Number of input reads", "0")),
        "uniquely_mapped_reads": int(st.get("Uniquely mapped reads number", "0")),
        "uniquely_mapped_pct": float(st.get("Uniquely mapped reads %", "0%").replace("%", "")),
        "multimapped_pct": float(st.get("% of reads mapped to multiple loci", "0%").replace("%", "")),
    }

s1_ratio = col_totals["strand1"] / max(col_totals["unstranded"], 1)
s2_ratio = col_totals["strand2"] / max(col_totals["unstranded"], 1)
if s2_ratio > 0.75 and s2_ratio > s1_ratio * 3:
    chosen_col = "strand2"
elif s1_ratio > 0.75 and s1_ratio > s2_ratio * 3:
    chosen_col = "strand1"
else:
    chosen_col = "unstranded"
print(f"Strandedness auto-detect: unstranded={col_totals['unstranded']}, strand1={col_totals['strand1']} ({s1_ratio:.3f}), strand2={col_totals['strand2']} ({s2_ratio:.3f}) -> CHOSEN: {chosen_col}", flush=True)

gene_ids = list(raw_tables[samples[0]].index)
counts_df = pd.DataFrame(index=gene_ids)
counts_df.index.name = "gene_id"
for s in samples:
    counts_df[s] = raw_tables[s].loc[gene_ids, chosen_col].values.astype(int)

counts_df["gene_name"] = [gene_meta.get(g, (g, "", "", ""))[0] for g in gene_ids]
counts_df["chrom"] = [gene_meta.get(g, (g, "", "", ""))[1] for g in gene_ids]
counts_df["biotype"] = [gene_meta.get(g, (g, "", "", ""))[2] for g in gene_ids]
counts_df["exonic_length"] = [exonic_len.get(g, 1) for g in gene_ids]
counts_df.to_csv(out_dir / "embryonic_brain_gene_counts.csv")

# 3. Compute TPM using union exonic length
lens_kb = np.maximum(counts_df["exonic_length"].values.astype(np.float64) / 1000.0, 0.001)
tpm_df = counts_df[["gene_name", "chrom", "biotype", "exonic_length"]].copy()
for s in samples:
    rpk = counts_df[s].values.astype(np.float64) / lens_kb
    denom = rpk.sum()
    tpm_df[s] = (rpk / denom * 1e6) if denom > 0 else 0.0
tpm_df.to_csv(out_dir / "embryonic_brain_gene_tpm.csv")

# 4. Locus & genotype QC (sex markers, iCre, Zc4h2 exon1-5/intron, c.352C>T pileup)
def get_cnt(gname, s):
    sub = counts_df[counts_df["gene_name"] == gname]
    return int(sub[s].sum()) if len(sub) > 0 else 0

qc_rows = []
for s in samples:
    bam_p = locus_dir / f"{s}_zc4h2_icre.bam"
    exon_reads = {}
    zc_span_s = min(x[1] for x in numbered_exons) if numbered_exons else 0
    zc_span_e = max(x[2] for x in numbered_exons) if numbered_exons else 0
    icre_bam_reads = 0
    intron_reads = 0
    wt_reads = 0
    mut_reads = 0
    other_reads = 0
    q118_depth = 0
    with pysam.AlignmentFile(str(bam_p), "rb") as bf:
        for ref in bf.references:
            if "icre" in ref.lower() or "ay056050" in ref.lower():
                icre_bam_reads += bf.count(ref)
        for ex_i, es, ee in numbered_exons:
            exon_reads[ex_i] = bf.count(zc_chrom, es - 1, ee)
        if numbered_exons:
            for r in bf.fetch(zc_chrom, zc_span_s - 1, zc_span_e):
                if r.is_unmapped or r.is_secondary or r.is_duplicate:
                    continue
                # Check if read overlaps strictly intronic region (no exon block overlap)
                blocks = r.get_blocks()
                hits_ex = any(max(bs + 1, es) <= min(be, ee) for bs, be in blocks for _, es, ee in numbered_exons)
                if not hits_ex:
                    intron_reads += 1
        if q118_pos_1based is not None:
            for col in bf.pileup(zc_chrom, q118_pos_1based - 1, q118_pos_1based, truncate=True, stepper="nofilter", max_depth=100000, min_base_quality=20):
                for pr in col.pileups:
                    if pr.is_del or pr.is_refskip or pr.query_position is None:
                        continue
                    base = pr.alignment.query_sequence[pr.query_position].upper()
                    q118_depth += 1
                    # Genomic minus strand: WT C->G, Mut T->A; plus strand: WT C, Mut T
                    wt_b = "G" if zc_st == "-" else "C"
                    mut_b = "A" if zc_st == "-" else "T"
                    if base == wt_b:
                        wt_reads += 1
                    elif base == mut_b:
                        mut_reads += 1
                    else:
                        other_reads += 1

    vaf = (mut_reads / q118_depth * 100.0) if q118_depth > 0 else np.nan
    xist = get_cnt("Xist", s)
    tsix = get_cnt("Tsix", s)
    ddx3y = get_cnt("Ddx3y", s)
    eif2s3y = get_cnt("Eif2s3y", s)
    uty = get_cnt("Uty", s)
    kdm5d = get_cnt("Kdm5d", s)
    y_sum = ddx3y + eif2s3y + uty + kdm5d
    icre_cnt = get_cnt("iCre", s)
    zc_cnt = get_cnt("Zc4h2", s)
    rnf_cnt = get_cnt("Rnf220", s)
    inferred_sex = "F" if (xist > 500 and y_sum < 100) else ("M" if y_sum > 200 else "Ambiguous")
    if q118_depth >= 5:
        if vaf >= 80:
            inf_gt = "Mut_Hemi_M" if inferred_sex == "M" else "Mut_HighVAF"
        elif vaf >= 15:
            inf_gt = "Mut_Hete_F" if inferred_sex == "F" else "Mut_Mosaic"
        else:
            inf_gt = "WT"
    else:
        inf_gt = "LowDepth"

    row = {
        "sample_id": s,
        "group_prefix": "WT_N" if s.startswith("N") else "Mut_Z",
        "strandedness_col": chosen_col,
        "strand1_ratio": round(s1_ratio, 4),
        "strand2_ratio": round(s2_ratio, 4),
        **map_stats[s],
        "total_gene_counts": int(counts_df[s].sum()),
        "Zc4h2_counts": zc_cnt,
        "Zc4h2_tpm": round(float(tpm_df.loc[counts_df["gene_name"] == "Zc4h2", s].sum()), 3),
        "Rnf220_counts": rnf_cnt,
        "Rnf220_tpm": round(float(tpm_df.loc[counts_df["gene_name"] == "Rnf220", s].sum()), 3),
        "iCre_gene_counts": icre_cnt,
        "iCre_bam_reads": icre_bam_reads,
        "Xist_counts": xist,
        "Tsix_counts": tsix,
        "Ddx3y_counts": ddx3y,
        "Eif2s3y_counts": eif2s3y,
        "Uty_counts": uty,
        "Kdm5d_counts": kdm5d,
        "Y_marker_sum": y_sum,
        "inferred_sex": inferred_sex,
        "q118x_coord": f"{zc_chrom}:{q118_pos_1based}" if q118_pos_1based else "",
        "q118x_depth": q118_depth,
        "q118x_wt_reads": wt_reads,
        "q118x_mut_reads": mut_reads,
        "q118x_other_reads": other_reads,
        "q118x_vaf_pct": round(vaf, 2) if np.isfinite(vaf) else np.nan,
        "inferred_genotype": inf_gt,
        "Zc4h2_intron_only_reads": intron_reads,
    }
    for ex_i in range(1, 6):
        row[f"Zc4h2_exon{ex_i}_reads"] = exon_reads.get(ex_i, 0)
    qc_rows.append(row)

qc_df = pd.DataFrame(qc_rows)
qc_df.to_csv(out_dir / "embryonic_brain_locus_genotype_qc.csv", index=False)
print(qc_df[["sample_id", "uniquely_mapped_pct", "Zc4h2_counts", "Zc4h2_tpm", "iCre_gene_counts", "Xist_counts", "Y_marker_sum", "inferred_sex", "q118x_depth", "q118x_wt_reads", "q118x_mut_reads", "q118x_vaf_pct", "inferred_genotype"]].to_string(index=False), flush=True)

# 5. Merge genome-wide SJ.out.tab unique junction reads across all 9 samples
print("Merging SJ.out.tab unique junction counts...", flush=True)
sj_dict = {}
for s in samples:
    sjp = star_base / s / "SJ.out.tab"
    sdf = pd.read_csv(sjp, sep="\t", header=None,
                      names=["chrom", "start", "end", "strand", "motif", "annotated", "uniq", "multi", "overhang"])
    sdf = sdf[(sdf["uniq"] >= 3) & (sdf["chrom"].astype(str).str.startswith("chr"))]
    for r in sdf.itertuples(index=False):
        key = (str(r.chrom), int(r.start), int(r.end), int(r.strand), int(r.annotated))
        if key not in sj_dict:
            sj_dict[key] = [0] * len(samples)
        sj_dict[key][samples.index(s)] += int(r.uniq)

# Keep junctions with >= 10 total unique reads across cohort
sj_rows = []
for (ch, st, en, strd, ann), vals in sj_dict.items():
    if sum(vals) >= 10:
        sj_rows.append([ch, st, en, strd, ann] + vals)
sj_df = pd.DataFrame(sj_rows, columns=["chrom", "start", "end", "strand", "annotated"] + samples)
sj_df.sort_values(["chrom", "start", "end"], inplace=True)
sj_df.to_csv(out_dir / "embryonic_brain_sj_merged.tsv.gz", sep="\t", index=False, compression="gzip")
print(f"Saved embryonic_brain_sj_merged.tsv.gz: {len(sj_df):,} junctions", flush=True)
PY

echo "DONE Stage 8 Embryonic Brain STAR alignment & export at $(date -Is)"
