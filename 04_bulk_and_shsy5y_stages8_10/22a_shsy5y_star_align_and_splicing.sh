#!/usr/bin/env bash
set -euo pipefail

# Stage 10 Upstream: Align & quantify 15 PE150 SH-SY5Y RNA-seq samples
#   Batch 1 (12 samples, contract X101SC26043726-Z01-J001): SH_1..3, KO_WT_1..3, KO_352_1..3, KO_362_1..3
#   Batch 2 (3 samples,  library SRAS260022616..618):     SHKO_1..3
# Outputs: /mnt/analysis/results_zc4h2_deep/stage10_shsy5y_rescue/upstream_shsy5y/
#   - star_out/<sample>/{ReadsPerGene.out.tab, Log.final.out, SJ.out.tab}
#   - locus_bams/<sample>_zc4h2.bam (+ .bai)
#   - rmats_out/<contrast>/*.MATS.JC.txt (if rmats.py available)
#   - shsy5y_raw_counts.csv, shsy5y_tpm.csv, shsy5y_star_mapping_qc.csv,
#     shsy5y_merged_sj_counts.csv, shsy5y_zc4h2_bam_verification.csv

export PATH="${HOME}/micromamba/envs/starsolo/bin:${PATH}"

SHSY5Y_DIR="${SHSY5Y_DIR:-/mnt/shsy5y}"
ANALYSIS_DIR="${ANALYSIS_DIR:-/mnt/analysis}"
REF_DIR="${REF_DIR:-/home/ubuntu/work/ref/GRCh38_2024A}"
FA="${REF_DIR}/fasta/genome.fa"
GTF="${REF_DIR}/genes/genes.gtf"
STAR_INDEX="${STAR_INDEX:-/home/ubuntu/work/ref/GRCh38_2024A/star}"
THREADS="${THREADS:-4}"
if [[ -x "${HOME}/micromamba/envs/star273/bin/STAR" ]]; then
  STAR_BIN="${HOME}/micromamba/envs/star273/bin/STAR"
else
  STAR_BIN="${HOME}/micromamba/envs/starsolo/bin/STAR"
fi
echo "[INFO] Using STAR_BIN=${STAR_BIN} | STAR_INDEX=${STAR_INDEX} | THREADS=${THREADS}"

OUT_DIR="${ANALYSIS_DIR}/results_zc4h2_deep/stage10_shsy5y_rescue/upstream_shsy5y"
STAR_OUT_BASE="${OUT_DIR}/star_out"
LOCUS_DIR="${OUT_DIR}/locus_bams"
RMATS_OUT="${OUT_DIR}/rmats_out"
TMP_BAMS="${HOME}/work/tmp_shsy5y_bams"

mkdir -p "${OUT_DIR}" "${STAR_OUT_BASE}" "${LOCUS_DIR}" "${RMATS_OUT}" "${TMP_BAMS}"

# Preflight
for req in "${STAR_INDEX}/SA" "${STAR_INDEX}/SAindex" "${FA}" "${GTF}"; do
  if [[ ! -s "${req}" ]]; then
    echo "ERROR: Missing required reference file: ${req}" >&2
    exit 1
  fi
done

# Dynamically locate human ZC4H2 locus (+/- 50 kb)
ZC_REGION="$(python3 - "${GTF}" <<'PY'
import sys
gtf = sys.argv[1]
ch, mn, mx = None, None, None
with open(gtf, "r", encoding="utf-8") as f:
    for line in f:
        if line.startswith("#") or 'gene_name "ZC4H2"' not in line:
            continue
        p = line.rstrip("\n").split("\t")
        if len(p) >= 9 and p[2] == "gene":
            ch, mn, mx = p[0], max(1, int(p[3]) - 50000), int(p[4]) + 50000
            break
if ch is None:
    raise RuntimeError("Could not locate ZC4H2 in GTF")
print(f"{ch}:{mn}-{mx}")
PY
)"
echo "Human ZC4H2 locus slice region: ${ZC_REGION}"

SAMPLES=(SH_1 SH_2 SH_3 SHKO_1 SHKO_2 SHKO_3 KO_WT_1 KO_WT_2 KO_WT_3 KO_352_1 KO_352_2 KO_352_3 KO_362_1 KO_362_2 KO_362_3)

HAS_RMATS=0
RMATS_BIN=""
if command -v rmats.py >/dev/null 2>&1; then
  HAS_RMATS=1; RMATS_BIN="$(command -v rmats.py)"
elif [[ -x "${HOME}/micromamba/envs/rmats_env/bin/rmats.py" ]]; then
  HAS_RMATS=1; RMATS_BIN="${HOME}/micromamba/envs/rmats_env/bin/rmats.py"
fi
if [[ "${HAS_RMATS}" -eq 1 ]]; then
  echo "[INFO] rmats.py detected: ${RMATS_BIN} -> will keep full BAMs until rMATS finishes."
else
  echo "[INFO] rmats.py NOT available -> will delete full BAMs per-sample immediately after locus slicing."
fi

for S in "${SAMPLES[@]}"; do
  S_OUT="${STAR_OUT_BASE}/${S}"
  L_BAM="${LOCUS_DIR}/${S}_zc4h2.bam"
  FULL_BAM="${TMP_BAMS}/${S}.Aligned.sortedByCoord.out.bam"
  S_TMP="${HOME}/work/tmp_star_${S}"
  mkdir -p "${S_OUT}"

  NEED_ALIGN=0
  if [[ ! -s "${S_OUT}/ReadsPerGene.out.tab" ]] || [[ ! -s "${S_OUT}/SJ.out.tab" ]] || [[ ! -s "${L_BAM}.bai" ]]; then
    NEED_ALIGN=1
  fi
  if [[ "${HAS_RMATS}" -eq 1 ]] && [[ ! -s "${FULL_BAM}" ]] && [[ ! -s "${RMATS_OUT}/DONE.flag" ]]; then
    NEED_ALIGN=1
  fi

  if [[ "${NEED_ALIGN}" -eq 0 ]]; then
    echo "[SKIP] ${S} already aligned & sliced."
    continue
  fi

  R1="${SHSY5Y_DIR}/${S}_1.fq.gz"
  R2="${SHSY5Y_DIR}/${S}_2.fq.gz"
  if [[ ! -s "${R1}" ]] || [[ ! -s "${R2}" ]]; then
    echo "ERROR: Missing FASTQ pair for ${S}: ${R1} / ${R2}" >&2
    exit 1
  fi

  rm -rf "${S_TMP}"
  mkdir -p "${S_TMP}"
  echo "============================================================"
  echo "[STAR] ${S} start $(date -Is)"

  "${STAR_BIN}" \
    --runThreadN "${THREADS}" \
    --genomeDir "${STAR_INDEX}" \
    --genomeLoad NoSharedMemory \
    --readFilesIn "${R1}" "${R2}" \
    --readFilesCommand zcat \
    --outFileNamePrefix "${S_TMP}/" \
    --outSAMtype BAM SortedByCoordinate \
    --outSAMattributes NH HI AS nM NM MD \
    --limitBAMsortRAM 4000000000 \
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
  samtools view -@ 4 -b -o "${L_BAM}" "${BAM}" "${ZC_REGION}"
  samtools index "${L_BAM}"

  cp -f "${S_TMP}/ReadsPerGene.out.tab" "${S_OUT}/"
  cp -f "${S_TMP}/Log.final.out" "${S_OUT}/"
  cp -f "${S_TMP}/SJ.out.tab" "${S_OUT}/"

  if [[ "${HAS_RMATS}" -eq 1 ]] && [[ ! -s "${RMATS_OUT}/DONE.flag" ]]; then
    mv -f "${BAM}" "${FULL_BAM}"
    mv -f "${BAM}.bai" "${FULL_BAM}.bai"
  fi
  rm -rf "${S_TMP}"
  echo "[STAR] ${S} done $(date -Is)"
done

echo "All 15 STAR alignments finished."

# Optional rMATS-turbo transcriptome-wide differential splicing
if [[ "${HAS_RMATS}" -eq 1 ]] && [[ ! -s "${RMATS_OUT}/DONE.flag" ]]; then
  echo "============================================================"
  echo "[rMATS] Running rMATS-turbo on 3 key contrasts..."
  make_bfile() {
    local out_f="$1"; shift
    local arr=()
    for s in "$@"; do arr+=("${TMP_BAMS}/${s}.Aligned.sortedByCoord.out.bam"); done
    (IFS=,; echo "${arr[*]}") > "${out_f}"
  }
  mkdir -p "${RMATS_OUT}/lists"
  make_bfile "${RMATS_OUT}/lists/KO_WT.txt" KO_WT_1 KO_WT_2 KO_WT_3
  make_bfile "${RMATS_OUT}/lists/KO_352.txt" KO_352_1 KO_352_2 KO_352_3
  make_bfile "${RMATS_OUT}/lists/KO_362.txt" KO_362_1 KO_362_2 KO_362_3
  make_bfile "${RMATS_OUT}/lists/SH.txt" SH_1 SH_2 SH_3
  make_bfile "${RMATS_OUT}/lists/SHKO.txt" SHKO_1 SHKO_2 SHKO_3

  run_rmats_pair() {
    local cname="$1" b1="$2" b2="$3"
    local od="${RMATS_OUT}/${cname}"
    local td="${HOME}/work/tmp_rmats_${cname}"
    if [[ -s "${od}/summary.txt" ]]; then
      echo "[SKIP rMATS] ${cname}"
      return 0
    fi
    rm -rf "${td}"; mkdir -p "${od}" "${td}"
    echo "[rMATS] ${cname} start $(date -Is)"
    if [[ "${RMATS_BIN}" == *"rmats_env"* ]]; then
      "${HOME}/micromamba/envs/rmats_env/bin/python" "${RMATS_BIN}" \
        --b1 "${b1}" --b2 "${b2}" \
        --gtf "${GTF}" -t paired --readLength 150 --variable-read-length \
        --nthread "${THREADS}" --tstat "${THREADS}" \
        --od "${od}" --tmp "${td}"
    else
      "${RMATS_BIN}" \
        --b1 "${b1}" --b2 "${b2}" \
        --gtf "${GTF}" -t paired --readLength 150 --variable-read-length \
        --nthread "${THREADS}" --tstat "${THREADS}" \
        --od "${od}" --tmp "${td}"
    fi
    rm -rf "${td}"
    echo "[rMATS] ${cname} done $(date -Is)"
  }

  run_rmats_pair "KO_352_vs_KO_WT" "${RMATS_OUT}/lists/KO_352.txt" "${RMATS_OUT}/lists/KO_WT.txt"
  run_rmats_pair "KO_362_vs_KO_WT" "${RMATS_OUT}/lists/KO_362.txt" "${RMATS_OUT}/lists/KO_WT.txt"
  run_rmats_pair "SHKO_vs_SH_CrossBatch" "${RMATS_OUT}/lists/SHKO.txt" "${RMATS_OUT}/lists/SH.txt"
  date -Is > "${RMATS_OUT}/DONE.flag"
fi

# Always reclaim temporary full GB-scale BAMs immediately
echo "[CLEANUP] Removing temporary full BAMs in ${TMP_BAMS}..."
rm -rf "${TMP_BAMS}"

echo "============================================================"
echo "[EXPORT] Building counts, TPM, merged SJ, and ZC4H2 BAM read-level verification..."

python3 - "${OUT_DIR}" "${GTF}" "${FA}" <<'PY'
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

samples = [
    "SH_1", "SH_2", "SH_3",
    "SHKO_1", "SHKO_2", "SHKO_3",
    "KO_WT_1", "KO_WT_2", "KO_WT_3",
    "KO_352_1", "KO_352_2", "KO_352_3",
    "KO_362_1", "KO_362_2", "KO_362_3",
]

# 1. Parse GTF: gene metadata, union exonic length, human ZC4H2 canonical exons/CDS
print("Parsing human GTF metadata and union exon lengths...", flush=True)
gene_meta = {}
gene_exons = {}
zc_exons = {}
zc_cds = {}
zc_strand = {}

re_gid = re.compile(r'gene_id "([^"]+)"')
re_gnm = re.compile(r'gene_name "([^"]+)"')
re_bio = re.compile(r'gene_type "([^"]+)"|gene_biotype "([^"]+)"')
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
        bio = (m_bio.group(1) or m_bio.group(2)) if m_bio else ""
        s, e = int(s_str), int(e_str)
        if feat == "gene":
            gene_meta[gid] = (gnm, chrom, bio, strand)
        elif feat == "exon":
            if gid not in gene_meta:
                gene_meta[gid] = (gnm, chrom, bio, strand)
            gene_exons.setdefault(gid, []).append((s, e))
            if gnm == "ZC4H2":
                m_tid = re_tid.search(attrs)
                if m_tid:
                    tid = m_tid.group(1)
                    zc_strand[tid] = strand
                    zc_exons.setdefault(tid, []).append((s, e))
        elif feat == "CDS" and gnm == "ZC4H2":
            m_tid = re_tid.search(attrs)
            if m_tid:
                tid = m_tid.group(1)
                zc_strand[tid] = strand
                zc_cds.setdefault(tid, []).append((s, e))

def union_len(ivs):
    if not ivs:
        return 1
    ivs = sorted(ivs)
    cs, ce = ivs[0]
    tot = 0
    for s, e in ivs[1:]:
        if s <= ce + 1:
            ce = max(ce, e)
        else:
            tot += ce - cs + 1
            cs, ce = s, e
    tot += ce - cs + 1
    return tot

exonic_len = {gid: union_len(ivs) for gid, ivs in gene_exons.items()}

# Canonical human ZC4H2 transcript (ENST00000337990 preferred, else longest CDS)
zc_tx = next((t for t in sorted(zc_cds) if t.startswith("ENST00000337990")), None)
if zc_tx is None and zc_cds:
    zc_tx = max(zc_cds, key=lambda t: sum(e - s + 1 for s, e in zc_cds[t]))
zc_chrom = next((v[1] for v in gene_meta.values() if v[0] == "ZC4H2"), "chrX")
zc_st = zc_strand[zc_tx]
exs_sorted = sorted(zc_exons[zc_tx], key=lambda x: x[0], reverse=(zc_st == "-"))
numbered_exons = [(i + 1, s, e) for i, (s, e) in enumerate(exs_sorted)]
cds_sorted = sorted(zc_cds[zc_tx], key=lambda x: x[0], reverse=(zc_st == "-"))
cds_coords = []
for s, e in cds_sorted:
    if zc_st == "-":
        cds_coords.extend(range(e, s - 1, -1))
    else:
        cds_coords.extend(range(s, e + 1))

fa = pysam.FastaFile(str(fasta_path))
comp = str.maketrans("ACGTNacgtn", "TGCANtgcan")
def coding_base(pos1):
    b = fa.fetch(zc_chrom, pos1 - 1, pos1).upper()
    return b.translate(comp) if zc_st == "-" else b

# CDS indices (0-based): c.352 = index 351; c.362 = index 361
pos_352 = cds_coords[351]
pos_362 = cds_coords[361]
codon_118 = "".join(coding_base(cds_coords[i]) for i in (351, 352, 353))
codon_121 = "".join(coding_base(cds_coords[i]) for i in (360, 361, 362))
print(f"Human ZC4H2 tx={zc_tx} ({zc_chrom}, strand={zc_st}, CDS={len(cds_coords)} nt):", flush=True)
print(f"  c.352 (codon 118={codon_118}) at {zc_chrom}:{pos_352} (coding ref={coding_base(pos_352)}, fwd ref={fa.fetch(zc_chrom, pos_352-1, pos_352).upper()})", flush=True)
print(f"  c.362 (codon 121={codon_121}) at {zc_chrom}:{pos_362} (coding ref={coding_base(pos_362)}, fwd ref={fa.fetch(zc_chrom, pos_362-1, pos_362).upper()})", flush=True)
print(f"  Exons: {numbered_exons}", flush=True)

# 2. Strandedness & raw counts + QC
col_totals = Counter()
raw_tables = {}
qc_rows = []
for s in samples:
    rpg = star_base / s / "ReadsPerGene.out.tab"
    df = pd.read_csv(rpg, sep="\t", header=None, names=["gene_id", "unstranded", "strand1", "strand2"])
    body = df[~df["gene_id"].str.startswith("N_")].set_index("gene_id")
    raw_tables[s] = body
    col_totals["unstranded"] += int(body["unstranded"].sum())
    col_totals["strand1"] += int(body["strand1"].sum())
    col_totals["strand2"] += int(body["strand2"].sum())

    lf = (star_base / s / "Log.final.out").read_text(encoding="utf-8", errors="ignore")
    st = {}
    for line in lf.splitlines():
        if "|" in line:
            k, v = [x.strip() for x in line.split("|", 1)]
            st[k] = v
    qc_rows.append({
        "sample_id": s,
        "input_reads": int(st.get("Number of input reads", "0")),
        "uniquely_mapped_reads": int(st.get("Uniquely mapped reads number", "0")),
        "uniquely_mapped_pct": float(st.get("Uniquely mapped reads %", "0%").replace("%", "")),
        "multimapped_pct": float(st.get("% of reads mapped to multiple loci", "0%").replace("%", "")),
        "unmapped_too_short_pct": float(st.get("% of reads unmapped: too short", "0%").replace("%", "")),
    })

s1_ratio = col_totals["strand1"] / max(col_totals["unstranded"], 1)
s2_ratio = col_totals["strand2"] / max(col_totals["unstranded"], 1)
if s2_ratio > 0.75 and s2_ratio > s1_ratio * 3:
    chosen_col = "strand2"
elif s1_ratio > 0.75 and s1_ratio > s2_ratio * 3:
    chosen_col = "strand1"
else:
    chosen_col = "unstranded"
print(f"Strandedness: unstranded={col_totals['unstranded']}, s1={s1_ratio:.3f}, s2={s2_ratio:.3f} -> CHOSEN: {chosen_col}", flush=True)
for r in qc_rows:
    r["chosen_count_col"] = chosen_col
pd.DataFrame(qc_rows).to_csv(out_dir / "shsy5y_star_mapping_qc.csv", index=False)

gene_ids = list(raw_tables[samples[0]].index)
counts_df = pd.DataFrame({s: raw_tables[s][chosen_col].reindex(gene_ids).fillna(0).astype(np.int64) for s in samples}, index=gene_ids)
counts_df.insert(0, "biotype", [gene_meta.get(g, ("", "", "", ""))[2] for g in gene_ids])
counts_df.insert(0, "chrom", [gene_meta.get(g, ("", "", "", ""))[1] for g in gene_ids])
counts_df.insert(0, "gene_name", [gene_meta.get(g, (g, "", "", ""))[0] for g in gene_ids])
counts_df.index.name = "gene_id"
counts_df.to_csv(out_dir / "shsy5y_raw_counts.csv")

# TPM (using union exonic length)
lengths_kb = np.array([exonic_len.get(g, 1000) / 1000.0 for g in gene_ids], dtype=np.float64)
tpm_df = pd.DataFrame(index=gene_ids)
tpm_df["gene_name"] = counts_df["gene_name"].values
tpm_df["chrom"] = counts_df["chrom"].values
tpm_df["biotype"] = counts_df["biotype"].values
for s in samples:
    rpk = counts_df[s].values.astype(np.float64) / lengths_kb
    denom = rpk.sum()
    tpm_df[s] = (rpk / denom * 1e6) if denom > 0 else 0.0
tpm_df.index.name = "gene_id"
tpm_df.to_csv(out_dir / "shsy5y_tpm.csv")

# 3. Merge SJ.out.tab across all 15 samples (keep junctions with >= 5 total unique reads across dataset)
sj_dict = {}
for s in samples:
    sj = pd.read_csv(
        star_base / s / "SJ.out.tab", sep="\t", header=None,
        names=["chrom", "start", "end", "strand", "motif", "annotated", "uniq_reads", "multi_reads", "max_overhang"]
    )
    sj = sj[sj["uniq_reads"] >= 1]
    for tup in sj.itertuples(index=False):
        k = (tup.chrom, int(tup.start), int(tup.end), int(tup.strand), int(tup.annotated))
        d = sj_dict.setdefault(k, {})
        d[s] = d.get(s, 0) + int(tup.uniq_reads)

sj_rows = []
for (ch, st, en, strd, ann), d in sj_dict.items():
    tot = sum(d.values())
    if tot >= 5:
        row = {"chrom": ch, "start": st, "end": en, "strand": strd, "annotated": ann, "total_uniq": tot}
        for s in samples:
            row[s] = d.get(s, 0)
        sj_rows.append(row)
pd.DataFrame(sj_rows).to_csv(out_dir / "shsy5y_merged_sj_counts.csv", index=False)
print(f"Merged SJ table exported: {len(sj_rows)} junctions (total_uniq >= 5)", flush=True)

# 4. ZC4H2 BAM read-level allele verification
#    Scan exon 2 for CRISPR +T insertion (peak insertion site in SHKO samples), plus c.352C>T, c.362delC, and I/E5 ratio!
ex2 = next((e for e in numbered_exons if e[0] == 2), None)
ex4 = next((e for e in numbered_exons if e[0] == 4), None)
ex5 = next((e for e in numbered_exons if e[0] == 5), None)
# Intron 4 region (between exon 4 and exon 5)
if ex4 and ex5:
    i4_s = min(ex4[2], ex5[2]) + 20
    i4_e = max(ex4[1], ex5[1]) - 20
    e5_s, e5_e = ex5[1], ex5[2]
else:
    i4_s = i4_e = e5_s = e5_e = None

# First pass: discover top insertion coordinate in exon 2 across SHKO_1..3
ins_counter = Counter()
if ex2:
    _, ex2_s, ex2_e = ex2
    for s in ["SHKO_1", "SHKO_2", "SHKO_3"]:
        bam = pysam.AlignmentFile(str(locus_dir / f"{s}_zc4h2.bam"), "rb")
        for rd in bam.fetch(zc_chrom, ex2_s - 1, ex2_e):
            if rd.is_unmapped or rd.is_secondary or rd.is_supplementary or rd.mapping_quality < 20:
                continue
            rpos = rd.reference_start
            qpos = 0
            for op, ln in (rd.cigartuples or []):
                if op in (0, 7, 8):
                    rpos += ln; qpos += ln
                elif op == 1:  # INS
                    if ex2_s - 1 <= rpos <= ex2_e:
                        seq_ins = rd.query_sequence[qpos:qpos+ln].upper()
                        ins_counter[(rpos + 1, seq_ins)] += 1
                    qpos += ln
                elif op in (2, 3):
                    rpos += ln
                elif op == 4:
                    qpos += ln
        bam.close()
top_ins = ins_counter.most_common(5)
print(f"Top exon 2 insertions discovered in SHKO_1..3: {top_ins}", flush=True)
ko_ins_pos = top_ins[0][0][0] if top_ins else None
ko_ins_seq = top_ins[0][0][1] if top_ins else None

def count_site(bam, chrom, pos1, mode="snv_or_del"):
    # Count depth, ref, alt_T (for c.352C>T on coding strand -> A on fwd if minus strand!), del_1bp, ins_1bp
    depth = 0
    coding_bases = Counter()
    dels = 0
    inss = 0
    ins_seqs = Counter()
    pos0 = pos1 - 1
    for rd in bam.fetch(chrom, pos0 - 2, pos0 + 3):
        if rd.is_unmapped or rd.is_secondary or rd.is_supplementary or rd.mapping_quality < 20:
            continue
        rpos = rd.reference_start
        qpos = 0
        seq = rd.query_sequence
        quals = rd.query_qualities
        hit_pos = False
        has_del_here = False
        has_ins_here = False
        for op, ln in (rd.cigartuples or []):
            if op in (0, 7, 8):
                if rpos <= pos0 < rpos + ln:
                    qi = qpos + (pos0 - rpos)
                    if quals is None or quals[qi] >= 20:
                        b = seq[qi].upper()
                        if zc_st == "-":
                            b = b.translate(comp)
                        coding_bases[b] += 1
                        hit_pos = True
                rpos += ln; qpos += ln
            elif op == 1:
                if abs(rpos - pos0) <= 2:
                    has_ins_here = True
                    ins_seqs[seq[qpos:qpos+ln].upper()] += 1
                qpos += ln
            elif op == 2:
                if rpos <= pos0 < rpos + ln or abs(rpos - pos0) <= 2:
                    has_del_here = True
                rpos += ln
            elif op == 3:
                rpos += ln
            elif op == 4:
                qpos += ln
        if hit_pos or has_del_here or has_ins_here:
            depth += 1
            if has_del_here: dels += 1
            if has_ins_here: inss += 1
    return depth, coding_bases, dels, inss, ins_seqs

# Also check deletion within +-3 bp window for c.362delC (left-alignment ambiguity in homopolymer)
def region_coverage_bp(bam, chrom, s1, e1):
    if s1 is None or e1 <= s1:
        return 0.0
    n = 0
    for rd in bam.fetch(chrom, s1 - 1, e1):
        if rd.is_unmapped or rd.is_secondary or rd.is_supplementary or rd.mapping_quality < 20:
            continue
        # Only count non-spliced exonic/intronic overlap blocks
        for bs, be in rd.get_blocks():
            ov = min(be, e1) - max(bs, s1 - 1)
            if ov > 0:
                n += ov
    return n / float(e1 - s1 + 1)

ver_rows = []
for s in samples:
    bam = pysam.AlignmentFile(str(locus_dir / f"{s}_zc4h2.bam"), "rb")
    d352, b352, del352, _, _ = count_site(bam, zc_chrom, pos_352)
    d362, b362, del362, _, _ = count_site(bam, zc_chrom, pos_362)
    if ko_ins_pos:
        dko, bko, delko, insko, iseqko = count_site(bam, zc_chrom, ko_ins_pos)
    else:
        dko, insko, iseqko = 0, 0, Counter()

    # Check exon4-exon5 spliced junction reads (only present in mature mRNA or cDNA plasmid!)
    # Check intron4 unspliced coverage vs exon5 coverage (only present in endogenous pre-mRNA!)
    cov_i4 = region_coverage_bp(bam, zc_chrom, i4_s, i4_e)
    cov_e5 = region_coverage_bp(bam, zc_chrom, e5_s, e5_e)
    ie5 = (cov_i4 / cov_e5) if cov_e5 > 0.5 else np.nan
    bam.close()

    # Count exon 2 total indel reads (any insertion/deletion in exon 2) for robustness
    wt352 = b352.get(coding_base(pos_352), 0)
    mut352 = b352.get("T", 0)
    vaf352 = (mut352 / d352 * 100.0) if d352 > 0 else np.nan
    vaf362 = (del362 / d362 * 100.0) if d362 > 0 else np.nan
    vafko = (insko / dko * 100.0) if dko > 0 else np.nan

    ver_rows.append({
        "sample_id": s,
        "zc4h2_tx": zc_tx,
        "pos_352_hg38": f"{zc_chrom}:{pos_352}",
        "depth_352": d352,
        "ref_C_352": wt352,
        "mut_T_352": mut352,
        "vaf_352_pct": round(vaf352, 2) if not np.isnan(vaf352) else np.nan,
        "pos_362_hg38": f"{zc_chrom}:{pos_362}",
        "depth_362": d362,
        "del_362_reads": del362,
        "vaf_362delC_pct": round(vaf362, 2) if not np.isnan(vaf362) else np.nan,
        "ko_ex2_ins_pos": f"{zc_chrom}:{ko_ins_pos}" if ko_ins_pos else "NONE",
        "ko_ex2_ins_seq": ko_ins_seq or "NONE",
        "depth_ko_ex2": dko,
        "ins_ko_reads": insko,
        "vaf_ko_ins_pct": round(vafko, 2) if not np.isnan(vafko) else np.nan,
        "cov_intron4": round(cov_i4, 3),
        "cov_exon5": round(cov_e5, 3),
        "intron4_to_exon5_ratio": round(ie5, 5) if not np.isnan(ie5) else np.nan,
        "ZC4H2_TPM": round(float(tpm_df.loc[tpm_df["gene_name"] == "ZC4H2", s].iloc[0]), 2) if (tpm_df["gene_name"] == "ZC4H2").any() else np.nan,
        "RNF220_TPM": round(float(tpm_df.loc[tpm_df["gene_name"] == "RNF220", s].iloc[0]), 2) if (tpm_df["gene_name"] == "RNF220").any() else np.nan,
    })

fa.close()
vdf = pd.DataFrame(ver_rows)
vdf.to_csv(out_dir / "shsy5y_zc4h2_bam_verification.csv", index=False)
print("\n=== ZC4H2 BAM VERIFICATION ===")
print(vdf[["sample_id", "ZC4H2_TPM", "RNF220_TPM", "depth_352", "vaf_352_pct", "depth_362", "vaf_362delC_pct", "depth_ko_ex2", "vaf_ko_ins_pct", "intron4_to_exon5_ratio"]].to_string(index=False))
print("\n[EXPORT DONE]")
PY
