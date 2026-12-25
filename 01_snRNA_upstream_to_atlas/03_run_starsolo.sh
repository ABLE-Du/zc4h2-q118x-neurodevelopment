#!/usr/bin/env bash
set -euo pipefail

# Run STARsolo (Gene + GeneFull + Velocyto, Cell Ranger v3.1-matched EM & EmptyDrops_CR)
# across all samples (or a single sample if ONLY_SAMPLE is set) in sample_sheet.csv.
# 3-drive zero-contention architecture:
#   F: SSD (ro FASTQ read) -> E: SSD ext4 (/home/ubuntu/scratch, ref/temp/uncompressed BAM)
#   -> D: HDD (/mnt/d/ZC4H2_Analysis/upstream, compact final archive).

export PATH="${HOME}/micromamba/envs/starsolo/bin:${PATH}"

ANALYSIS_DIR="${1:-/mnt/f/ZC4H2项目/analysis}"
WORK_BASE="${2:-/mnt/d/ZC4H2_Analysis}"
FASTQ_DIR="${3:-/mnt/f/ZC4H2项目/ZC4H2小鼠原始数据}"
LOCAL_WORK="${LOCAL_WORK:-/home/ubuntu/scratch}"

SAMPLE_SHEET="${ANALYSIS_DIR}/metadata/sample_sheet.csv"
STAR_INDEX="${STAR_INDEX:-${LOCAL_WORK}/ref/star_GRCm39_iCre}"
WHITELIST="${WHITELIST:-${LOCAL_WORK}/ref/3M-february-2018.txt}"
OUT_BASE="${WORK_BASE}/upstream"
LOCAL_OUT_BASE="${LOCAL_WORK}/upstream"

THREADS="${THREADS:-8}"
KEEP_FULL_BAM="${KEEP_FULL_BAM:-0}"
ONLY_SAMPLE="${ONLY_SAMPLE:-}"

mkdir -p "${OUT_BASE}" "${LOCAL_OUT_BASE}" "${LOCAL_WORK}/tmp"

for req in "${SAMPLE_SHEET}" "${WHITELIST}" "${STAR_INDEX}/SA" "${STAR_INDEX}/SAindex"; do
  if [[ ! -s "${req}" ]]; then
    echo "ERROR: Missing required file: ${req}" >&2
    exit 1
  fi
done

# Convert raw STARsolo GeneFull MTX to 10x .h5 for CellBender & Scanpy
export_h5_script='
import sys, gzip, scipy.io, h5py, numpy as np
from pathlib import Path

mtx_dir = Path(sys.argv[1])
out_h5 = Path(sys.argv[2])
genome = sys.argv[3]

def open_maybe_gz(p):
    return gzip.open(p, "rt") if str(p).endswith(".gz") else open(p, "rt")

bc_file = mtx_dir / "barcodes.tsv.gz" if (mtx_dir / "barcodes.tsv.gz").exists() else mtx_dir / "barcodes.tsv"
ft_file = mtx_dir / "features.tsv.gz" if (mtx_dir / "features.tsv.gz").exists() else mtx_dir / "features.tsv"
mx_file = mtx_dir / "matrix.mtx.gz" if (mtx_dir / "matrix.mtx.gz").exists() else mtx_dir / "matrix.mtx"

with open_maybe_gz(bc_file) as f:
    barcodes = np.array([l.strip().encode("ascii") for l in f if l.strip()])

gene_ids, gene_names, ftypes = [], [], []
with open_maybe_gz(ft_file) as f:
    for l in f:
        parts = l.rstrip("\n").split("\t")
        gene_ids.append(parts[0].encode("utf-8"))
        gene_names.append((parts[1] if len(parts) > 1 else parts[0]).encode("utf-8"))
        ftypes.append((parts[2] if len(parts) > 2 else "Gene Expression").encode("utf-8"))

mat = scipy.io.mmread(mx_file).tocsc()
if mat.dtype != np.int32:
    mat.data = np.rint(mat.data).astype(np.int32)
else:
    mat.data = mat.data.astype(np.int32)

with h5py.File(out_h5, "w") as hf:
    g = hf.create_group("matrix")
    g.create_dataset("barcodes", data=barcodes, compression="gzip")
    g.create_dataset("data", data=mat.data, compression="gzip")
    g.create_dataset("indices", data=mat.indices.astype(np.int32), compression="gzip")
    g.create_dataset("indptr", data=mat.indptr.astype(np.int32), compression="gzip")
    g.create_dataset("shape", data=np.array(mat.shape, dtype=np.int32))
    fg = g.create_group("features")
    fg.create_dataset("_all_tag_keys", data=np.array([b"genome"]))
    fg.create_dataset("id", data=np.array(gene_ids), compression="gzip")
    fg.create_dataset("name", data=np.array(gene_names), compression="gzip")
    fg.create_dataset("feature_type", data=np.array(ftypes), compression="gzip")
    fg.create_dataset("genome", data=np.array([genome.encode("ascii")] * len(gene_ids)), compression="gzip")
print(f"Exported {out_h5} shape={mat.shape} nnz={mat.nnz}")
'

tail -n +2 "${SAMPLE_SHEET}" | while IFS=',' read -r sample_id group_clean genotype sex cre_status lane_batch prefixes r1_files r2_files; do
  sample_id="${sample_id//$'\r'/}"
  r1_files="${r1_files//$'\r'/}"
  r2_files="${r2_files//$'\r'/}"

  if [[ -n "${ONLY_SAMPLE}" ]] && [[ "${sample_id}" != "${ONLY_SAMPLE}" ]]; then
    continue
  fi

  S_OUT="${OUT_BASE}/${sample_id}"
  S_LOCAL="${LOCAL_OUT_BASE}/${sample_id}"
  S_TMP="${LOCAL_WORK}/tmp/star_${sample_id}"
  mkdir -p "${S_OUT}" "${S_LOCAL}"

  if [[ -s "${S_OUT}/${sample_id}_zc4h2_icre.bam.bai" ]] \
     && [[ -s "${S_OUT}/raw_feature_bc_matrix.h5" ]] \
     && [[ -s "${S_OUT}/Solo.out/Velocyto/filtered/spliced.mtx.gz" ]]; then
    echo "[SKIP] ${sample_id} already completed on shared storage (Gene+GeneFull+Velocyto)."
    continue
  fi

  # Build comma-separated R2 and R1 paths (R2 cDNA first, R1 CB+UMI second!)
  R1_PATHS=""
  R2_PATHS=""
  IFS=';' read -ra R1_ARR <<< "${r1_files}"
  IFS=';' read -ra R2_ARR <<< "${r2_files}"
  for i in "${!R1_ARR[@]}"; do
    p1="${FASTQ_DIR}/${R1_ARR[$i]}"
    p2="${FASTQ_DIR}/${R2_ARR[$i]}"
    [[ -f "${p1}" && -f "${p2}" ]] || { echo "ERROR missing FASTQ: ${p1} / ${p2}" >&2; exit 1; }
    R1_PATHS+="${R1_PATHS:+,}${p1}"
    R2_PATHS+="${R2_PATHS:+,}${p2}"
  done

  echo "============================================================"
  echo "[RUN] ${sample_id} (${group_clean}, ${genotype}, ${sex}) at $(date -Is)"
  echo "============================================================"

  rm -rf "${S_TMP}"

  STAR \
    --runThreadN "${THREADS}" \
    --genomeDir "${STAR_INDEX}" \
    --readFilesIn "${R2_PATHS}" "${R1_PATHS}" \
    --readFilesCommand pigz -dc \
    --outFileNamePrefix "${S_LOCAL}/" \
    --outTmpDir "${S_TMP}" \
    --soloType CB_UMI_Simple \
    --soloCBwhitelist "${WHITELIST}" \
    --soloCBstart 1 --soloCBlen 16 \
    --soloUMIstart 17 --soloUMIlen 12 \
    --soloBarcodeReadLength 0 \
    --soloFeatures Gene GeneFull Velocyto \
    --soloMultiMappers EM \
    --soloCellFilter EmptyDrops_CR \
    --soloCBmatchWLtype 1MM_multi_Nbase_pseudocounts \
    --soloUMIfiltering MultiGeneUMI_CR \
    --soloUMIdedup 1MM_CR \
    --outSAMtype BAM Unsorted \
    --outBAMcompression 0 \
    --outSAMattributes NH HI nM AS CR UR

  rm -rf "${S_TMP}"

  FULL_BAM="${S_LOCAL}/Aligned.out.bam"
  SLICE_BAM="${S_LOCAL}/${sample_id}_zc4h2_icre.bam"
  LOCUS_BED="${S_LOCAL}/locus.bed"

  echo "[POST] Extracting & sorting Zc4h2 + iCre locus from uncompressed unsorted BAM..."
  printf 'chrX\t94650000\t94750000\niCre\t0\t1080\n' > "${LOCUS_BED}"
  samtools view -@ 6 -b -L "${LOCUS_BED}" "${FULL_BAM}" \
    | samtools sort -@ 2 -o "${SLICE_BAM}"
  samtools index "${SLICE_BAM}"
  rm -f "${LOCUS_BED}"

  echo "[POST] Compressing MTX outputs & exporting 10x .h5 for CellBender..."
  for feat in Gene GeneFull Velocyto; do
    for sub in raw filtered; do
      d="${S_LOCAL}/Solo.out/${feat}/${sub}"
      if [[ -d "${d}" ]]; then
        find "${d}" -maxdepth 1 -type f \( -name "*.tsv" -o -name "*.mtx" \) -exec pigz -f -p "${THREADS}" {} +
      fi
    done
  done

  python -c "${export_h5_script}" \
    "${S_LOCAL}/Solo.out/GeneFull/raw" \
    "${S_LOCAL}/raw_feature_bc_matrix.h5" \
    "GRCm39_iCre"

  echo "[SYNC] Copying compact outputs to ${S_OUT}..."
  rm -rf "${S_OUT}/Solo.out"
  cp -r "${S_LOCAL}/Solo.out" "${S_OUT}/"
  cp -f "${S_LOCAL}/Log.final.out" "${S_LOCAL}/Log.out" "${SLICE_BAM}" "${SLICE_BAM}.bai" "${S_LOCAL}/raw_feature_bc_matrix.h5" "${S_OUT}/"

  if [[ -s "${S_OUT}/${sample_id}_zc4h2_icre.bam.bai" ]] \
     && [[ -s "${S_OUT}/raw_feature_bc_matrix.h5" ]] \
     && [[ -s "${S_OUT}/Solo.out/Velocyto/filtered/spliced.mtx.gz" ]]; then
    echo "[VERIFIED] Shared outputs OK (Gene+GeneFull+Velocyto+slice+h5) at ${S_OUT}"
    if [[ "${KEEP_FULL_BAM}" == "0" ]]; then
      echo "[CLEANUP] Removing scratch outputs for ${sample_id} on E: SSD..."
      rm -rf "${FULL_BAM}" "${S_LOCAL}"
    fi
  else
    echo "ERROR: Verification failed on ${S_OUT}!" >&2
    exit 1
  fi
done

echo "STARsolo execution finished at $(date -Is)!"
