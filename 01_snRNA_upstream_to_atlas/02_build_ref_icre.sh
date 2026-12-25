#!/usr/bin/env bash
set -euo pipefail

# Decompress 10x v3 whitelist and build STAR genome index (sjdbOverhang = 149 for PE150)
# on native Linux ext4 (/home/ubuntu/work/ref) to avoid VirtualBox vboxsf I/O bottlenecks.

REF_SHARED="${1:-/mnt/d/ZC4H2_Analysis/ref}"
LOCAL_WORK="${LOCAL_WORK:-/home/ubuntu/work}"
LOCAL_REF="${LOCAL_WORK}/ref"
LOG_DIR="${LOCAL_WORK}/logs"
THREADS="${THREADS:-6}"
LIMIT_RAM="${LIMIT_RAM:-36000000000}"
MAMBA_BIN="${HOME}/.local/bin/micromamba"

WL_GZ_SHARED="${REF_SHARED}/3M-february-2018.txt.gz"
FA_SHARED="${REF_SHARED}/GRCm39_iCre_merged/genome_iCre.fa"
GTF_SHARED="${REF_SHARED}/GRCm39_iCre_merged/genes_iCre.gtf"

WL_GZ_LOCAL="${LOCAL_REF}/3M-february-2018.txt.gz"
WL_TXT_LOCAL="${LOCAL_REF}/3M-february-2018.txt"
FA_LOCAL="${LOCAL_REF}/genome_iCre.fa"
GTF_LOCAL="${LOCAL_REF}/genes_iCre.gtf"
STAR_INDEX="${LOCAL_REF}/star_GRCm39_iCre"

mkdir -p "${LOCAL_REF}" "${STAR_INDEX}" "${LOG_DIR}"

for f in "${WL_GZ_SHARED}" "${FA_SHARED}" "${GTF_SHARED}"; do
  if [[ ! -s "${f}" ]]; then
    echo "ERROR: Missing or empty shared reference file: ${f}" >&2
    exit 1
  fi
done

copy_if_needed() {
  local src="$1"
  local dst="$2"
  local src_size dst_size
  src_size="$(stat -c%s "${src}")"
  dst_size="$(stat -c%s "${dst}" 2>/dev/null || echo 0)"
  if [[ "${src_size}" != "${dst_size}" ]]; then
    echo "Copying $(basename "${src}") (${src_size} bytes) to ${dst}..."
    cp -f "${src}" "${dst}"
  else
    echo "$(basename "${src}") already staged (${dst_size} bytes)."
  fi
}

echo "[1/3] Staging reference files to native ext4 (${LOCAL_REF})..."
copy_if_needed "${WL_GZ_SHARED}" "${WL_GZ_LOCAL}"
copy_if_needed "${FA_SHARED}" "${FA_LOCAL}"
copy_if_needed "${GTF_SHARED}" "${GTF_LOCAL}"

echo "[2/3] Decompressing 10x 3' v3 barcode whitelist..."
if [[ ! -s "${WL_TXT_LOCAL}" ]]; then
  "${MAMBA_BIN}" run -n starsolo pigz -dc "${WL_GZ_LOCAL}" > "${WL_TXT_LOCAL}" 2>/dev/null \
    || gzip -dc "${WL_GZ_LOCAL}" > "${WL_TXT_LOCAL}"
fi
wc -l "${WL_TXT_LOCAL}"

echo "[3/3] Building STAR index (threads=${THREADS}, sjdbOverhang=149, limitRAM=${LIMIT_RAM})..."
"${MAMBA_BIN}" run -n starsolo STAR \
  --runMode genomeGenerate \
  --runThreadN "${THREADS}" \
  --limitGenomeGenerateRAM "${LIMIT_RAM}" \
  --genomeDir "${STAR_INDEX}" \
  --genomeFastaFiles "${FA_LOCAL}" \
  --sjdbGTFfile "${GTF_LOCAL}" \
  --sjdbOverhang 149

echo "STAR index ready at: ${STAR_INDEX}"
ls -lh "${STAR_INDEX}"
