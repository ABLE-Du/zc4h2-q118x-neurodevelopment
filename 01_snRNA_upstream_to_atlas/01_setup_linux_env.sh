#!/usr/bin/env bash
set -euo pipefail

# Setup Linux bioinformatics environments (micromamba + Tsinghua TUNA mirror)
# Target OS: Ubuntu 24.04 VM

MAMBA_ROOT="${HOME}/micromamba"
BIN_DIR="${HOME}/.local/bin"
mkdir -p "${BIN_DIR}"

if ! command -v micromamba >/dev/null 2>&1 && [[ ! -x "${BIN_DIR}/micromamba" ]]; then
  echo "[1/3] Installing micromamba..."
  # Try Tsinghua TUNA conda-forge tar.bz2 first, fallback to micro.mamba.pm
  TUNA_INDEX="https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/linux-64/repodata.json"
  MICROMAMBA_URL=""
  if command -v python3 >/dev/null 2>&1; then
    MICROMAMBA_URL=$(curl -sSL --max-time 20 "${TUNA_INDEX}" | python3 -c '
import sys, json
d = json.load(sys.stdin)
pkgs = [k for k in d.get("packages", {}) if k.startswith("micromamba-") and k.endswith(".tar.bz2")]
pkgs.sort()
if pkgs:
    print("https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/linux-64/" + pkgs[-1])
' 2>/dev/null || true)
  fi
  if [[ -n "${MICROMAMBA_URL}" ]]; then
    echo "Downloading micromamba from TUNA: ${MICROMAMBA_URL}"
    curl -fLs "${MICROMAMBA_URL}" | tar -xvj -C "${BIN_DIR}" --strip-components=1 bin/micromamba
  else
    echo "Downloading micromamba from micro.mamba.pm..."
    curl -fLs https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "${BIN_DIR}" --strip-components=1 bin/micromamba
  fi
fi

export PATH="${BIN_DIR}:${PATH}"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT}"

echo "[2/3] Creating 'starsolo' environment via Tsinghua TUNA mirrors..."
if ! "${BIN_DIR}/micromamba" env list | grep -qE '^\s*\*?\s*starsolo\b'; then
  "${BIN_DIR}/micromamba" create -y -n starsolo --override-channels \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/bioconda \
    "star>=2.7.11b" samtools bcftools pysam pigz \
    scipy h5py anndata pandas numpy matplotlib
else
  echo "Environment 'starsolo' already exists."
fi

echo "[3/3] Verifying STAR, samtools, and Python dependencies..."
"${BIN_DIR}/micromamba" run -n starsolo STAR --version
"${BIN_DIR}/micromamba" run -n starsolo samtools --version | head -n 2
"${BIN_DIR}/micromamba" run -n starsolo python -c "import pysam, anndata, h5py, scipy; print('Python deps OK')"
echo "Linux upstream environment setup complete!"
