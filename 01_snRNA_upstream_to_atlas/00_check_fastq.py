"""Validate FASTQ integrity, PE150 pairing, quality, and 10x 3' v3 structure."""

import csv
import gzip
from pathlib import Path

SAMPLE_SHEET = Path(r"F:\ZC4H2项目\analysis\metadata\sample_sheet.csv")
FASTQ_DIR = Path(r"F:\ZC4H2项目\ZC4H2小鼠原始数据")
OUT_CSV = Path(r"F:\ZC4H2项目\analysis\results\qc\00_fastq_sample_qc.csv")
WHITELIST_GZ = Path(r"D:\ZC4H2_Analysis\ref\3M-february-2018.txt.gz")
N_READS = 5000


def check_gzip_magic(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(2) == b"\x1f\x8b"


def mean_phred(qual_str: str) -> float:
    return sum(ord(c) - 33 for c in qual_str) / len(qual_str) if qual_str else 0.0


def load_whitelist(path: Path) -> set[str] | None:
    if not path.exists():
        return None
    wl = set()
    with gzip.open(path, "rt", encoding="ascii") as f:
        for line in f:
            wl.add(line.strip())
    return wl


def inspect_pair(r1_path: Path, r2_path: Path, wl: set[str] | None) -> dict:
    magic_ok = check_gzip_magic(r1_path) and check_gzip_magic(r2_path)
    paired_ok = 0
    n_seen = 0
    r1_lens = set()
    r2_lens = set()
    cb_umi_q = []
    r2_q = []
    polyt_hits = 0
    wl_hits = 0

    with gzip.open(r1_path, "rt", encoding="ascii") as f1, gzip.open(
        r2_path, "rt", encoding="ascii"
    ) as f2:
        for _ in range(N_READS):
            h1 = f1.readline()
            s1 = f1.readline()
            p1 = f1.readline()
            q1 = f1.readline()
            h2 = f2.readline()
            s2 = f2.readline()
            p2 = f2.readline()
            q2 = f2.readline()
            if not h1 or not h2:
                break
            n_seen += 1
            id1 = h1.split()[0]
            id2 = h2.split()[0]
            if id1 == id2:
                paired_ok += 1
            seq1 = s1.strip()
            seq2 = s2.strip()
            qual1 = q1.strip()
            qual2 = q2.strip()
            r1_lens.add(len(seq1))
            r2_lens.add(len(seq2))
            cb_umi_q.append(mean_phred(qual1[:28]))
            r2_q.append(mean_phred(qual2))
            if "TTTTTTTTTT" in seq1[24:50]:
                polyt_hits += 1
            if wl is not None and seq1[:16] in wl:
                wl_hits += 1

    return {
        "n_reads_sampled": n_seen,
        "gzip_magic_ok": magic_ok,
        "r1_lengths": ";".join(map(str, sorted(r1_lens))),
        "r2_lengths": ";".join(map(str, sorted(r2_lens))),
        "pair_id_match_pct": round(100.0 * paired_ok / n_seen, 2) if n_seen else 0.0,
        "r1_cb_umi_mean_q": round(sum(cb_umi_q) / n_seen, 2) if n_seen else 0.0,
        "r2_mean_q": round(sum(r2_q) / n_seen, 2) if n_seen else 0.0,
        "r1_polyt_pct": round(100.0 * polyt_hits / n_seen, 2) if n_seen else 0.0,
        "r1_cb_wl_match_pct": (
            round(100.0 * wl_hits / n_seen, 2) if (wl is not None and n_seen) else "NA"
        ),
    }


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    wl = load_whitelist(WHITELIST_GZ)
    if wl is not None:
        print(f"Loaded barcode whitelist: {len(wl):,} entries")
    else:
        print("Whitelist not yet downloaded; running FASTQ structural QC only.")

    rows = []
    with open(SAMPLE_SHEET, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for rec in reader:
            sid = rec["sample_id"]
            r1_list = rec["r1_files"].split(";")
            r2_list = rec["r2_files"].split(";")
            for r1_name, r2_name in zip(r1_list, r2_list):
                r1_path = FASTQ_DIR / r1_name
                r2_path = FASTQ_DIR / r2_name
                assert r1_path.exists(), f"Missing {r1_path}"
                assert r2_path.exists(), f"Missing {r2_path}"
                stats = inspect_pair(r1_path, r2_path, wl)
                row = {
                    "sample_id": sid,
                    "group_clean": rec["group_clean"],
                    "sex": rec["sex"],
                    "r1_file": r1_name,
                    "r2_file": r2_name,
                    "r1_size_gb": round(r1_path.stat().st_size / (1024**3), 2),
                    "r2_size_gb": round(r2_path.stat().st_size / (1024**3), 2),
                    **stats,
                }
                rows.append(row)
                print(
                    f"{sid:14s} | {r1_name:35s} | len={row['r1_lengths']}/{row['r2_lengths']} "
                    f"| pair={row['pair_id_match_pct']}% | polyT={row['r1_polyt_pct']}% "
                    f"| WL={row['r1_cb_wl_match_pct']}%"
                )

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved FASTQ QC summary ({len(rows)} pairs) to {OUT_CSV}")


if __name__ == "__main__":
    main()
