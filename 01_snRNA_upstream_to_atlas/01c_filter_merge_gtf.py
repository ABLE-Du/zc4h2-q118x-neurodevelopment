"""Filter Ensembl GRCm39 GTF with 10x mkgtf biotypes, harmonize chr names, append iCre.gtf,
and perform nucleotide-level verification on Zc4h2-201 (p.Q118 CAA codon) & marker genes.
"""

import argparse
import gzip
import re
from pathlib import Path

ALLOWED_BIOTYPES = {
    "protein_coding",
    "lncRNA",
    "antisense",
    "IG_LV_gene",
    "IG_V_gene",
    "IG_V_pseudogene",
    "IG_D_gene",
    "IG_J_gene",
    "IG_J_pseudogene",
    "IG_C_gene",
    "IG_C_pseudogene",
    "TR_V_gene",
    "TR_V_pseudogene",
    "TR_D_gene",
    "TR_J_gene",
    "TR_J_pseudogene",
    "TR_C_gene",
}

CHR_MAP = {str(i): f"chr{i}" for i in range(1, 20)}
CHR_MAP.update({"X": "chrX", "Y": "chrY", "MT": "chrM"})
# Also accept already chr-prefixed
for v in list(CHR_MAP.values()):
    CHR_MAP[v] = v

BIOTYPE_RE = re.compile(r'gene_biotype "([^"]+)"')
GENETYPE_RE = re.compile(r'gene_type "([^"]+)"')
GENEID_RE = re.compile(r'gene_id "([^"]+)"')
GENENAME_RE = re.compile(r'gene_name "([^"]+)"')


def load_fasta_dict(fa_path: Path) -> dict[str, str]:
    seqs = {}
    name = None
    chunks = []
    with open(fa_path, "r", encoding="ascii") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.upper())
    if name is not None:
        seqs[name] = "".join(chunks)
    return seqs


def revcomp(s: str) -> str:
    return s.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


def verify_merged_reference(fa_path: Path, gtf_path: Path) -> None:
    print("Loading FASTA for nucleotide-level verification...")
    seqs = load_fasta_dict(fa_path)
    expected_contigs = {f"chr{i}" for i in range(1, 20)} | {"chrX", "chrY", "chrM", "iCre"}
    assert set(seqs.keys()) == expected_contigs, f"Contig mismatch: {set(seqs.keys()) ^ expected_contigs}"

    required_genes = {
        "Zc4h2", "iCre", "Xist", "Tsix", "Ddx3y", "Eif2s3y", "Uty", "Kdm5d",
        "Slc17a7", "Gad1", "Satb2", "Neurog2", "Zkscan3",
    }
    found_genes = set()
    zc4h2_cds = []
    zc4h2_strand = None

    with open(gtf_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            chrom, _, feat, start, end, _, strand, _, attrs = parts
            assert chrom in seqs, f"GTF contig {chrom} missing from FASTA"
            m_gn = GENENAME_RE.search(attrs)
            if m_gn:
                gn = m_gn.group(1)
                if gn in required_genes:
                    found_genes.add(gn)
                if gn == "Zc4h2" and feat == "CDS" and "ENSMUST00000044382" in attrs:
                    zc4h2_cds.append((int(start), int(end)))
                    zc4h2_strand = strand

    missing_genes = required_genes - found_genes
    assert not missing_genes, f"Missing required marker genes in GTF: {missing_genes}"
    print("All required marker genes verified:", sorted(found_genes))

    # Verify Zc4h2-201 CDS: 224 aa + stop codon? Note Ensembl CDS excludes stop_codon (672 bp = 224 aa)
    # Extract CDS (+3 bp if 672 bp) and verify ATG + codon 118 == CAA
    assert zc4h2_cds, "Could not locate Zc4h2 ENSMUST00000044382 CDS in GTF!"
    zc4h2_cds.sort(key=lambda x: x[0], reverse=(zc4h2_strand == "-"))
    chrx = seqs["chrX"]
    cds_seq = []
    for s, e in zc4h2_cds:
        frag = chrx[s - 1 : e]
        cds_seq.append(revcomp(frag) if zc4h2_strand == "-" else frag)
    full_cds = "".join(cds_seq)
    codon_118 = full_cds[351:354]
    print(f"Zc4h2 ENSMUST00000044382 CDS len={len(full_cds)} bp, start={full_cds[:9]}, codon118={codon_118}, end={full_cds[-9:]}")
    assert len(full_cds) in (672, 675), f"Unexpected Zc4h2 CDS length: {len(full_cds)}"
    assert full_cds.startswith("ATG"), f"Zc4h2 CDS does not start with ATG: {full_cds[:9]}"
    assert codon_118 == "CAA", f"Zc4h2 codon 118 mismatch! Expected CAA, got {codon_118}"
    print("PASSED nucleotide-level verification: Zc4h2-201 ATG start and codon 118 == CAA (p.Q118)!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gtf-in", default=r"D:\ZC4H2_Analysis\ref\Mus_musculus.GRCm39.113.gtf.gz")
    parser.add_argument("--icre-gtf", default=r"D:\ZC4H2_Analysis\ref\iCre.gtf")
    parser.add_argument("--fa-merged", default=r"D:\ZC4H2_Analysis\ref\GRCm39_iCre_merged\genome_iCre.fa")
    parser.add_argument("--gtf-out", default=r"D:\ZC4H2_Analysis\ref\GRCm39_iCre_merged\genes_iCre.gtf")
    args = parser.parse_args()

    out_path = Path(args.gtf_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    dropped_chr = 0
    dropped_bio = 0

    with gzip.open(args.gtf_in, "rt", encoding="utf-8") as fin, open(
        out_path, "w", encoding="utf-8", newline="\n"
    ) as fout:
        for line in fin:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom = CHR_MAP.get(parts[0])
            if chrom is None:
                dropped_chr += 1
                continue

            attrs = parts[8]
            m_bio = BIOTYPE_RE.search(attrs) or GENETYPE_RE.search(attrs)
            biotype = m_bio.group(1) if m_bio else ""
            if biotype not in ALLOWED_BIOTYPES:
                dropped_bio += 1
                continue

            # Ensure gene_name and gene_type are present for downstream tool compatibility
            if not GENENAME_RE.search(attrs):
                m_gid = GENEID_RE.search(attrs)
                if m_gid:
                    attrs = f'{attrs.rstrip()} gene_name "{m_gid.group(1)}";'
            if not GENETYPE_RE.search(attrs) and biotype:
                attrs = f'{attrs.rstrip()} gene_type "{biotype}";'

            parts[0] = chrom
            parts[8] = attrs
            fout.write("\t".join(parts) + "\n")
            kept += 1

        # Append iCre.gtf
        icre_lines = Path(args.icre_gtf).read_text(encoding="ascii").strip().splitlines()
        for ln in icre_lines:
            fout.write(ln + "\n")
            kept += 1

    print(f"GTF filtering complete: kept={kept:,} lines, dropped_chr={dropped_chr:,}, dropped_biotype={dropped_bio:,}")
    verify_merged_reference(Path(args.fa_merged), out_path)


if __name__ == "__main__":
    main()
