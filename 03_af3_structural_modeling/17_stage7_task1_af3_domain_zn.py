"""Stage 7 Task 1: Auto-fetch mouse (Mus musculus) reviewed canonical UniProt sequences
& Domain/Region annotations, slice functional domains, add ZN ions, and package 7 jobs
into AF3_Stage7_Domain_Zn_Batch.json (official AlphaFold Server dialect='alphafoldserver', version=1)."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage7_final_closure\af3_domain_zn")
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def fetch_mouse_uniprot(gene: str) -> dict:
    q = urllib.parse.quote(f"gene_exact:{gene} AND organism_id:10090 AND reviewed:true")
    url = f"https://rest.uniprot.org/uniprotkb/search?query={q}&format=json&size=1"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ZC4H2-Stage7-AF3)"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not data.get("results"):
        raise RuntimeError(f"No reviewed mouse UniProt entry found for {gene}")
    return data["results"][0]


def find_features(entry: dict, types: tuple[str, ...], desc_contains: str | None = None) -> list[tuple[int, int, str, str]]:
    out = []
    for f in entry.get("features", []):
        ft = f.get("type", "")
        if ft not in types:
            continue
        desc = f.get("description", "")
        if desc_contains and desc_contains.lower() not in desc.lower():
            continue
        loc = f.get("location", {})
        st = loc.get("start", {}).get("value")
        en = loc.get("end", {}).get("value")
        if st is not None and en is not None:
            out.append((int(st), int(en), ft, desc))
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    genes = ["Zc4h2", "Rnf220", "Ube2d1", "Hdac5", "Sin3b", "Lef1", "Sox5"]
    entries = {}
    print("[1/3] Fetching mouse reviewed canonical UniProt entries & domain annotations...", flush=True)
    for g in genes:
        ent = fetch_mouse_uniprot(g)
        acc = ent["primaryAccession"]
        seq = ent["sequence"]["value"]
        entries[g] = ent
        print(f"  {g:8s} -> {acc} ({ent.get('uniProtkbId','')}), {len(seq)} aa", flush=True)

    # Extract exact domain slices
    zc_ent = entries["Zc4h2"]
    zc_acc = zc_ent["primaryAccession"]
    zc_seq = zc_ent["sequence"]["value"]
    assert zc_seq[117] == "Q", f"Expected Q at residue 118 of mouse Zc4h2, got {zc_seq[117]}"

    rnf_ent = entries["Rnf220"]
    rnf_acc = rnf_ent["primaryAccession"]
    rnf_seq = rnf_ent["sequence"]["value"]

    ube_ent = entries["Ube2d1"]
    ube_acc = ube_ent["primaryAccession"]
    ube_seq = ube_ent["sequence"]["value"]

    hd_ent = entries["Hdac5"]
    hd_acc = hd_ent["primaryAccession"]
    hd_seq = hd_ent["sequence"]["value"]
    hd_cat_hits = find_features(hd_ent, ("Domain", "Region"), "histone deacetylase")
    assert hd_cat_hits, "Could not locate HDAC5 catalytic domain in UniProt!"
    hd_cat_st, hd_cat_en = hd_cat_hits[0][0], hd_cat_hits[0][1]

    sin_ent = entries["Sin3b"]
    sin_acc = sin_ent["primaryAccession"]
    sin_seq = sin_ent["sequence"]["value"]
    sin_pah = find_features(sin_ent, ("Domain",), "PAH")
    sin_hid = find_features(sin_ent, ("Region",), "HDAC1")
    sin_st = min(x[0] for x in sin_pah)
    sin_en = max(x[1] for x in (sin_pah + sin_hid))

    lef_ent = entries["Lef1"]
    lef_acc = lef_ent["primaryAccession"]
    lef_seq = lef_ent["sequence"]["value"]
    lef_hmg_hits = find_features(lef_ent, ("DNA binding", "Domain"), "HMG")
    assert lef_hmg_hits, "Could not locate LEF1 HMG box in UniProt!"
    lef_st, lef_en = lef_hmg_hits[0][0], lef_hmg_hits[0][1]

    sox_ent = entries["Sox5"]
    sox_acc = sox_ent["primaryAccession"]
    sox_seq = sox_ent["sequence"]["value"]
    sox_hmg_hits = find_features(sox_ent, ("DNA binding", "Domain"), "HMG")
    sox_cc_hits = [x for x in find_features(sox_ent, ("Coiled coil",)) if x[1] < sox_hmg_hits[0][0]]
    assert sox_hmg_hits, "Could not locate SOX5 HMG box in UniProt!"
    sox_st = sox_cc_hits[-1][0] if sox_cc_hits else sox_hmg_hits[0][0]
    sox_en = sox_hmg_hits[0][1]

    domains = [
        ("ZC4H2_WT",      "Zc4h2",  zc_acc,  1,         len(zc_seq),  zc_seq,                         "Full-length mouse ZC4H2 (res118=Q verified)"),
        ("ZC4H2_Q118X",   "Zc4h2",  zc_acc,  1,         117,          zc_seq[:117],                   "p.Q118X nonsense truncation (keeps aa 1-117)"),
        ("ZC4H2_C_ZF",    "Zc4h2",  zc_acc,  118,       len(zc_seq),  zc_seq[117:],                   "C-terminal C4H2 zinc-finger region (ZF 186-212)"),
        ("RNF220_Core",   "Rnf220", rnf_acc, 220,       len(rnf_seq), rnf_seq[219:],                  "ZC4H2-binding (222-314) + CC (485-513) + RING (514-553)"),
        ("UBE2D1",        "Ube2d1", ube_acc, 1,         len(ube_seq), ube_seq,                        "Full-length E2 ubiquitin-conjugating enzyme (UBC core)"),
        ("HDAC5_Cat",     "Hdac5",  hd_acc,  hd_cat_st, hd_cat_en,    hd_seq[hd_cat_st - 1:hd_cat_en], "UniProt HDAC5 histone deacetylase catalytic domain"),
        ("HDAC5_Reg",     "Hdac5",  hd_acc,  240,       520,          hd_seq[239:520],                "N-term nuclear-export regulatory region (covers S259-S498 motifs)"),
        ("SIN3B_PAH_HID", "Sin3b",  sin_acc, sin_st,    sin_en,       sin_seq[sin_st - 1:sin_en],     "UniProt PAH1-3 + NCOR1/SUDS3/HDAC1-interacting HID"),
        ("LEF1_HMG",      "Lef1",   lef_acc, lef_st,    lef_en,       lef_seq[lef_st - 1:lef_en],     "UniProt LEF1 HMG box DNA-binding domain"),
        ("SOX5_HMG",      "Sox5",   sox_acc, sox_st,    sox_en,       sox_seq[sox_st - 1:sox_en],     "UniProt SOX5 C-term coiled-coil + HMG box"),
    ]

    dom_map = {}
    dom_rows = []
    for name, gene, acc, st, en, seq, note in domains:
        assert len(seq) == (en - st + 1), f"Length mismatch for {name}: {len(seq)} vs {en-st+1}"
        bad = set(seq) - STANDARD_AA
        assert not bad, f"Non-standard amino acids in {name}: {bad}"
        dom_map[name] = seq
        dom_rows.append({
            "domain_name": name,
            "gene_symbol": gene,
            "uniprot_acc": acc,
            "start_res": st,
            "end_res": en,
            "length_aa": len(seq),
            "note": note,
        })
    dom_df = pd.DataFrame(dom_rows)
    dom_csv = OUT_DIR / "01_AF3_Domain_Boundaries.csv"
    dom_df.to_csv(dom_csv, index=False, encoding="utf-8-sig")
    print(f"\n  Saved {dom_csv.name}:", flush=True)
    print(dom_df[["domain_name", "uniprot_acc", "start_res", "end_res", "length_aa"]].to_string(index=False), flush=True)

    # Step 2: Package 7 AlphaFold Server jobs with exact Zn ion counts
    print("\n[2/3] Building AF3_Stage7_Domain_Zn_Batch.json (7 jobs)...", flush=True)
    specs = [
        ("S7_01_ZC4H2_WT_RNF220Core_UBE2D1_Zn",    ["ZC4H2_WT", "RNF220_Core", "UBE2D1"],    4, "WT ubiquitination catalytic ternary complex"),
        ("S7_02_ZC4H2_Q118X_RNF220Core_UBE2D1_Zn", ["ZC4H2_Q118X", "RNF220_Core", "UBE2D1"], 2, "p.Q118X truncation E2-recruitment control"),
        ("S7_03_ZC4H2_CZF_HDAC5Cat_Zn",            ["ZC4H2_C_ZF", "HDAC5_Cat"],              3, "C4H2 ZF + HDAC5 catalytic domain (incl. catalytic Zn)"),
        ("S7_04_ZC4H2_CZF_HDAC5Reg_Zn",            ["ZC4H2_C_ZF", "HDAC5_Reg"],              2, "C4H2 ZF + HDAC5 nuclear-export regulatory region"),
        ("S7_05_ZC4H2_CZF_SIN3B_Zn",               ["ZC4H2_C_ZF", "SIN3B_PAH_HID"],          2, "C4H2 ZF + SIN3B PAH1-3/HID domain"),
        ("S7_06_ZC4H2_CZF_LEF1_Zn",                ["ZC4H2_C_ZF", "LEF1_HMG"],               2, "C4H2 ZF + LEF1 HMG box"),
        ("S7_07_ZC4H2_CZF_SOX5_Zn",                ["ZC4H2_C_ZF", "SOX5_HMG"],               2, "C4H2 ZF + SOX5 CC+HMG box"),
    ]

    jobs = []
    for jname, chain_names, zn_n, purpose in specs:
        seqs_block = [{"proteinChain": {"sequence": dom_map[cn], "count": 1}} for cn in chain_names]
        seqs_block.append({"ion": {"ion": "ZN", "count": int(zn_n)}})
        jobs.append({
            "name": jname,
            "modelSeeds": [],
            "sequences": seqs_block,
            "dialect": "alphafoldserver",
            "version": 1,
        })

    out_json = OUT_DIR / "AF3_Stage7_Domain_Zn_Batch.json"
    out_json.write_text(json.dumps(jobs, indent=2), encoding="utf-8")

    # Step 3: Automated Pre-Upload Validation
    print("\n[3/3] Validating AF3_Stage7_Domain_Zn_Batch.json...", flush=True)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert isinstance(loaded, list) and len(loaded) == 7, "Expected JSON list of 7 jobs!"
    sum_rows = []
    for job, (_, chain_names, zn_n, purpose) in zip(loaded, specs):
        assert job["dialect"] == "alphafoldserver" and job["version"] == 1
        assert isinstance(job["modelSeeds"], list)
        prot_aa = 0
        ion_cnt = 0
        for ent in job["sequences"]:
            if "proteinChain" in ent:
                s = ent["proteinChain"]["sequence"]
                c = int(ent["proteinChain"]["count"])
                assert set(s).issubset(STANDARD_AA), f"Non-standard AA in {job['name']}"
                prot_aa += len(s) * c
            elif "ion" in ent:
                assert ent["ion"]["ion"] == "ZN"
                assert isinstance(ent["ion"]["count"], int) and ent["ion"]["count"] > 0
                ion_cnt += ent["ion"]["count"]
            else:
                raise AssertionError(f"Unexpected entity key in {job['name']}: {ent.keys()}")
        tot_tok = prot_aa + ion_cnt
        assert tot_tok < 5000, f"{job['name']} exceeds 5,000 token limit ({tot_tok})!"
        sum_rows.append({
            "job_name": job["name"],
            "protein_domains": " + ".join(chain_names),
            "protein_aa": prot_aa,
            "zn_count": ion_cnt,
            "total_tokens": tot_tok,
            "under_5000_limit": tot_tok < 5000,
            "purpose": purpose,
        })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT_DIR / "02_AF3_Stage7_Job_Summary.csv", index=False, encoding="utf-8-sig")
    print(sum_df[["job_name", "protein_aa", "zn_count", "total_tokens", "under_5000_limit"]].to_string(index=False), flush=True)
    print(f"\nALL VALIDATED OK: {out_json} ({out_json.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
