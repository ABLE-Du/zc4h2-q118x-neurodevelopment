#!/usr/bin/env python3
"""Audit and render publication panels from Master's thesis Figs. 16-21 raw data."""

from __future__ import annotations

import csv
import re
import struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

RAW_BASE = Path(r"F:\ZC4H2项目\thesis_raw_data_fig16_21\extracted\图16-21原始数据")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\manuscript_molecular_neurobiology\thesis_fig16_21_analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Palette matching commercial delivery system
NAVY = "#1B365D"
TEAL = "#0E7C7B"
CORAL = "#C84B31"
AMBER = "#D97706"
SLATE = "#4A5568"
LIGHT = "#EDF2F7"


# ---------------------------------------------------------------------------
# 1. Master breeding & genotype ledger (ZC4H2小鼠基因型.xlsx)
# ---------------------------------------------------------------------------
def analyze_breeding_ledger() -> pd.DataFrame:
    df = pd.read_excel(RAW_BASE / "ZC4H2小鼠基因型.xlsx", sheet_name="loxp-cre胎鼠")
    records = []
    cur_mom, cur_dad, cur_stage = "", "", ""
    for _, row in df.iterrows():
        mom = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ""
        dad = str(row.iloc[1]).strip() if pd.notna(row.iloc[1]) else ""
        pup = str(row.iloc[2]).strip() if pd.notna(row.iloc[2]) else ""
        if mom:
            cur_mom = mom
        if dad:
            cur_dad = dad
        if pup in ("胎鼠", "新生鼠（即死）", "新生鼠"):
            cur_stage = pup
            continue
        if not pup or pup == "nan":
            continue
        sex = str(row.iloc[3]).strip() if pd.notna(row.iloc[3]) else ""
        allele = str(row.iloc[4]).strip() if pd.notna(row.iloc[4]) else ""
        cre = str(row.iloc[5]).strip() if pd.notna(row.iloc[5]) else ""
        cut = str(row.iloc[6]).strip() if pd.notna(row.iloc[6]) else ""
        if sex not in ("♂", "♀"):
            sex_grp = "Unknown"
        else:
            sex_grp = "M" if sex == "♂" else "F"
        cre_pos = cre.startswith("有")
        cut_pos = cut.startswith("有")
        if sex_grp == "M" and allele == "+/y":
            geno = "Hemi_M (fl/y;Cre+)" if (cre_pos or cut_pos) else "Control_M (fl/y;Cre-)"
        elif sex_grp == "F" and allele == "+/-":
            geno = "Hete_F (fl/wt;Cre+)" if (cre_pos or cut_pos) else "Control_F (fl/wt;Cre-)"
        elif sex_grp == "M" and allele == "-/y":
            geno = "WT_M (wt/y)"
        elif sex_grp == "F" and allele == "-/-":
            geno = "WT_F (wt/wt)"
        else:
            geno = f"Other ({sex_grp},{allele})"
        records.append({
            "pup_id": pup,
            "dam_geno": cur_mom,
            "sire_geno": cur_dad,
            "stage": cur_stage or "胎鼠",
            "sex": sex_grp,
            "allele": allele,
            "cre_expr": cre,
            "recombined": cut,
            "classification": geno,
        })
    rec_df = pd.DataFrame(records)
    summary = (
        rec_df.groupby(["stage", "classification"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["stage", "count"], ascending=[True, False])
    )
    summary.to_csv(OUT_DIR / "01a_Breeding_Genotype_Summary.csv", index=False, encoding="utf-8-sig")
    print("=== BREEDING LEDGER SUMMARY (loxp-cre胎鼠) ===")
    print(f"Total parsed offspring records: {len(rec_df)}")
    print(summary.to_string(index=False))
    return summary


# ---------------------------------------------------------------------------
# 2. Fig. 18 Sanger .ab1 vector chromatograms
# ---------------------------------------------------------------------------
def parse_ab1(path: Path):
    data = path.read_bytes()
    dir_offset = struct.unpack(">I", data[26:30])[0]
    num_elems = struct.unpack(">I", data[18:22])[0]
    tags = {}
    for i in range(num_elems):
        off = dir_offset + i * 28
        name = data[off:off + 4].decode("ascii", errors="ignore")
        num = struct.unpack(">I", data[off + 4:off + 8])[0]
        elem_type = struct.unpack(">H", data[off + 8:off + 10])[0]
        n_items = struct.unpack(">I", data[off + 12:off + 16])[0]
        data_size = struct.unpack(">I", data[off + 16:off + 20])[0]
        data_off = struct.unpack(">I", data[off + 20:off + 24])[0]
        val_bytes = data[off + 20:off + 24] if data_size <= 4 else data[data_off:data_off + data_size]
        tags[(name, num)] = (elem_type, n_items, val_bytes)
    fwo = tags[("FWO_", 1)][2].decode("ascii")
    traces = {}
    for idx, ch in enumerate(fwo):
        _, n, b = tags[("DATA", 9 + idx)]
        traces[ch] = np.array(struct.unpack(">" + "H" * n, b), dtype=float)
    _, _, b_pb = tags[("PBAS", 1)]
    seq = b_pb.decode("ascii", errors="ignore")
    _, n_pl, b_pl = tags[("PLOC", 2)]
    ploc = np.array(struct.unpack(">" + "H" * n_pl, b_pl), dtype=int)
    return seq, ploc, traces


def render_sanger_fig1a() -> None:
    samples = [
        ("WT10T (Control WT)", RAW_BASE / "图18/测序结果/SSH_2601261773(20260127044956543)/成功/WT10T_ZC4H2-F_0126-D150-C10_D09.ab1", "CAA (p.Gln118)"),
        ("ZC89 (Hete_F, fl/wt; Cre+)", RAW_BASE / "图18/测序结果/SSH_2601261773(20260127044956543)/成功/ZC89_ZC4H2-F_0126-D150-G10_H09.ab1", "C/T double peak (het)"),
        ("ZC86 (Hemi_M, fl/y; Cre+)", RAW_BASE / "图18/测序结果/SSH_2601261773(20260127044956543)/成功/ZC86_ZC4H2-F_0126-D150-F10_G09.ab1", "TAA (p.Gln118*)"),
    ]
    base_colors = {"A": "#16A34A", "C": "#2563EB", "G": "#1F2937", "T": "#DC2626"}
    anchor = "CATGACATTGGGCCTG"

    fig, axes = plt.subplots(3, 1, figsize=(7.6, 5.1), sharex=False)
    for ax, (title, ab1_path, tag) in zip(axes, samples):
        seq, ploc, traces = parse_ab1(ab1_path)
        pos = seq.find(anchor)
        assert pos >= 0, f"Anchor not found in {ab1_path.name}"
        c352 = pos + len(anchor)
        lo_idx, hi_idx = c352 - 10, c352 + 10
        x_lo, x_hi = ploc[lo_idx] - 6, ploc[hi_idx] + 6
        x = np.arange(x_lo, x_hi)

        # Highlight c.352C>T site & synonymous KI bases (+3, +5)
        pk0 = ploc[c352]
        ax.axvspan(pk0 - 5.5, pk0 + 5.5, color="#FEE2E2", alpha=0.85, zorder=0)
        for off_s in (3, 5):
            pks = ploc[c352 + off_s]
            ax.axvspan(pks - 4.5, pks + 4.5, color="#DBEAFE", alpha=0.45, zorder=0)

        ymax = 0.0
        for b in ("A", "C", "G", "T"):
            y = traces[b][x_lo:x_hi]
            ymax = max(ymax, y.max())
            ax.plot(x, y, color=base_colors[b], linewidth=1.35, label=b, zorder=2)

        # Base call strip above peaks
        for k in range(lo_idx, hi_idx + 1):
            pk = ploc[k]
            ch = seq[k]
            weight = "bold" if k == c352 else "normal"
            col = base_colors[ch]
            if k == c352 and "Hete_F" in title:
                ax.text(pk, ymax * 1.13, "C/T", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=CORAL)
            else:
                ax.text(pk, ymax * 1.13, ch, ha="center", va="bottom", fontsize=7.8, fontweight=weight, color=col)

        # Codon / site annotation on top panel & bottom panel
        if "WT10T" in title:
            ax.text(pk0, ymax * 1.33, "c.352 (CAA: Gln118)", ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold")
            ax.text((ploc[c352 + 3] + ploc[c352 + 5]) / 2, ymax * 1.33, "KI syn. (+3,+5)", ha="center", va="bottom", fontsize=6.6, color="#1D4ED8")
        elif "ZC86" in title:
            ax.text(pk0, ymax * 1.33, "c.352C>T (TAA: Gln118*)", ha="center", va="bottom", fontsize=7.5, color=CORAL, fontweight="bold")
            ax.text((ploc[c352 + 3] + ploc[c352 + 5]) / 2, ymax * 1.33, "A>C, G>C\n(Arg119Arg)", ha="center", va="bottom", fontsize=6.2, color="#1D4ED8")
        elif "ZC89" in title:
            ax.text(pk0, ymax * 1.33, "c.352C/T (C=402, T=329)", ha="center", va="bottom", fontsize=7.2, color=CORAL, fontweight="bold")

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(-ymax * 0.04, ymax * 1.54)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_title(f"{title}  —  {tag}", loc="left", fontsize=9, fontweight="bold", color=NAVY, pad=3)
        for sp in ("left", "right", "top"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#CBD5E0")

    fig.suptitle("Sanger Verification of Zc4h2 c.352C>T (p.Gln118*) from Raw .ab1 Chromatograms", fontsize=10.5, fontweight="bold", color=NAVY, y=0.99)
    fig.text(0.02, 0.01, "Pink band: c.352C>T (p.Gln118*) mutation site. Light blue bands: synonymous KI design bases (+3 A>C, +5 G>C; Arg119Arg).", fontsize=7.2, color=SLATE)
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    fig.savefig(OUT_DIR / "Fig1A_Sanger_Chromatograms.png", dpi=300)
    fig.savefig(OUT_DIR / "Fig1A_Sanger_Chromatograms.pdf")
    plt.close(fig)
    print("Saved Fig1A_Sanger_Chromatograms.{png,pdf}")


# ---------------------------------------------------------------------------
# 3. Fig. 19 E18.5 embryo & brain morphology with ruler calibration
# ---------------------------------------------------------------------------
def measure_ruler_px_per_mm(img_rgb: np.ndarray, x_search: tuple[int, int], y_search: tuple[int, int], expected_span_cm: float = 2.0) -> tuple[float, int, int]:
    """Detect the thick 0 cm and 2 cm ticks on the vertical ruler by horizontal dark profile."""
    gray = img_rgb.mean(axis=2)
    x0, x1 = x_search
    y0, y1 = y_search
    # Look at horizontal band intensity (dark tick lines have low mean intensity across tick width)
    prof = gray[y0:y1, x0:x1].mean(axis=1)
    # Local minima corresponding to ticks
    thresh = np.percentile(prof, 15)
    minima = []
    for k in range(3, len(prof) - 3):
        if prof[k] < thresh and prof[k] <= prof[k - 1] and prof[k] <= prof[k + 1]:
            if not minima or (k - minima[-1][0]) > 8:
                minima.append((k, prof[k]))
    # Compute pairwise spacings across all detected 1 mm ticks via median diff
    ys = np.array([m[0] for m in minima], dtype=float)
    diffs = np.diff(ys)
    # Keep plausible 1 mm spacings (10-25 px for these 1280x1707 photos)
    mm_diffs = diffs[(diffs > 10) & (diffs < 25)]
    px_per_mm = float(np.median(mm_diffs))
    y_top_tick = int(y0 + ys[0])
    y_bot_tick = int(y0 + ys[-1])
    return px_per_mm, y_top_tick, y_bot_tick


def measure_embryo_vertical_span(img_rgb: np.ndarray, x_roi: tuple[int, int], y_roi: tuple[int, int]) -> tuple[int, int]:
    """Segment pink embryo body against white background paper."""
    sub = img_rgb[y_roi[0]:y_roi[1], x_roi[0]:x_roi[1]].astype(float)
    # White paper has high G and B relative to R; pink embryo has low G relative to R
    r_minus_g = sub[:, :, 0] - sub[:, :, 1]
    sat = sub.max(axis=2) - sub.min(axis=2)
    mask = (r_minus_g > 18) & (sat > 22)
    row_counts = mask.sum(axis=1)
    active = np.where(row_counts >= 12)[0]
    return int(y_roi[0] + active[0]), int(y_roi[0] + active[-1])


def render_morphology_fig1b() -> pd.DataFrame:
    # Careful per-image ROIs read directly from _ruler_calib_check.png
    embryo_specs = [
        ("Control_M (ZC85)", "ZC85.jpg", (575, 628), (685, 995), (655, 865), (660, 1020), TEAL),
        ("Hemi_M (ZC87)",    "ZC87.jpg", (535, 588), (740, 1030), (660, 865), (720, 1055), CORAL),
        ("Control_F (ZC82)", "ZC82.jpg", (570, 623), (645, 970), (665, 905), (645, 1045), NAVY),
        ("Hete_F (ZC77)",    "ZC77.jpg", (455, 510), (445, 905), (590, 825), (455, 880), AMBER),
    ]
    brain_specs = [
        ("Control_M Brain (ZC85)", "ZC85-脑.jpg", (585, 642), (555, 940), (705, 845), (540, 740)),
        ("Hemi_M Brain (ZC87)",    "ZC87-脑.jpg", (540, 598), (630, 960), (770, 910), (640, 825)),
        ("Control_F Brain (ZC82)", "ZC82（脑）.jpg", (545, 602), (510, 920), (655, 800), (575, 765)),
        ("Hete_F Brain (ZC77)",    "ZC77（脑）.jpg", (590, 648), (610, 960), (685, 845), (630, 845)),
    ]

    # Measure ruler-calibrated embryo CRL and brain AP length
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 6.2))
    target_mm_h = 26.0  # unified display height in mm for embryos
    brain_mm_h = 12.0   # unified display height in mm for brains

    for j, (label, fn, xr, yr, xe, ye, col) in enumerate(embryo_specs):
        im = np.array(Image.open(RAW_BASE / "图19" / fn))
        px_mm, yt, yb = measure_ruler_px_per_mm(im, xr, yr)
        y_top, y_bot = measure_embryo_vertical_span(im, xe, ye)
        crl_mm = (y_bot - y_top) / px_mm
        rows.append({
            "sample_id": fn.replace(".jpg", ""),
            "genotype": label.split(" (")[0],
            "structure": "E18.5 whole embryo (CRL, n=1 photo)",
            "px_per_mm": round(px_mm, 3),
            "length_px": int(y_bot - y_top),
            "length_mm": round(crl_mm, 2),
        })
        # Unified mm-scaled crop centered on embryo
        cy = (y_top + y_bot) / 2
        cx = (xe[0] + xe[1]) / 2
        half_h = (target_mm_h / 2) * px_mm
        half_w = half_h * 0.85
        ax = axes[0, j]
        ax.imshow(im)
        ax.set_xlim(cx - half_w, cx + half_w)
        ax.set_ylim(cy + half_h, cy - half_h)
        # Crown-rump measurement brackets
        ax.axhline(y_top, color=col, linestyle="--", linewidth=0.9, alpha=0.85)
        ax.axhline(y_bot, color=col, linestyle="--", linewidth=0.9, alpha=0.85)
        # 5 mm scale bar at bottom-left
        sb_x0 = cx - half_w + 1.0 * px_mm
        sb_y = cy + half_h - 1.3 * px_mm
        ax.plot([sb_x0, sb_x0 + 5.0 * px_mm], [sb_y, sb_y], color="white", linewidth=3.2)
        ax.plot([sb_x0, sb_x0 + 5.0 * px_mm], [sb_y, sb_y], color="black", linewidth=1.6)
        ax.text(sb_x0 + 2.5 * px_mm, sb_y - 0.5 * px_mm, "5 mm", ha="center", va="bottom", fontsize=6.8, color="black",
                bbox=dict(boxstyle="round,pad=0.1", facecolor="white", alpha=0.75, edgecolor="none"))
        ax.set_title(f"{label}\nCRL = {crl_mm:.1f} mm*", fontsize=8.5, fontweight="bold", color=col, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])

    for j, (label, fn, xr, yr, xb, yb_roi) in enumerate(brain_specs):
        im = np.array(Image.open(RAW_BASE / "图19" / fn))
        px_mm, _, _ = measure_ruler_px_per_mm(im, xr, yr)
        # Segment pale pink brain tissue (exclude dark metallic forceps tip)
        sub = im[yb_roi[0]:yb_roi[1], xb[0]:xb[1]].astype(float)
        r_m_g = sub[:, :, 0] - sub[:, :, 1]
        r_m_b = sub[:, :, 0] - sub[:, :, 2]
        luma = sub.mean(axis=2)
        mask = (r_m_g > 10) & (r_m_b > 12) & (luma > 95)
        rc = mask.sum(axis=1)
        act = np.where(rc >= 10)[0]
        by_top, by_bot = int(yb_roi[0] + act[0]), int(yb_roi[0] + act[-1])
        ap_mm = (by_bot - by_top) / px_mm
        rows.append({
            "sample_id": fn.replace(".jpg", ""),
            "genotype": label.split(" Brain")[0],
            "structure": "E18.5 brain AP (n=1 photo)",
            "px_per_mm": round(px_mm, 3),
            "length_px": int(by_bot - by_top),
            "length_mm": round(ap_mm, 2),
        })
        # Center on true segmented brain centroid horizontally and vertically
        ys_m, xs_m = np.where(mask)
        cy = float(yb_roi[0] + np.mean(ys_m))
        cx = float(xb[0] + np.mean(xs_m))
        # Clamp cx/cy safely for ZC77 near right edge? Just keep exact mm window
        half_h = (brain_mm_h / 2) * px_mm
        half_w = half_h * 0.85
        ax = axes[1, j]
        ax.imshow(im)
        ax.set_xlim(cx - half_w, cx + half_w)
        ax.set_ylim(cy + half_h, cy - half_h)
        sb_x0 = cx - half_w + 0.7 * px_mm
        sb_y = cy + half_h - 0.8 * px_mm
        ax.plot([sb_x0, sb_x0 + 3.0 * px_mm], [sb_y, sb_y], color="white", linewidth=3.0)
        ax.plot([sb_x0, sb_x0 + 3.0 * px_mm], [sb_y, sb_y], color="black", linewidth=1.5)
        ax.text(sb_x0 + 1.5 * px_mm, sb_y - 0.35 * px_mm, "3 mm", ha="center", va="bottom", fontsize=6.6, color="black",
                bbox=dict(boxstyle="round,pad=0.1", facecolor="white", alpha=0.75, edgecolor="none"))
        ax.set_title(f"{label}\nAP ≈ {ap_mm:.1f} mm*", fontsize=8.0, fontweight="bold", color=NAVY, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Representative E18.5 Embryo and Brain Morphology (Matched mm Scale)", fontsize=10.5, fontweight="bold", color=NAVY, y=0.98)
    fig.text(0.02, 0.012, "*Representative single-embryo ruler-calibrated measurements (n = 1 photographed littermate per genotype; no inferential p-value).", fontsize=7.3, color=SLATE)
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(OUT_DIR / "Fig1B_E185_Morphology.png", dpi=300)
    fig.savefig(OUT_DIR / "Fig1B_E185_Morphology.pdf")
    plt.close(fig)

    mdf = pd.DataFrame(rows)
    mdf.to_csv(OUT_DIR / "01b_Fig19_Morphology_Measurements.csv", index=False, encoding="utf-8-sig")
    print("\n=== FIG 19 RULER-CALIBRATED MEASUREMENTS (n=1/group) ===")
    print(mdf.to_string(index=False))
    return mdf


# ---------------------------------------------------------------------------
# 4. Fig. 20 E18.5 Brain Zc4h2 RT-qPCR (BOTH groupings transparently!)
# ---------------------------------------------------------------------------
def analyze_qpcr_fig20() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_excel(RAW_BASE / "图20/结果分析.xls", sheet_name="Sheet1")
    raw = df.iloc[:, :7].dropna(subset=["基因"]).copy()
    raw["编号"] = raw["编号"].astype(str).str.strip()
    raw["Ct"] = raw["Ct"].astype(float)

    # Master genotype mapping from ZC4H2小鼠基因型.xlsx
    master_map = {
        "60": ("Control_M", "M", "Control_M"),
        "63": ("Control_M", "M", "Control_M"),
        "68": ("Control_M", "M", "Control_M"),
        "56": ("Hemi_M", "M", "Hemi_M"),
        "61": ("Hemi_M", "M", "Hemi_M"),
        "65": ("Hemi_M", "M", "Hemi_M"),
        "73": ("Hemi_M", "M", "Hete_F"),  # DISCREPANCY: master xlsx=♂+/y Cre+, xls=+/-(有)
        "57": ("Control_F", "F", "Control_F"),
        "62": ("Control_F", "F", "Control_F"),
        "66": ("Control_F", "F", "Control_F"),
        "67": ("Hete_F", "F", "Hete_F"),
        "70": ("Hete_F", "F", "Hete_F"),
    }

    tidy_rows = []
    for sid, (g_primary, sex_primary, g_excel) in master_map.items():
        sub = raw[raw["编号"] == sid]
        g_cts = sub[sub["基因"] == "GAPDH"]["Ct"].tolist()
        z_cts = sub[sub["基因"] == "zc4h2"]["Ct"].tolist()
        # Exclude Sample 62 technical outlier (16.433 matches GAPDH 16.207; already excluded in thesis Excel)
        excluded_note = ""
        if sid == "62":
            z_clean = [c for c in z_cts if c > 19.0]
            excluded_note = "Excluded zc4h2 well Ct=16.433 (pipetting outlier matching GAPDH Ct=16.207)"
        else:
            z_clean = z_cts
        g_mean = float(np.mean(g_cts))
        z_mean = float(np.mean(z_clean))
        d_ct = z_mean - g_mean
        tidy_rows.append({
            "sample_id": sid,
            "group_primary_genotype_verified": g_primary,
            "group_sensitivity_original_xls": g_excel,
            "sex_genotype_xlsx": sex_primary,
            "gapdh_ct_mean": round(g_mean, 4),
            "zc4h2_ct_mean": round(z_mean, 4),
            "delta_ct": round(d_ct, 4),
            "n_zc4h2_tech_used": len(z_clean),
            "qc_note": excluded_note or ("Genotype/sex discrepancy: xlsx=M fl/y Cre+, xls=F +/- Cre+" if sid == "73" else "OK"),
        })

    tdf = pd.DataFrame(tidy_rows)
    ctrl_m_dct = tdf[tdf["group_primary_genotype_verified"] == "Control_M"]["delta_ct"].mean()
    tdf["ddct_vs_CtrlM"] = (tdf["delta_ct"] - ctrl_m_dct).round(4)
    tdf["rel_expr_vs_CtrlM"] = np.power(2.0, -tdf["ddct_vs_CtrlM"]).round(4)
    tdf.to_csv(OUT_DIR / "02_qPCR_tidy.csv", index=False, encoding="utf-8-sig")

    # Compute exact stats under BOTH groupings
    stat_rows = []
    for scheme, gcol in (
        ("Primary_Genotype_Verified_n4_3_2_3", "group_primary_genotype_verified"),
        ("Sensitivity_Original_Excel_n3_3_3_3", "group_sensitivity_original_xls"),
    ):
        for gname in ("Control_M", "Hemi_M", "Control_F", "Hete_F"):
            vals = tdf[tdf[gcol] == gname]["rel_expr_vs_CtrlM"].values
            stat_rows.append({
                "scheme": scheme,
                "comparison_or_group": gname,
                "n": len(vals),
                "mean": round(float(np.mean(vals)), 4),
                "sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                "median": round(float(np.median(vals)), 4),
                "iqr": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 4),
                "fold_change": None,
                "welch_t_p": None,
                "student_t_p": None,
                "mwu_p": None,
            })
        for ga, gb in (("Hemi_M", "Control_M"), ("Hete_F", "Control_F"), ("Hemi_M", "Hete_F")):
            va = tdf[tdf[gcol] == ga]["rel_expr_vs_CtrlM"].values
            vb = tdf[tdf[gcol] == gb]["rel_expr_vs_CtrlM"].values
            fc = float(np.mean(va) / np.mean(vb))
            _, wp = stats.ttest_ind(va, vb, equal_var=False)
            _, sp = stats.ttest_ind(va, vb, equal_var=True)
            _, mp = stats.mannwhitneyu(va, vb, alternative="two-sided")
            stat_rows.append({
                "scheme": scheme,
                "comparison_or_group": f"{ga}_vs_{gb}",
                "n": f"{len(va)}v{len(vb)}",
                "mean": round(float(np.mean(va)), 4),
                "sd": round(float(np.mean(vb)), 4),
                "median": None,
                "iqr": None,
                "fold_change": round(fc, 4),
                "welch_t_p": float(wp),
                "student_t_p": float(sp),
                "mwu_p": float(mp),
            })

    sdf = pd.DataFrame(stat_rows)
    sdf.to_csv(OUT_DIR / "01_Thesis_Ch4_Recomputed_Stats.csv", index=False, encoding="utf-8-sig")
    print("\n=== FIG 20 RT-qPCR RECOMPUTED STATS (NORMALIZED TO Control_M = 1.00) ===")
    print(sdf.to_string(index=False))

    # Plot Primary Genotype-Verified grouping with transparent annotation for Sample 73
    order = ["Control_M", "Hemi_M", "Control_F", "Hete_F"]
    labels = ["Control_M\n(n=3)", "Hemi_M\n(n=4)", "Control_F\n(n=3)", "Hete_F\n(n=2)"]
    colors = [TEAL, CORAL, NAVY, AMBER]

    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    rng = np.random.default_rng(42)
    means, sds = [], []
    for idx, g in enumerate(order):
        sub = tdf[tdf["group_primary_genotype_verified"] == g]
        vals = sub["rel_expr_vs_CtrlM"].values
        m = float(np.mean(vals))
        s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        means.append(m)
        sds.append(s)
        ax.bar(idx, m, width=0.58, color=colors[idx], alpha=0.30, edgecolor=colors[idx], linewidth=1.5, zorder=2)
        ax.errorbar(idx, m, yerr=s, fmt="none", ecolor=colors[idx], elinewidth=1.4, capsize=4.5, zorder=3)
        for j, (_, r) in enumerate(sub.iterrows()):
            jx = idx + (j - (len(sub) - 1) / 2.0) * 0.11
            if r["sample_id"] == "73":
                # Distinct hollow diamond for Sample 73 to flag xlsx vs xls discrepancy transparently
                ax.scatter(jx, r["rel_expr_vs_CtrlM"], s=58, marker="D", facecolors="white", edgecolors=CORAL, linewidths=1.8, zorder=5)
                ax.text(jx + 0.13, r["rel_expr_vs_CtrlM"] + 0.01, "#73†", fontsize=6.6, color=CORAL, va="center")
            else:
                ax.scatter(jx, r["rel_expr_vs_CtrlM"], s=44, color=colors[idx], edgecolors="white", linewidths=0.7, zorder=4)

    # Exact Welch t-test brackets
    row_male = sdf[(sdf["scheme"] == "Primary_Genotype_Verified_n4_3_2_3") & (sdf["comparison_or_group"] == "Hemi_M_vs_Control_M")].iloc[0]
    p_male = float(row_male["welch_t_p"])
    fc_male = float(row_male["fold_change"])
    p_fem = float(sdf[(sdf["scheme"] == "Primary_Genotype_Verified_n4_3_2_3") & (sdf["comparison_or_group"] == "Hete_F_vs_Control_F")]["welch_t_p"].iloc[0])

    def bracket(x1, x2, y, txt):
        ax.plot([x1, x1, x2, x2], [y - 0.06, y, y, y - 0.06], color="#1A202C", linewidth=1.1)
        ax.text((x1 + x2) / 2, y + 0.04, txt, ha="center", va="bottom", fontsize=7.6, color="#1A202C", fontweight="bold")

    bracket(0, 1, 1.33, f"Welch p = {p_male:.4f}\n(-{(1.0 - fc_male) * 100:.1f}%)")
    bracket(2, 3, 2.06, f"Welch p = {p_fem:.3f} (ns)")

    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=8.4, fontweight="bold")
    ax.set_ylabel("Relative Zc4h2 mRNA (normalized to Control_M = 1.00)", fontsize=8.8)
    ax.set_ylim(0, 2.38)
    ax.axhline(1.0, color="#CBD5E0", linestyle=":", linewidth=1.0, zorder=1)
    ax.set_title("E18.5 Mouse Brain Zc4h2 RT-qPCR (Thesis Fig. 20)", fontsize=10, fontweight="bold", color=NAVY, pad=8)
    fig.text(
        0.5, 0.012,
        "†Sample #73: master genotype xlsx = M (fl/y; Cre+), original qPCR xls = F (fl/wt; Cre+).\n"
        "Sample #62 technical pipetting outlier (Ct = 16.43, matching GAPDH 16.21) excluded.",
        ha="center", va="bottom", fontsize=6.4, color=SLATE,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.98])
    fig.savefig(OUT_DIR / "Fig1C_E185_Brain_qPCR.png", dpi=300)
    fig.savefig(OUT_DIR / "Fig1C_E185_Brain_qPCR.pdf")
    plt.close(fig)
    print("Saved Fig1C_E185_Brain_qPCR.{png,pdf}")
    return tdf, sdf


# ---------------------------------------------------------------------------
# 5. Fig. 21 E18.5 Brain ZC4H2 Western Blot (unsaturated zc4h2-8.20-2 + β-actin!)
# ---------------------------------------------------------------------------
def render_wb_fig1c() -> pd.DataFrame:
    zc_path = RAW_BASE / "图21/2024-8-20/zc4h2-8.20-2 2024.08.20_14.59.13_Ch/zc4h2-8.20-2 2024.08.20_14.59.13_Ch+Marker.jpg"
    ba_path = RAW_BASE / "图21/ZC4H2/b-actin-8.21 2024.08.21_14.26.06_Ch/b-actin-8.21 2024.08.21_14.26.06_Ch+Marker.jpg"

    zc_df = pd.read_csv(RAW_BASE / "图21/2024-8-20/Results.csv")
    ba_df = pd.read_csv(RAW_BASE / "图21/ZC4H2/b-actin-8.21 2024.08.21_14.26.06_Ch/Results.csv")
    lanes = ["WT-M", "WT-F", "Hemi_M", "Control_M", "Hete_F", "Control_F"]
    zc_int = zc_df["IntDen"].astype(float).values
    ba_int = ba_df["IntDen"].astype(float).values
    ratio = zc_int / ba_int
    norm = ratio / ratio[0]
    wdf = pd.DataFrame({
        "lane": range(1, 7),
        "group": lanes,
        "zc4h2_IntDen_raw": zc_int,
        "beta_actin_IntDen_raw": ba_int,
        "ZC4H2_over_beta_actin": np.round(ratio, 6),
        "normalized_to_WT_M": np.round(norm, 6),
        "n_replicates": 1,
    })
    wdf.to_csv(OUT_DIR / "03_WB_densitometry.csv", index=False, encoding="utf-8-sig")
    print("\n=== FIG 21 WB DENSITOMETRY (β-actin loading control, n=1/lane) ===")
    print(wdf.to_string(index=False))

    # Crop blot strips cleanly from unsaturated JPGs (showing ladder on left + all 6 lanes)
    zc_im = np.array(Image.open(zc_path))
    ba_im = np.array(Image.open(ba_path))
    # Rotate very slightly to level horizontal bands (-2.3 deg for zc4h2-8.20-2)
    zc_rot = np.array(Image.fromarray(zc_im).rotate(-2.4, resample=Image.BICUBIC, fillcolor=(245, 245, 245)))

    # Tight crops around ladder + 6 lanes (verified visually)
    zc_crop = zc_rot[715:905, 165:795]
    ba_crop = ba_im[695:855, 175:805]

    fig = plt.figure(figsize=(7.0, 4.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 0.95, 1.55], hspace=0.45)

    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(zc_crop)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_ylabel("ZC4H2\n(~25 kDa)", fontsize=8.2, fontweight="bold", color=NAVY, rotation=0, labelpad=46, va="center")
    ax1.text(zc_crop.shape[1] + 8, 66, "← * non-spec.", fontsize=6.8, color=SLATE, va="center")
    ax1.text(zc_crop.shape[1] + 8, 108, "← ZC4H2", fontsize=7.5, color=CORAL, fontweight="bold", va="center")
    ax1.set_title("E18.5 Mouse Brain Western Blot (Unsaturated Exposure; n = 1/group)", fontsize=9.8, fontweight="bold", color=NAVY, pad=22)
    # Exact lane centers (measured across the 6 vertical band profiles)
    lane_labels_short = ["WT-M", "WT-F", "Hemi_M", "Ctrl_M", "Hete_F", "Ctrl_F"]
    lane_xs = np.linspace(125, 560, 6)
    for lx, lnm in zip(lane_xs, lane_labels_short):
        ax1.text(lx, -7, lnm, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=(CORAL if lnm == "Hemi_M" else "#1A202C"))

    ax2 = fig.add_subplot(gs[1])
    ax2.imshow(ba_crop)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_ylabel("β-actin\n(~42 kDa)", fontsize=8.2, fontweight="bold", color=NAVY, rotation=0, labelpad=46, va="center")

    ax3 = fig.add_subplot(gs[2])
    bcols = ["#64748B", "#94A3B8", CORAL, TEAL, AMBER, NAVY]
    bars = ax3.bar(range(6), norm, width=0.56, color=bcols, alpha=0.82, edgecolor="#1A202C", linewidth=0.7)
    for idx, v in enumerate(norm):
        ax3.text(idx, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1A202C")
    ax3.set_xticks(range(6))
    ax3.set_xticklabels(lanes, fontsize=8.0, fontweight="bold")
    ax3.set_ylabel("ZC4H2 / β-actin\n(rel. to WT-M)", fontsize=8.0)
    ax3.set_ylim(0, 1.24)
    ax3.set_title("Single-Blot Relative Densitometry (Thesis Fig. 21; raw Results.csv, no p-value)", fontsize=8.3, color=SLATE, pad=4)

    plt.subplots_adjust(left=0.16, right=0.83, top=0.88, bottom=0.09)
    fig.savefig(OUT_DIR / "Fig1C_E185_Brain_WB.png", dpi=300)
    fig.savefig(OUT_DIR / "Fig1C_E185_Brain_WB.pdf")
    plt.close(fig)
    print("Saved Fig1C_E185_Brain_WB.{png,pdf}")
    return wdf


if __name__ == "__main__":
    analyze_breeding_ledger()
    render_sanger_fig1a()
    render_morphology_fig1b()
    analyze_qpcr_fig20()
    render_wb_fig1c()
    print("\nALL THESIS FIG 16-21 ANALYSES AND PANELS COMPLETE.")
