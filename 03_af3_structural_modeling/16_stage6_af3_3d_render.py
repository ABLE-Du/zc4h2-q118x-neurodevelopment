"""Stage 6D: Publication-Grade WebGL 3D Molecular Rendering of AlphaFold 3 Complexes
using locally cached 3Dmol.js + headless Microsoft Edge (SwiftShader WebGL),
Kabsch SVD coiled-coil superposition, and 300 DPI Matplotlib panel assembly."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image

AF3_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage5_validation_and_af3\af3_analysis")
EXT_DIR = AF3_DIR / "extracted"
OUT_DIR = AF3_DIR / "renders_3d"
CONTACTS_CSV = AF3_DIR / "03_AF3_Interface_Contacts.csv"
EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CIF_WT = EXT_DIR / "zc4h2_wt_rnf220_hdac5_mouse" / "fold_zc4h2_wt_rnf220_hdac5_mouse_model_0.cif"
CIF_Q118X = EXT_DIR / "zc4h2_q118x_rnf220_hdac5_mouse" / "fold_zc4h2_q118x_rnf220_hdac5_mouse_model_0.cif"

JS_URLS = [
    "https://3dmol.org/build/3Dmol-min.js",
    "https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.4.2/3Dmol-min.js",
    "https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js",
]

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def ensure_3dmol_js() -> Path:
    js_path = OUT_DIR / "3Dmol-min.js"
    if js_path.exists() and js_path.stat().st_size > 100_000:
        return js_path
    for url in JS_URLS:
        try:
            print(f"Downloading 3Dmol.js from {url}...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            if len(data) > 100_000:
                js_path.write_bytes(data)
                print(f"  Saved {js_path.name} ({len(data)/1024:.0f} KB)", flush=True)
                return js_path
        except Exception as e:
            print(f"  Failed {url}: {e}", flush=True)
    raise RuntimeError("Could not download 3Dmol-min.js from any mirror.")


def parse_mmcif_atoms(cif_path: Path) -> list[dict]:
    """Minimal pure-Python mmCIF _atom_site parser."""
    cols = []
    atoms = []
    in_atom_loop = False
    reading_cols = False
    with open(cif_path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s == "loop_":
                cols = []
                in_atom_loop = False
                reading_cols = True
                continue
            if reading_cols and s.startswith("_atom_site."):
                cols.append(s.split(".", 1)[1])
                in_atom_loop = True
                continue
            if reading_cols and not s.startswith("_"):
                reading_cols = False
            if in_atom_loop:
                if not s or s.startswith("#") or s.startswith("loop_") or s.startswith("_"):
                    if atoms:
                        break
                    continue
                parts = s.split()
                if len(parts) < len(cols):
                    continue
                if parts[0] not in ("ATOM", "HETATM"):
                    continue
                rec = dict(zip(cols, parts))
                atoms.append({
                    "id": int(rec["id"]),
                    "elem": rec["type_symbol"],
                    "atom": rec["label_atom_id"],
                    "resname": rec["label_comp_id"],
                    "chain": rec["label_asym_id"],
                    "resseq": int(rec["label_seq_id"]),
                    "x": float(rec["Cartn_x"]),
                    "y": float(rec["Cartn_y"]),
                    "z": float(rec["Cartn_z"]),
                    "bfac": float(rec["B_iso_or_equiv"]),
                })
    return atoms


def get_ca_map(atoms: list[dict], chain: str, res_min: int, res_max: int) -> dict[int, np.ndarray]:
    out = {}
    for a in atoms:
        if a["chain"] == chain and a["atom"] == "CA" and res_min <= a["resseq"] <= res_max:
            out[a["resseq"]] = np.array([a["x"], a["y"], a["z"]], dtype=np.float64)
    return out


def kabsch_transform(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Find optimal R, centroids so (P - cp) @ R + cq ~= Q. Returns (cp, R, cq, rmsd)."""
    cp = P.mean(axis=0)
    cq = Q.mean(axis=0)
    Pc = P - cp
    Qc = Q - cq
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt
    rmsd = float(np.sqrt(np.mean(np.sum((Pc @ R - Qc) ** 2, axis=1))))
    return cp, R, cq, rmsd


def apply_transform(atoms: list[dict], cp: np.ndarray, R: np.ndarray, cq: np.ndarray) -> list[dict]:
    coords = np.array([[a["x"], a["y"], a["z"]] for a in atoms], dtype=np.float64)
    new_c = (coords - cp) @ R + cq
    out = []
    for a, nc in zip(atoms, new_c):
        b = dict(a)
        b["x"], b["y"], b["z"] = float(nc[0]), float(nc[1]), float(nc[2])
        out.append(b)
    return out


def orient_canonical_frame(atoms: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Compute canonical (center, R) so the ZC4H2-RNF220 coiled-coil axis lies along X
    and ZC4H2 sits cleanly above RNF220 along +Y for zero-occlusion textbook viewing."""
    a_ca = get_ca_map(atoms, "A", 7, 58)
    b_ca = {**get_ca_map(atoms, "B", 222, 252), **get_ca_map(atoms, "B", 298, 316)}
    pa = np.array(list(a_ca.values()))
    pb = np.array(list(b_ca.values()))
    bundle = np.vstack([pa, pb])
    center = bundle.mean(axis=0)
    # Principal axis (longest helix direction -> X)
    _, _, vt = np.linalg.svd(bundle - center)
    x_axis = vt[0]
    # Make N->C direction of ZC4H2 (res 7 -> 58) point left->right (+X)
    if np.dot(a_ca[58] - a_ca[7], x_axis) < 0:
        x_axis = -x_axis
    # Orthogonalize chain-separation vector (A above B -> +Y)
    sep = pa.mean(axis=0) - pb.mean(axis=0)
    y_axis = sep - np.dot(sep, x_axis) * x_axis
    y_axis /= np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])
    return center, R


def atoms_to_pdb_str(atoms: list[dict], chain_ranges: dict[str, list[tuple[int, int]]] | None = None) -> str:
    lines = []
    idx = 1
    for a in atoms:
        if chain_ranges is not None:
            ch = a["chain"]
            if ch not in chain_ranges:
                continue
            r = a["resseq"]
            if not any(lo <= r <= hi for lo, hi in chain_ranges[ch]):
                continue
        aname = a["atom"]
        aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:4s}"
        lines.append(
            f"ATOM  {idx % 100000:5d} {aname_fmt} {a['resname']:>3s} {a['chain']:1s}{a['resseq']:4d}    "
            f"{a['x']:8.3f}{a['y']:8.3f}{a['z']:8.3f}  1.00{a['bfac']:6.2f}          {a['elem']:>2s}"
        )
        idx += 1
    lines.append("END")
    return "\n".join(lines)


def get_atom_xyz(atoms: list[dict], chain: str, resseq: int, prefer_atom: str = "CB") -> list[float] | None:
    ca = None
    for a in atoms:
        if a["chain"] == chain and a["resseq"] == resseq:
            if a["atom"] == prefer_atom:
                return [round(a["x"], 3), round(a["y"], 3), round(a["z"], 3)]
            if a["atom"] == "CA":
                ca = [round(a["x"], 3), round(a["y"], 3), round(a["z"], 3)]
    return ca


def write_render_html(html_path: Path, pdb_text: str, script_body: str, width: int = 1600, height: int = 1200) -> None:
    pdb_json = json.dumps(pdb_text)
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body {{ margin: 0; padding: 0; width: {width}px; height: {height}px; background: #ffffff; overflow: hidden; }}
  #viewer {{ width: {width}px; height: {height}px; position: relative; background: #ffffff; }}
</style>
<script src="3Dmol-min.js"></script>
</head>
<body>
<div id="viewer"></div>
<script>
const pdbData = {pdb_json};
const viewer = $3Dmol.createViewer(document.getElementById("viewer"), {{
  backgroundColor: "white",
  antialias: true,
  preserveDrawingBuffer: true
}});
viewer.addModel(pdbData, "pdb");
{script_body}
viewer.render();
</script>
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")


def screenshot_html(html_path: Path, png_path: Path, width: int = 1600, height: int = 1200) -> None:
    url = html_path.resolve().as_uri()
    cmd = [
        EDGE_EXE,
        "--headless=new",
        "--disable-gpu-sandbox",
        "--enable-webgl",
        "--enable-unsafe-swiftshader",
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--ignore-gpu-blocklist",
        "--allow-file-access-from-files",
        "--hide-scrollbars",
        f"--window-size={width},{height}",
        "--force-device-scale-factor=2",
        "--virtual-time-budget=6000",
        f"--screenshot={png_path}",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if not png_path.exists() or png_path.stat().st_size < 1000:
        raise RuntimeError(f"Edge screenshot failed for {png_path}: rc={res.returncode} stderr={res.stderr[:400]}")
    im = np.asarray(Image.open(png_path).convert("RGB"))
    std = float(im.std())
    print(f"  Rendered {png_path.name} ({im.shape[1]}x{im.shape[0]}, {png_path.stat().st_size/1024:.0f} KB, pixel_std={std:.1f})", flush=True)
    if std < 4.0:
        raise RuntimeError(f"Screenshot {png_path.name} appears blank (pixel_std={std:.2f})!")


def crop_and_fit_aspect(png_path: Path, target_aspect: float = 4.0 / 3.0, pad: int = 36) -> np.ndarray:
    """Crop excess white margin then gently center on a uniform white canvas for aligned 2x2 borders."""
    im = np.asarray(Image.open(png_path).convert("RGB"))
    mask = np.any(im < 248, axis=2)
    if np.any(mask):
        ys, xs = np.where(mask)
        y0, y1 = max(0, int(ys.min()) - pad), min(im.shape[0], int(ys.max()) + pad)
        x0, x1 = max(0, int(xs.min()) - pad), min(im.shape[1], int(xs.max()) + pad)
        im = im[y0:y1, x0:x1]
    h, w = im.shape[:2]
    cur = w / max(h, 1)
    if cur < target_aspect:
        nw = int(round(h * target_aspect))
        canvas = np.full((h, nw, 3), 255, dtype=np.uint8)
        ox = (nw - w) // 2
        canvas[:, ox:ox + w] = im
    else:
        nh = int(round(w / target_aspect))
        canvas = np.full((nh, w, 3), 255, dtype=np.uint8)
        oy = (nh - h) // 2
        canvas[oy:oy + h, :] = im
    return canvas


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_3dmol_js()

    print("[1/4] Parsing mmCIF files & computing Kabsch SVD canonical alignment...", flush=True)
    wt_raw = parse_mmcif_atoms(CIF_WT)
    mut_raw = parse_mmcif_atoms(CIF_Q118X)
    print(f"  Parsed atoms: WT={len(wt_raw):,}, Q118X={len(mut_raw):,}", flush=True)

    # Orient WT into canonical textbook frame (ZC4H2-RNF220 coiled-coil along X, A above B)
    c_wt, R_wt = orient_canonical_frame(wt_raw)
    wt_al = apply_transform(wt_raw, c_wt, R_wt, np.zeros(3))

    # Kabsch-align Q118X onto oriented WT using ZC4H2 coiled-coil aa 7-58
    wt_cc = get_ca_map(wt_al, "A", 7, 58)
    mut_cc = get_ca_map(mut_raw, "A", 7, 58)
    common = sorted(set(wt_cc) & set(mut_cc))
    P = np.array([mut_cc[r] for r in common])
    Q = np.array([wt_cc[r] for r in common])
    cp, R_m, cq, rmsd = kabsch_transform(P, Q)
    mut_al = apply_transform(mut_raw, cp, R_m, cq)
    print(f"  Kabsch RMSD (Q118X vs WT coiled-coil aa 7-58, n={len(common)} CA): {rmsd:.3f} A", flush=True)

    # Interface crop definitions for Panels B/C/D (exact same camera!)
    crop_wt = {"A": [(1, 224)], "B": [(215, 325)]}
    crop_mut = {"A": [(1, 117)], "B": [(215, 325)]}
    pdb_wt_full = atoms_to_pdb_str(wt_al)
    pdb_wt_if = atoms_to_pdb_str(wt_al, crop_wt)
    pdb_mut_if = atoms_to_pdb_str(mut_al, crop_mut)

    # Build top-5 contact cylinders & labels for WT and Q118X
    cdf = pd.read_csv(CONTACTS_CSV)
    def build_contact_js(atoms: list[dict], job_name: str, limit: int = 6) -> str:
        sub = cdf[(cdf["job_name"] == job_name) & (cdf["protein_2"] == "RNF220")].head(limit)
        lines = []
        used_a, used_b = set(), set()
        for _, r in sub.iterrows():
            r1, r2 = int(r["res_1"]), int(r["res_2"])
            p1 = get_atom_xyz(atoms, "A", r1, "CB")
            p2 = get_atom_xyz(atoms, "B", r2, "CB")
            if p1 and p2:
                # Draw stick + dashed magenta contact cylinder
                lines.append(f'viewer.addCylinder({{start:{{x:{p1[0]},y:{p1[1]},z:{p1[2]}}},end:{{x:{p2[0]},y:{p2[1]},z:{p2[2]}}},radius:0.11,color:"#db2777",dashed:true,dashLength:0.55,gapLength:0.35}});')
                used_a.add(r1); used_b.add(r2)
        if used_a:
            ra = ",".join(str(x) for x in sorted(used_a))
            lines.append(f'viewer.setStyle({{chain:"A",resi:[{ra}]}},{{cartoon:{{color:"#ea580c",thickness:0.45}},stick:{{colorscheme:"orangeCarbon",radius:0.20}}}});')
        if used_b:
            rb = ",".join(str(x) for x in sorted(used_b))
            lines.append(f'viewer.setStyle({{chain:"B",resi:[{rb}]}},{{cartoon:{{color:"#1d4ed8",thickness:0.45}},stick:{{colorscheme:"blueCarbon",radius:0.20}}}});')
        # Add clean labels for the 4 key hotspot pairs (slightly fanned X offsets to prevent touching)
        for r1, lbl_txt, col, dx, dy in [
            (18, "R18", "#9a3412", 0.0, 3.3),
            (48, "Y48", "#9a3412", -3.8, 3.3),
            (51, "E51", "#9a3412", 0.0, 5.2),
            (55, "L55", "#9a3412", 3.8, 3.3),
        ]:
            p = get_atom_xyz(atoms, "A", r1, "CA")
            if p:
                lines.append(f'viewer.addLabel("{lbl_txt}",{{position:{{x:{p[0]+dx},y:{p[1]+dy},z:{p[2]}}},fontSize:20,fontColor:"{col}",backgroundColor:"rgba(255,255,255,0.92)",borderThickness:0.9,borderColor:"#ea580c",borderRadius:4,padding:3}});')
        for r2, lbl_txt, col, dx, dy in [
            (247, "L247", "#1e3a8a", 0.0, -3.4),
            (304, "F304", "#1e3a8a", -3.4, -3.5),
            (311, "R311", "#1e3a8a", 3.4, -3.5),
        ]:
            p = get_atom_xyz(atoms, "B", r2, "CA")
            if p:
                lines.append(f'viewer.addLabel("{lbl_txt}",{{position:{{x:{p[0]+dx},y:{p[1]+dy},z:{p[2]}}},fontSize:20,fontColor:"{col}",backgroundColor:"rgba(255,255,255,0.92)",borderThickness:0.9,borderColor:"#1d4ed8",borderRadius:4,padding:3}});')
        return "\n".join(lines)

    # Compute exact Q118 (WT) and S117 (Q118X) positions for sphere markers
    q118 = get_atom_xyz(wt_al, "A", 118, "CA")
    s117 = get_atom_xyz(mut_al, "A", 117, "CA")

    # Also compute a clean shared center for Panels B/C/D focused on the coiled-coil interface
    wt_if_cc = np.array(list(get_ca_map(wt_al, "A", 7, 58).values()) + list(get_ca_map(wt_al, "B", 220, 316).values()))
    cc_center = wt_if_cc.mean(axis=0)

    print("[2/4] Rendering 4 WebGL 3D panels via headless Edge (SwiftShader)...", flush=True)
    # Panel A: Full WT ternary overview (disordered loops pLDDT<50 subtle translucent, structured domains solid!)
    js_a = """
viewer.setStyle({}, {cartoon: {style: "oval", thickness: 0.18, opacity: 0.14, color: "#94a3b8"}});
viewer.setStyle({predicate: function(a){ return a.chain==="A" && a.resi<=117 && a.b>=50; }}, {cartoon: {color: "#ea580c", thickness: 0.52, opacity: 1.0}});
viewer.setStyle({predicate: function(a){ return a.chain==="A" && a.resi>=118 && a.b>=50; }}, {cartoon: {color: "#dc2626", thickness: 0.52, opacity: 1.0}});
viewer.setStyle({predicate: function(a){ return a.chain==="B" && a.b>=50; }}, {cartoon: {color: "#1d4ed8", thickness: 0.52, opacity: 1.0}});
viewer.setStyle({predicate: function(a){ return a.chain==="C" && a.b>=50; }}, {cartoon: {color: "#0d9488", thickness: 0.52, opacity: 1.0}});
viewer.zoomTo({predicate: function(a){ return a.b>=55; }});
viewer.zoom(0.84);
"""
    if q118:
        js_a += f'\nviewer.addSphere({{center:{{x:{q118[0]},y:{q118[1]},z:{q118[2]}}},radius:2.4,color:"#facc15"}});'
        js_a += f'\nviewer.addLabel("Q118",{{position:{{x:{q118[0]},y:{q118[1]+5.5},z:{q118[2]}}},fontSize:28,fontColor:"#854d0e",backgroundColor:"rgba(255,255,255,0.92)",borderThickness:1.2,borderColor:"#ca8a04",borderRadius:5,padding:4}});'
    write_render_html(OUT_DIR / "panelA.html", pdb_wt_full, js_a)
    screenshot_html(OUT_DIR / "panelA.html", OUT_DIR / "3D_PanelA_WT_Ternary_Overview.png")

    # Panel B: WT Interface Close-Up (coiled-coil + Q118 + C-term ZnF in crimson)
    js_b = f"""
viewer.setStyle({{predicate: function(a){{ return a.chain==="A" && a.resi<=117; }}}}, {{cartoon: {{color: "#ea580c", thickness: 0.48}}}});
viewer.setStyle({{predicate: function(a){{ return a.chain==="A" && a.resi>=118; }}}}, {{cartoon: {{color: "#dc2626", thickness: 0.48}}}});
viewer.setStyle({{chain:"B"}}, {{cartoon: {{color: "#1d4ed8", thickness: 0.48}}}});
{build_contact_js(wt_al, "ZC4H2_WT_RNF220_HDAC5_mouse", limit=6)}
"""
    if q118:
        js_b += f'\nviewer.addSphere({{center:{{x:{q118[0]},y:{q118[1]},z:{q118[2]}}},radius:2.1,color:"#facc15"}});'
        js_b += f'\nviewer.addLabel("p.Q118",{{position:{{x:{q118[0]-2.0},y:{q118[1]+5.2},z:{q118[2]}}},fontSize:26,fontColor:"#991b1b",backgroundColor:"rgba(254,242,242,0.95)",borderThickness:1.2,borderColor:"#dc2626",borderRadius:5,padding:4}});'
    js_b += '\nviewer.zoomTo({predicate: function(a){ return (a.chain==="A" && a.resi<=125) || (a.chain==="B" && a.resi>=220 && a.resi<=316); }}); viewer.zoom(0.82);'
    write_render_html(OUT_DIR / "panelB.html", pdb_wt_if, js_b)
    screenshot_html(OUT_DIR / "panelB.html", OUT_DIR / "3D_PanelB_WT_Interface_Zoom.png")

    # Panel C: Q118X Interface Close-Up (exact same camera orientation via Kabsch!)
    js_c = f"""
viewer.setStyle({{chain:"A"}}, {{cartoon: {{color: "#ea580c", thickness: 0.48}}}});
viewer.setStyle({{chain:"B"}}, {{cartoon: {{color: "#1d4ed8", thickness: 0.48}}}});
{build_contact_js(mut_al, "ZC4H2_Q118X_RNF220_HDAC5_mouse", limit=6)}
"""
    if s117:
        js_c += f'\nviewer.addSphere({{center:{{x:{s117[0]},y:{s117[1]},z:{s117[2]}}},radius:2.3,color:"#dc2626"}});'
        js_c += f'\nviewer.addLabel("S117 (stop)",{{position:{{x:{s117[0]-4.0},y:{s117[1]+5.2},z:{s117[2]}}},fontSize:26,fontColor:"#991b1b",backgroundColor:"rgba(254,242,242,0.95)",borderThickness:1.2,borderColor:"#dc2626",borderRadius:5,padding:4}});'
    js_c += '\nviewer.zoomTo({predicate: function(a){ return a.chain==="A" || (a.chain==="B" && a.resi>=220 && a.resi<=316); }}); viewer.zoom(0.82);'
    write_render_html(OUT_DIR / "panelC.html", pdb_mut_if, js_c)
    screenshot_html(OUT_DIR / "panelC.html", OUT_DIR / "3D_PanelC_Q118X_Interface_Zoom.png")

    # Panel D: WT Interface colored strictly by AlphaFold 3 pLDDT confidence!
    js_d = """
var plddtColor = function(atom) {
  if (atom.b >= 90) return "#0053d6";
  if (atom.b >= 70) return "#65cbf3";
  if (atom.b >= 50) return "#ffdb13";
  return "#ff7d45";
};
viewer.setStyle({}, {cartoon: {colorfunc: plddtColor, thickness: 0.50}});
viewer.zoomTo({predicate: function(a){ return (a.chain==="A" && a.resi<=125) || (a.chain==="B" && a.resi>=220 && a.resi<=316); }});
viewer.zoom(0.78);
"""
    write_render_html(OUT_DIR / "panelD.html", pdb_wt_if, js_d)
    screenshot_html(OUT_DIR / "panelD.html", OUT_DIR / "3D_PanelD_WT_Interface_pLDDT.png")

    # Step 3: Compose 300 DPI Submission Figure Fig6D (2x2 clean layout)
    print("[3/4] Assembling Fig6D_AF3_3D_Publication_Renders.{png,pdf}...", flush=True)
    im_a = crop_and_fit_aspect(OUT_DIR / "3D_PanelA_WT_Ternary_Overview.png", target_aspect=1.45, pad=34)
    im_b = crop_and_fit_aspect(OUT_DIR / "3D_PanelB_WT_Interface_Zoom.png", target_aspect=1.45, pad=34)
    im_c = crop_and_fit_aspect(OUT_DIR / "3D_PanelC_Q118X_Interface_Zoom.png", target_aspect=1.45, pad=34)
    im_d = crop_and_fit_aspect(OUT_DIR / "3D_PanelD_WT_Interface_pLDDT.png", target_aspect=1.45, pad=34)

    fig = plt.figure(figsize=(18.4, 14.6), facecolor="white")
    gs = gridspec.GridSpec(2, 2, wspace=0.06, hspace=0.14, left=0.025, right=0.975, top=0.90, bottom=0.08)

    panels = [
        (gs[0, 0], im_a, "A. ZC4H2_WT + RNF220 + HDAC5 Full Complex (Model 0)",
         "Structured domains (pLDDT ≥ 50) solid; disordered loops translucent. HDAC5 shows no static contact (ipTM=0.15, min PAE=25.4 Å)."),
        (gs[0, 1], im_b, "B. ZC4H2_WT–RNF220 Coiled-Coil Interface (aa 4–58 ↔ 224–314)",
         "29 contacts (PAE ≤ 10 Å, min PAE = 3.71 Å, pair ipTM = 0.32). C-term ZnF (aa 118–224, crimson) makes 0 contacts with RNF220."),
        (gs[1, 0], im_c, "C. ZC4H2_Q118X–RNF220 Interface (Kabsch RMSD = " + f"{rmsd:.2f} Å)",
         "Coiled-coil interface 100% preserved (33 contacts, min PAE = 3.88 Å, pair ipTM = 0.50); C-term ZnF domain truncated past S117."),
        (gs[1, 1], im_d, "D. AlphaFold 3 Per-Residue pLDDT Confidence (WT Interface)",
         "Coiled-coil binding interface core sits predominantly in Very High / Confident (pLDDT > 70–90) regions."),
    ]
    for spec, img, ttl, cap in panels:
        ax = fig.add_subplot(spec)
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#d1d5db"); sp.set_linewidth(1.1)
        ax.set_title(ttl, fontsize=11.4, fontweight="bold", pad=8, color="#111827")
        ax.text(0.5, -0.025, cap, transform=ax.transAxes, ha="center", va="top", fontsize=8.0, color="#374151")

    # Shared publication legends at bottom
    leg_chains = [
        Patch(fc="#ea580c", ec="#111111", lw=0.5, label="ZC4H2 N-term (aa 1–117)"),
        Patch(fc="#dc2626", ec="#111111", lw=0.5, label="ZC4H2 C-term / ZnF (aa 118–224, lost in Q118X)"),
        Patch(fc="#1d4ed8", ec="#111111", lw=0.5, label="RNF220 (aa 1–566)"),
        Patch(fc="#0d9488", ec="#111111", lw=0.5, label="HDAC5 (aa 1–1113)"),
        Patch(fc="#facc15", ec="#111111", lw=0.5, label="p.Q118 site"),
        Patch(fc="#db2777", ec="#111111", lw=0.5, label="High-conf. contacts (PAE≤10 Å)"),
    ]
    leg_plddt = [
        Patch(fc="#0053d6", ec="#111111", lw=0.5, label="pLDDT > 90 (Very high)"),
        Patch(fc="#65cbf3", ec="#111111", lw=0.5, label="70–90 (Confident)"),
        Patch(fc="#ffdb13", ec="#111111", lw=0.5, label="50–70 (Low)"),
        Patch(fc="#ff7d45", ec="#111111", lw=0.5, label="< 50 (Very low / disordered)"),
    ]
    fig.legend(handles=leg_chains, loc="lower left", bbox_to_anchor=(0.03, 0.008), ncol=3, fontsize=8.2, frameon=True, facecolor="#f9fafb", edgecolor="#d1d5db", title="Panels A–C: Chain Coloring", title_fontsize=8.5)
    fig.legend(handles=leg_plddt, loc="lower right", bbox_to_anchor=(0.97, 0.008), ncol=2, fontsize=8.2, frameon=True, facecolor="#f9fafb", edgecolor="#d1d5db", title="Panel D: AlphaFold 3 pLDDT", title_fontsize=8.5)

    fig.suptitle("Fig 6D: Publication 3D Renders of AlphaFold 3 ZC4H2–RNF220–HDAC5 Complexes (WT vs p.Q118X)",
                 fontsize=15.0, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(AF3_DIR / f"Fig6D_AF3_3D_Publication_Renders.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # Step 4: Write interactive HTML viewer for user to freely rotate in browser
    print("[4/4] Writing interactive 3D HTML viewer...", flush=True)
    inter_html = OUT_DIR / "AF3_Interactive_3D_Viewer.html"
    inter_body = f"""
viewer.setStyle({{}}, {{cartoon: {{style: "oval", thickness: 0.22, opacity: 0.14, color: "#94a3b8"}}}});
viewer.setStyle({{predicate: function(a){{ return a.chain==="A" && a.resi<=117 && a.b>=50; }}}}, {{cartoon: {{color: "#ea580c", thickness: 0.52}}}});
viewer.setStyle({{predicate: function(a){{ return a.chain==="A" && a.resi>=118 && a.b>=50; }}}}, {{cartoon: {{color: "#dc2626", thickness: 0.52}}}});
viewer.setStyle({{predicate: function(a){{ return a.chain==="B" && a.b>=50; }}}}, {{cartoon: {{color: "#1d4ed8", thickness: 0.52}}}});
viewer.setStyle({{predicate: function(a){{ return a.chain==="C" && a.b>=50; }}}}, {{cartoon: {{color: "#0d9488", thickness: 0.52}}}});
{build_contact_js(wt_al, "ZC4H2_WT_RNF220_HDAC5_mouse", limit=6)}
viewer.zoomTo({{predicate: function(a){{ return (a.chain==="A" && a.resi<=70) || (a.chain==="B" && a.resi>=220 && a.resi<=316); }}}});
"""
    write_render_html(inter_html, pdb_wt_full, inter_body, width=1280, height=900)
    print(f"DONE 3D Renders in {(time.time() - t0):.1f}s!", flush=True)


if __name__ == "__main__":
    main()
