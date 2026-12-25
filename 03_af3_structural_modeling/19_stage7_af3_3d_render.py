"""Stage 7E: Publication-Grade WebGL 3D Molecular Rendering of Domain-Sliced + Zn2+
AlphaFold 3 Complexes using locally cached 3Dmol.js + headless Microsoft Edge
(SwiftShader WebGL), Kabsch SVD superpositions, exact Zn2+ coordination geometry,
and 300 DPI Matplotlib 2x2 panel assembly.

Strictly read-only on Stage 6 files and Stage 7 extracted CIFs.
All outputs are written inside:
  F:/ZC4H2项目/analysis/results_zc4h2_deep/stage7_final_closure/af3_domain_zn_analysis/
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

S6_JS = Path(
    r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage5_validation_and_af3\af3_analysis\renders_3d\3Dmol-min.js"
)
S7_DIR = Path(
    r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage7_final_closure\af3_domain_zn_analysis"
)
EXT_DIR = S7_DIR / "extracted"
OUT_DIR = S7_DIR / "renders_3d"
EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CIF_S7_01 = EXT_DIR / "s7_01_zc4h2_wt_rnf220core_ube2d1_zn" / "fold_s7_01_zc4h2_wt_rnf220core_ube2d1_zn_model_0.cif"
CIF_S7_02 = EXT_DIR / "s7_02_zc4h2_q118x_rnf220core_ube2d1_zn" / "fold_s7_02_zc4h2_q118x_rnf220core_ube2d1_zn_model_0.cif"
CIF_S7_03 = EXT_DIR / "s7_03_zc4h2_czf_hdac5cat_zn" / "fold_s7_03_zc4h2_czf_hdac5cat_zn_model_0.cif"

JS_URLS = [
    "https://3dmol.org/build/3Dmol-min.js",
    "https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.4.2/3Dmol-min.js",
    "https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js",
]

# Full-length canonical residue offsets (local_seq_id + offset = full-length coordinate)
OFFSETS_S7_01 = {"A": 0, "B": 219, "C": 0, "D": 0, "E": 0, "F": 0, "G": 0}
OFFSETS_S7_02 = {"A": 0, "B": 219, "C": 0, "D": 0, "E": 0}
OFFSETS_S7_03 = {"A": 117, "B": 674, "C": 0, "D": 0, "E": 0}

COORD_ATOMS = {
    "CYS": {"SG"},
    "HIS": {"ND1", "NE2"},
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
}


def ensure_3dmol_js() -> Path:
    js_path = OUT_DIR / "3Dmol-min.js"
    if js_path.exists() and js_path.stat().st_size > 100_000:
        return js_path
    if S6_JS.exists() and S6_JS.stat().st_size > 100_000:
        shutil.copy2(S6_JS, js_path)
        print(f"  Copied cached 3Dmol-min.js ({js_path.stat().st_size / 1024:.0f} KB)", flush=True)
        return js_path
    for url in JS_URLS:
        try:
            print(f"Downloading 3Dmol.js from {url}...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            if len(data) > 100_000:
                js_path.write_bytes(data)
                print(f"  Saved {js_path.name} ({len(data) / 1024:.0f} KB)", flush=True)
                return js_path
        except Exception as e:
            print(f"  Failed {url}: {e}", flush=True)
    raise RuntimeError("Could not obtain 3Dmol-min.js.")


def _safe_int(val: str, default: int = 1) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def parse_mmcif_atoms(cif_path: Path, chain_offsets: dict[str, int]) -> list[dict]:
    """Pure-Python mmCIF _atom_site parser preserving ATOM/HETATM and ZN ions,
    and restoring full-length canonical mouse residue coordinates."""
    cols: list[str] = []
    atoms: list[dict] = []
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
                rec_type = parts[0]
                if rec_type not in ("ATOM", "HETATM"):
                    continue
                rec = dict(zip(cols, parts))
                chain = rec.get("label_asym_id", rec.get("auth_asym_id", "A"))
                elem = rec.get("type_symbol", "C").upper()
                resname = rec.get("label_comp_id", rec.get("auth_comp_id", "UNK"))
                raw_seq = rec.get("label_seq_id", ".")
                if rec_type == "HETATM" or raw_seq == "." or elem == "ZN":
                    resseq = _safe_int(rec.get("auth_seq_id", "1"), 1)
                else:
                    resseq = _safe_int(raw_seq, 1) + chain_offsets.get(chain, 0)
                atoms.append({
                    "rec_type": rec_type,
                    "id": _safe_int(rec.get("id", "0"), 0),
                    "elem": elem,
                    "atom": rec.get("label_atom_id", rec.get("auth_atom_id", "CA")),
                    "resname": resname,
                    "chain": chain,
                    "resseq": resseq,
                    "x": float(rec["Cartn_x"]),
                    "y": float(rec["Cartn_y"]),
                    "z": float(rec["Cartn_z"]),
                    "bfac": float(rec.get("B_iso_or_equiv", "0.0")),
                })
    return atoms


def get_ca_map(atoms: list[dict], chain: str, res_min: int, res_max: int) -> dict[int, np.ndarray]:
    out = {}
    for a in atoms:
        if a["rec_type"] == "ATOM" and a["chain"] == chain and a["atom"] == "CA" and res_min <= a["resseq"] <= res_max:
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


def build_frame_from_axes(origin: np.ndarray, x_dir: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    x_axis = x_dir / np.linalg.norm(x_dir)
    y_axis = y_hint - np.dot(y_hint, x_axis) * x_axis
    y_axis /= np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def orient_panel_a(atoms: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Orient S7_01 WT ternary complex so structured domains spread along X (left->right)
    with ZC4H2 above RNF220/UBE2D1 along +Y."""
    struct = np.array([[a["x"], a["y"], a["z"]] for a in atoms if a["rec_type"] == "ATOM" and a["atom"] == "CA" and a["bfac"] >= 50])
    center = struct.mean(axis=0)
    _, _, vt = np.linalg.svd(struct - center)
    x_axis = vt[0]
    a_c = np.array([[a["x"], a["y"], a["z"]] for a in atoms if a["chain"] == "A" and a["atom"] == "CA" and a["bfac"] >= 50]).mean(axis=0)
    bc_c = np.array([[a["x"], a["y"], a["z"]] for a in atoms if a["chain"] in ("B", "C") and a["atom"] == "CA" and a["bfac"] >= 50]).mean(axis=0)
    # Place UBE2D1 (chain C) toward right (+X)
    c_c = np.array([[a["x"], a["y"], a["z"]] for a in atoms if a["chain"] == "C" and a["atom"] == "CA"]).mean(axis=0)
    if np.dot(c_c - center, x_axis) < 0:
        x_axis = -x_axis
    R = build_frame_from_axes(center, x_axis, a_c - bc_c)
    return center, R


def orient_panel_b(atoms: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """RING(514-553) on left (-X), UBE2D1(1-147) on right (+X), interface facing viewer."""
    ring = np.array(list(get_ca_map(atoms, "B", 514, 553).values()))
    ube = np.array(list(get_ca_map(atoms, "C", 1, 147).values()))
    both = np.vstack([ring, ube])
    center = both.mean(axis=0)
    x_dir = ube.mean(axis=0) - ring.mean(axis=0)
    _, _, vt = np.linalg.svd(both - center)
    # Choose second PC orthogonal to X for maximum vertical spread
    y_hint = vt[1]
    if abs(np.dot(y_hint / np.linalg.norm(y_hint), x_dir / np.linalg.norm(x_dir))) > 0.85:
        y_hint = vt[0]
    R = build_frame_from_axes(center, x_dir, y_hint)
    return center, R


def orient_panel_c(atoms: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Coiled-coil axis along X (ZC4H2 N->C left->right), ZC4H2 above RNF220 (+Y)."""
    a_ca = get_ca_map(atoms, "A", 7, 58)
    b_ca = {**get_ca_map(atoms, "B", 222, 251), **get_ca_map(atoms, "B", 300, 314)}
    pa = np.array(list(a_ca.values()))
    pb = np.array(list(b_ca.values()))
    bundle = np.vstack([pa, pb])
    center = bundle.mean(axis=0)
    _, _, vt = np.linalg.svd(bundle - center)
    x_axis = vt[0]
    if np.dot(a_ca[58] - a_ca[7], x_axis) < 0:
        x_axis = -x_axis
    R = build_frame_from_axes(center, x_axis, pa.mean(axis=0) - pb.mean(axis=0))
    return center, R


def orient_panel_d(atoms: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """S7_03 side-by-side: ZC4H2_C_ZF left (-X), HDAC5_Cat right (+X)."""
    a_ca = np.array([[a["x"], a["y"], a["z"]] for a in atoms if a["chain"] == "A" and a["atom"] == "CA" and a["bfac"] >= 50])
    b_ca = np.array([[a["x"], a["y"], a["z"]] for a in atoms if a["chain"] == "B" and a["atom"] == "CA" and a["bfac"] >= 50])
    both = np.vstack([a_ca, b_ca])
    center = both.mean(axis=0)
    x_dir = b_ca.mean(axis=0) - a_ca.mean(axis=0)
    _, _, vt = np.linalg.svd(b_ca - b_ca.mean(axis=0))
    y_hint = vt[0]
    if abs(np.dot(y_hint, x_dir / np.linalg.norm(x_dir))) > 0.85:
        y_hint = vt[1]
    R = build_frame_from_axes(center, x_dir, y_hint)
    return center, R


def atoms_to_pdb_str(atoms: list[dict], chain_ranges: dict[str, list[tuple[int, int]] | None] | None = None) -> str:
    """Export atoms to PDB text, preserving ATOM vs HETATM ZN ions."""
    lines = []
    idx = 1
    for a in atoms:
        ch = a["chain"]
        if chain_ranges is not None:
            if ch not in chain_ranges:
                continue
            ranges = chain_ranges[ch]
            if ranges is not None and not any(lo <= a["resseq"] <= hi for lo, hi in ranges):
                continue
        aname = a["atom"]
        if a["rec_type"] == "HETATM" or a["elem"] == "ZN":
            aname_fmt = f"{aname:<4s}" if len(aname) <= 4 else aname[:4]
            lines.append(
                f"HETATM{idx % 100000:5d} {aname_fmt} {a['resname']:>3s} {ch:1s}{a['resseq']:4d}    "
                f"{a['x']:8.3f}{a['y']:8.3f}{a['z']:8.3f}  1.00{a['bfac']:6.2f}          {a['elem']:>2s}"
            )
        else:
            aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:4s}"
            lines.append(
                f"ATOM  {idx % 100000:5d} {aname_fmt} {a['resname']:>3s} {ch:1s}{a['resseq']:4d}    "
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


def get_zn_xyz(atoms: list[dict], chain: str) -> list[float] | None:
    for a in atoms:
        if a["chain"] == chain and a["elem"] == "ZN":
            return [round(a["x"], 3), round(a["y"], 3), round(a["z"], 3)]
    return None


def find_zn_coordinating_atoms(atoms: list[dict], zn_chain: str, cutoff: float = 2.8) -> list[tuple[dict, float]]:
    """Find all Cys/His/Asp/Glu donor atoms within cutoff Å of a ZN ion."""
    zn = next((a for a in atoms if a["chain"] == zn_chain and a["elem"] == "ZN"), None)
    if zn is None:
        return []
    zc = np.array([zn["x"], zn["y"], zn["z"]])
    hits = []
    for a in atoms:
        if a["rec_type"] != "ATOM":
            continue
        donors = COORD_ATOMS.get(a["resname"])
        if donors and a["atom"] in donors:
            d = float(np.linalg.norm(np.array([a["x"], a["y"], a["z"]]) - zc))
            if d <= cutoff:
                hits.append((a, d))
    hits.sort(key=lambda x: x[1])
    return hits


def build_zn_js(
    atoms: list[dict],
    zn_chains: list[str],
    sphere_radius: float = 1.35,
    show_bonds: bool = True,
    stick_color: str = "#6b21a8",
    bond_radius: float = 0.085,
) -> tuple[str, dict[str, list[tuple[dict, float]]]]:
    lines = []
    coord_summary: dict[str, list[tuple[dict, float]]] = {}
    for zch in zn_chains:
        zpos = get_zn_xyz(atoms, zch)
        if not zpos:
            continue
        lines.append(
            f'viewer.addSphere({{center:{{x:{zpos[0]},y:{zpos[1]},z:{zpos[2]}}},'
            f'radius:{sphere_radius},color:"#9333ea"}});'
        )
        hits = find_zn_coordinating_atoms(atoms, zch, cutoff=2.8)
        coord_summary[zch] = hits
        if show_bonds:
            res_by_chain: dict[str, set[int]] = {}
            for a, _ in hits:
                lines.append(
                    f'viewer.addCylinder({{start:{{x:{zpos[0]},y:{zpos[1]},z:{zpos[2]}}},'
                    f'end:{{x:{a["x"]:.3f},y:{a["y"]:.3f},z:{a["z"]:.3f}}},'
                    f'radius:{bond_radius},color:"#7e22ce",dashed:true,dashLength:0.35,gapLength:0.25}});'
                )
                res_by_chain.setdefault(a["chain"], set()).add(a["resseq"])
            for rch, rset in res_by_chain.items():
                rlist = ",".join(str(r) for r in sorted(rset))
                # Use model 0 explicit selector so superposition models stay clean
                lines.append(
                    f'viewer.addStyle({{model:0,chain:"{rch}",resi:[{rlist}]}},'
                    f'{{stick:{{color:"{stick_color}",radius:0.17}}}});'
                )
    return "\n".join(lines), coord_summary


def write_render_html(html_path: Path, pdb_models: list[str], script_body: str, width: int = 1600, height: int = 1200) -> None:
    add_lines = []
    for i, pdb_text in enumerate(pdb_models):
        add_lines.append(f"const pdbData_{i} = {json.dumps(pdb_text)};")
        add_lines.append(f'viewer.addModel(pdbData_{i}, "pdb");')
    models_js = "\n".join(add_lines)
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
const viewer = $3Dmol.createViewer(document.getElementById("viewer"), {{
  backgroundColor: "white",
  antialias: true,
  preserveDrawingBuffer: true
}});
{models_js}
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
        "--virtual-time-budget=6500",
        f"--screenshot={png_path}",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if not png_path.exists() or png_path.stat().st_size < 1000:
        raise RuntimeError(f"Edge screenshot failed for {png_path}: rc={res.returncode} stderr={res.stderr[:400]}")
    im = np.asarray(Image.open(png_path).convert("RGB"))
    std = float(im.std())
    print(f"  Rendered {png_path.name} ({im.shape[1]}x{im.shape[0]}, {png_path.stat().st_size / 1024:.0f} KB, pixel_std={std:.1f})", flush=True)
    if std < 4.0:
        raise RuntimeError(f"Screenshot {png_path.name} appears blank (pixel_std={std:.2f})!")


def crop_and_fit_aspect(png_path: Path, target_aspect: float = 1.45, pad: int = 38) -> np.ndarray:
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


def label_js(text: str, pos: list[float], color: str, bg: str, border: str, font_size: int = 22, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> str:
    return (
        f'viewer.addLabel("{text}",{{position:{{x:{pos[0]+dx:.3f},y:{pos[1]+dy:.3f},z:{pos[2]+dz:.3f}}},'
        f'fontSize:{font_size},fontColor:"{color}",backgroundColor:"{bg}",'
        f'borderThickness:1.1,borderColor:"{border}",borderRadius:5,padding:4}});'
    )


def contact_cyl_js(atoms: list[dict], pairs: list[tuple[str, int, str, int, str, str]], radius: float = 0.11) -> str:
    lines = []
    res_map: dict[str, set[int]] = {}
    for ch1, r1, ch2, r2, pref1, pref2 in pairs:
        p1 = get_atom_xyz(atoms, ch1, r1, pref1)
        p2 = get_atom_xyz(atoms, ch2, r2, pref2)
        if p1 and p2:
            lines.append(
                f'viewer.addCylinder({{start:{{x:{p1[0]},y:{p1[1]},z:{p1[2]}}},'
                f'end:{{x:{p2[0]},y:{p2[1]},z:{p2[2]}}},'
                f'radius:{radius},color:"#db2777",dashed:true,dashLength:0.45,gapLength:0.30}});'
            )
            res_map.setdefault(ch1, set()).add(r1)
            res_map.setdefault(ch2, set()).add(r2)
    color_scheme = {"A": "orangeCarbon", "B": "blueCarbon", "C": "cyanCarbon"}
    for ch, rset in res_map.items():
        rlist = ",".join(str(r) for r in sorted(rset))
        lines.append(
            f'viewer.addStyle({{model:0,chain:"{ch}",resi:[{rlist}]}},'
            f'{{stick:{{colorscheme:"{color_scheme.get(ch, "default")}",radius:0.19}}}});'
        )
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_3dmol_js()

    print("[1/5] Parsing Stage 7 mmCIFs (with HETATM ZN & full-length offsets)...", flush=True)
    s7_01_raw = parse_mmcif_atoms(CIF_S7_01, OFFSETS_S7_01)
    s7_02_raw = parse_mmcif_atoms(CIF_S7_02, OFFSETS_S7_02)
    s7_03_raw = parse_mmcif_atoms(CIF_S7_03, OFFSETS_S7_03)
    print(
        f"  Atoms parsed: S7_01={len(s7_01_raw):,}, S7_02={len(s7_02_raw):,}, S7_03={len(s7_03_raw):,}",
        flush=True,
    )

    # ── PANEL A: S7_01 full ternary (omit excess off-target ZN_4 = chain G) ───
    print("[2/5] Rendering Panel A: S7_01 WT Ternary + E2 + 3 Expected ZN...", flush=True)
    c_a, R_a = orient_panel_a(s7_01_raw)
    s7_01_a = apply_transform(s7_01_raw, c_a, R_a, np.zeros(3))
    pdb_a = atoms_to_pdb_str(s7_01_a, {"A": None, "B": None, "C": None, "D": None, "E": None, "F": None})

    zn_js_a, zn_info_a = build_zn_js(s7_01_a, ["D", "E", "F"], sphere_radius=1.55, show_bonds=True, bond_radius=0.09)
    print(f"  Panel A ZN coord counts: " + ", ".join(f"{k}={len(v)}" for k, v in zn_info_a.items()), flush=True)
    q118 = get_atom_xyz(s7_01_a, "A", 118, "CA")
    a_lbl_pos = np.array([[a["x"], a["y"], a["z"]] for a in s7_01_a if a["chain"] == "A" and a["resseq"] <= 60 and a["atom"] == "CA"]).mean(axis=0).tolist()
    b_lbl_pos = np.array([[a["x"], a["y"], a["z"]] for a in s7_01_a if a["chain"] == "B" and 510 <= a["resseq"] <= 555 and a["atom"] == "CA"]).mean(axis=0).tolist()
    c_lbl_pos = np.array([[a["x"], a["y"], a["z"]] for a in s7_01_a if a["chain"] == "C" and a["atom"] == "CA"]).mean(axis=0).tolist()
    znf_lbl_pos = np.array([[a["x"], a["y"], a["z"]] for a in s7_01_a if a["chain"] == "A" and 185 <= a["resseq"] <= 215 and a["atom"] == "CA"]).mean(axis=0).tolist()

    js_a = f"""
viewer.setStyle({{model:0}}, {{cartoon: {{style: "oval", thickness: 0.18, opacity: 0.16, color: "#94a3b8"}}}});
viewer.setStyle({{model:0, predicate: function(a){{ return a.chain==="A" && a.resi<=117 && a.b>=50; }}}}, {{cartoon: {{color: "#ea580c", thickness: 0.52}}}});
viewer.setStyle({{model:0, predicate: function(a){{ return a.chain==="A" && a.resi>=118 && a.b>=50; }}}}, {{cartoon: {{color: "#dc2626", thickness: 0.52}}}});
viewer.setStyle({{model:0, predicate: function(a){{ return a.chain==="B" && a.b>=50; }}}}, {{cartoon: {{color: "#1d4ed8", thickness: 0.52}}}});
viewer.setStyle({{model:0, predicate: function(a){{ return a.chain==="C" && a.b>=50; }}}}, {{cartoon: {{color: "#0d9488", thickness: 0.52}}}});
{zn_js_a}
"""
    if q118:
        js_a += f'\nviewer.addSphere({{center:{{x:{q118[0]},y:{q118[1]},z:{q118[2]}}},radius:2.05,color:"#facc15"}});'
        js_a += "\n" + label_js("p.Q118", q118, "#854d0e", "rgba(254,249,195,0.94)", "#ca8a04", font_size=22, dy=5.8)
    js_a += "\n" + label_js("ZC4H2 (1-117)", a_lbl_pos, "#9a3412", "rgba(255,247,237,0.92)", "#ea580c", font_size=22, dx=-6.0, dy=11.5)
    js_a += "\n" + label_js("ZC4H2 C4H2 ZnF (186-212)", znf_lbl_pos, "#991b1b", "rgba(254,242,242,0.92)", "#dc2626", font_size=20, dx=8.0, dy=-8.5)
    js_a += "\n" + label_js("RNF220_RING (514-553)", b_lbl_pos, "#1e3a8a", "rgba(239,246,255,0.92)", "#1d4ed8", font_size=21, dx=-24.0, dy=-9.0)
    js_a += "\n" + label_js("UBE2D1 (E2)", c_lbl_pos, "#115e59", "rgba(240,253,250,0.92)", "#0d9488", font_size=22, dx=11.0, dy=-15.5)
    js_a += '\nviewer.zoomTo({predicate: function(a){ return a.b>=50 || a.elem==="ZN"; }}); viewer.zoom(0.80);'
    write_render_html(OUT_DIR / "s7_panelA.html", [pdb_a], js_a)
    screenshot_html(OUT_DIR / "s7_panelA.html", OUT_DIR / "3D_S7_PanelA_WT_Ternary_E2_Overview.png")

    # ── PANEL B: RING + UBE2D1 Superposition (WT vs Kabsch-aligned Q118X) ────
    print("[3/5] Rendering Panel B: RING(514-553) + UBE2D1 Superposition...", flush=True)
    c_b, R_b = orient_panel_b(s7_01_raw)
    wt_b = apply_transform(s7_01_raw, c_b, R_b, np.zeros(3))
    k_ring_wt = {**{(f"B", r): p for r, p in get_ca_map(wt_b, "B", 514, 553).items()},
                 **{(f"C", r): p for r, p in get_ca_map(wt_b, "C", 1, 147).items()}}
    k_ring_mu = {**{(f"B", r): p for r, p in get_ca_map(s7_02_raw, "B", 514, 553).items()},
                 **{(f"C", r): p for r, p in get_ca_map(s7_02_raw, "C", 1, 147).items()}}
    common_b = sorted(set(k_ring_wt) & set(k_ring_mu))
    P_b = np.array([k_ring_mu[k] for k in common_b])
    Q_b = np.array([k_ring_wt[k] for k in common_b])
    cp_b, R_bm, cq_b, rmsd_ring_e2 = kabsch_transform(P_b, Q_b)
    mu_b = apply_transform(s7_02_raw, cp_b, R_bm, cq_b)
    print(f"  Kabsch RMSD RING(514-553)+UBE2D1(1-147) (n={len(common_b)} CA): {rmsd_ring_e2:.3f} A", flush=True)

    pdb_b_wt = atoms_to_pdb_str(wt_b, {"B": [(508, 560)], "C": [(1, 147)], "D": None, "E": None})
    pdb_b_mu = atoms_to_pdb_str(mu_b, {"B": [(508, 560)], "C": [(1, 147)]})

    zn_js_b, zn_info_b = build_zn_js(wt_b, ["D", "E"], sphere_radius=1.25, show_bonds=True, bond_radius=0.075)
    print(f"  Panel B ZN coord counts: " + ", ".join(f"{k}={len(v)}" for k, v in zn_info_b.items()), flush=True)
    # Top 5 RING-UBE2D1 contacts: P550-P95, I516-P95, P550-A96, T542-F62, M518-K8
    ring_pairs = [
        ("B", 550, "C", 95, "CB", "CB"),
        ("B", 516, "C", 95, "CB", "CB"),
        ("B", 550, "C", 96, "CB", "CB"),
        ("B", 542, "C", 62, "CB", "CB"),
        ("B", 518, "C", 8, "CB", "CB"),
    ]
    c_js_b = contact_cyl_js(wt_b, ring_pairs, radius=0.095)

    js_b = f"""
viewer.setStyle({{model:0,chain:"B"}}, {{cartoon: {{color: "#1d4ed8", thickness: 0.50}}}});
viewer.setStyle({{model:0,chain:"C"}}, {{cartoon: {{color: "#0d9488", thickness: 0.50}}}});
viewer.setStyle({{model:1}}, {{cartoon: {{color: "#f59e0b", thickness: 0.34, opacity: 0.65}}}});
{zn_js_b}
{c_js_b}
"""
    for ch, r, txt, col, bg, bd, dx, dy in [
        ("B", 516, "I516", "#1e3a8a", "rgba(239,246,255,0.92)", "#1d4ed8", -4.8, 8.8),
        ("B", 518, "M518", "#1e3a8a", "rgba(239,246,255,0.92)", "#1d4ed8", -12.0, -0.5),
        ("B", 542, "T542", "#1e3a8a", "rgba(239,246,255,0.92)", "#1d4ed8", -4.2, -0.8),
        ("B", 550, "P550", "#1e3a8a", "rgba(239,246,255,0.92)", "#1d4ed8", -1.5, -5.8),
        ("C", 95, "P95/A96", "#115e59", "rgba(240,253,250,0.92)", "#0d9488", 4.5, -4.2),
        ("C", 62, "F62", "#115e59", "rgba(240,253,250,0.92)", "#0d9488", 4.8, 4.4),
        ("C", 8, "K8", "#115e59", "rgba(240,253,250,0.92)", "#0d9488", 5.5, -0.5),
    ]:
        p = get_atom_xyz(wt_b, ch, r, "CA")
        if p:
            js_b += "\n" + label_js(txt, p, col, bg, bd, font_size=19, dx=dx, dy=dy)
    z1_b = get_zn_xyz(wt_b, "D")
    z2_b = get_zn_xyz(wt_b, "E")
    if z1_b:
        js_b += "\n" + label_js("ZN_1", z1_b, "#6b21a8", "rgba(250,245,255,0.92)", "#9333ea", font_size=18, dx=-7.2, dy=-1.0)
    if z2_b:
        js_b += "\n" + label_js("ZN_2", z2_b, "#6b21a8", "rgba(250,245,255,0.92)", "#9333ea", font_size=18, dx=-9.0, dy=-2.5)
    js_b += "\nviewer.zoomTo(); viewer.zoom(0.80);"
    write_render_html(OUT_DIR / "s7_panelB.html", [pdb_b_wt, pdb_b_mu], js_b)
    screenshot_html(OUT_DIR / "s7_panelB.html", OUT_DIR / "3D_S7_PanelB_RING_UBE2D1_Superposition.png")

    # ── PANEL C: Coiled-Coil Core Superposition (WT vs Q118X) ────────────────
    print("[4/5] Rendering Panel C: ZC4H2–RNF220 Coiled-Coil Core Superposition...", flush=True)
    c_c, R_c = orient_panel_c(s7_01_raw)
    wt_c = apply_transform(s7_01_raw, c_c, R_c, np.zeros(3))
    k_cc_wt = {**{("A", r): p for r, p in get_ca_map(wt_c, "A", 7, 58).items()},
               **{("B", r): p for r, p in get_ca_map(wt_c, "B", 222, 251).items()},
               **{("B", r): p for r, p in get_ca_map(wt_c, "B", 300, 314).items()}}
    k_cc_mu = {**{("A", r): p for r, p in get_ca_map(s7_02_raw, "A", 7, 58).items()},
               **{("B", r): p for r, p in get_ca_map(s7_02_raw, "B", 222, 251).items()},
               **{("B", r): p for r, p in get_ca_map(s7_02_raw, "B", 300, 314).items()}}
    common_c = sorted(set(k_cc_wt) & set(k_cc_mu))
    P_c = np.array([k_cc_mu[k] for k in common_c])
    Q_c = np.array([k_cc_wt[k] for k in common_c])
    cp_c, R_cm, cq_c, rmsd_cc_core = kabsch_transform(P_c, Q_c)
    mu_c = apply_transform(s7_02_raw, cp_c, R_cm, cq_c)
    print(f"  Kabsch RMSD CC_core (n={len(common_c)} CA): {rmsd_cc_core:.3f} A", flush=True)

    pdb_c_wt = atoms_to_pdb_str(wt_c, {"A": [(1, 68)], "B": [(220, 255), (296, 320)]})
    pdb_c_mu = atoms_to_pdb_str(mu_c, {"A": [(1, 68)], "B": [(220, 255), (296, 320)]})

    cc_pairs = [
        ("A", 14, "B", 247, "CB", "CB"),
        ("A", 11, "B", 225, "CB", "CB"),
        ("A", 18, "B", 247, "CB", "CB"),
        ("A", 48, "B", 304, "CB", "CB"),
        ("A", 51, "B", 304, "CB", "CB"),
        ("A", 55, "B", 311, "CB", "CB"),
    ]
    c_js_c = contact_cyl_js(wt_c, cc_pairs, radius=0.105)

    js_c = f"""
viewer.setStyle({{model:0,chain:"A"}}, {{cartoon: {{color: "#ea580c", thickness: 0.48}}}});
viewer.setStyle({{model:0,chain:"B"}}, {{cartoon: {{color: "#1d4ed8", thickness: 0.48}}}});
viewer.setStyle({{model:1}}, {{cartoon: {{color: "#f59e0b", thickness: 0.34, opacity: 0.62}}}});
{c_js_c}
"""
    for ch, r, txt, col, bg, bd, dx, dy in [
        ("A", 11, "L11", "#9a3412", "rgba(255,247,237,0.92)", "#ea580c", -4.0, 4.2),
        ("A", 14, "I14", "#9a3412", "rgba(255,247,237,0.92)", "#ea580c", 0.0, 6.2),
        ("A", 18, "R18", "#9a3412", "rgba(255,247,237,0.92)", "#ea580c", 4.2, 4.0),
        ("A", 48, "Y48", "#9a3412", "rgba(255,247,237,0.92)", "#ea580c", -4.2, 4.0),
        ("A", 51, "E51", "#9a3412", "rgba(255,247,237,0.92)", "#ea580c", 0.2, 6.4),
        ("A", 55, "L55", "#9a3412", "rgba(255,247,237,0.92)", "#ea580c", 4.5, 4.0),
        ("B", 225, "P225", "#1e3a8a", "rgba(239,246,255,0.92)", "#1d4ed8", -4.0, -4.5),
        ("B", 247, "L247", "#1e3a8a", "rgba(239,246,255,0.92)", "#1d4ed8", 2.0, -4.8),
        ("B", 304, "F304", "#1e3a8a", "rgba(239,246,255,0.92)", "#1d4ed8", -2.5, -5.0),
        ("B", 311, "R311", "#1e3a8a", "rgba(239,246,255,0.92)", "#1d4ed8", 4.2, -4.6),
    ]:
        p = get_atom_xyz(wt_c, ch, r, "CA")
        if p:
            js_c += "\n" + label_js(txt, p, col, bg, bd, font_size=19, dx=dx, dy=dy)
    js_c += "\nviewer.zoomTo(); viewer.zoom(0.80);"
    write_render_html(OUT_DIR / "s7_panelC.html", [pdb_c_wt, pdb_c_mu], js_c)
    screenshot_html(OUT_DIR / "s7_panelC.html", OUT_DIR / "3D_S7_PanelC_WT_vs_Q118X_CoiledCoil_Zoom.png")

    # ── PANEL D: S7_03 ZC4H2_C_ZF + HDAC5_Cat + 3 coordinated ZN ─────────────
    print("[5/5] Rendering Panel D: S7_03 ZC4H2_C_ZF + HDAC5_Cat + 3x ZN QC...", flush=True)
    c_d, R_d = orient_panel_d(s7_03_raw)
    s7_03_d = apply_transform(s7_03_raw, c_d, R_d, np.zeros(3))
    pdb_d = atoms_to_pdb_str(s7_03_d)

    zn_js_d, zn_info_d = build_zn_js(s7_03_d, ["C", "D", "E"], sphere_radius=1.40, show_bonds=True, bond_radius=0.095)
    print(f"  Panel D ZN coord counts: " + ", ".join(f"{k}={len(v)}" for k, v in zn_info_d.items()), flush=True)

    js_d = f"""
viewer.setStyle({{model:0}}, {{cartoon: {{style: "oval", thickness: 0.20, opacity: 0.20, color: "#94a3b8"}}}});
viewer.setStyle({{model:0, predicate: function(a){{ return a.chain==="A" && a.b>=50; }}}}, {{cartoon: {{color: "#dc2626", thickness: 0.52}}}});
viewer.setStyle({{model:0, predicate: function(a){{ return a.chain==="B" && a.b>=50; }}}}, {{cartoon: {{color: "#0d9488", thickness: 0.50, opacity: 0.90}}}});
{zn_js_d}
"""
    z_cat = get_zn_xyz(s7_03_d, "C")
    z_str = get_zn_xyz(s7_03_d, "D")
    z_zf = get_zn_xyz(s7_03_d, "E")
    if z_cat:
        js_d += "\n" + label_js("HDAC5 Cat. Zn²⁺ (ipTM=0.98)", z_cat, "#6b21a8", "rgba(250,245,255,0.95)", "#9333ea", font_size=19, dx=4.0, dy=9.0)
    if z_str:
        js_d += "\n" + label_js("HDAC5 Struct. Zn²⁺ (0.94)", z_str, "#6b21a8", "rgba(250,245,255,0.95)", "#9333ea", font_size=19, dx=5.0, dy=-9.5)
    if z_zf:
        js_d += "\n" + label_js("ZC4H2 C4H2 ZnF (0.84)", z_zf, "#991b1b", "rgba(254,242,242,0.95)", "#dc2626", font_size=19, dx=-2.5, dy=-9.5)
    js_d += '\nviewer.zoomTo({predicate: function(a){ return a.b>=50 || a.elem==="ZN"; }}); viewer.zoom(0.78);'
    write_render_html(OUT_DIR / "s7_panelD.html", [pdb_d], js_d)
    screenshot_html(OUT_DIR / "s7_panelD.html", OUT_DIR / "3D_S7_PanelD_CZF_HDAC5Cat_Zn_QC.png")

    # ── Compose Fig7E (2x2, 300 DPI PNG + PDF) ──────────────────────────────
    print("Assembling Fig7E_AF3_S7_3D_Publication_Renders.{png,pdf}...", flush=True)
    im_a = crop_and_fit_aspect(OUT_DIR / "3D_S7_PanelA_WT_Ternary_E2_Overview.png", target_aspect=1.45, pad=36)
    im_b = crop_and_fit_aspect(OUT_DIR / "3D_S7_PanelB_RING_UBE2D1_Superposition.png", target_aspect=1.45, pad=36)
    im_c = crop_and_fit_aspect(OUT_DIR / "3D_S7_PanelC_WT_vs_Q118X_CoiledCoil_Zoom.png", target_aspect=1.45, pad=36)
    im_d = crop_and_fit_aspect(OUT_DIR / "3D_S7_PanelD_CZF_HDAC5Cat_Zn_QC.png", target_aspect=1.45, pad=36)

    fig = plt.figure(figsize=(18.6, 14.8), facecolor="white")
    gs = gridspec.GridSpec(2, 2, wspace=0.055, hspace=0.145, left=0.025, right=0.975, top=0.90, bottom=0.088)

    panels = [
        (
            gs[0, 0], im_a,
            "A. S7_01 WT Ternary Overview (ZC4H2 + RNF220_Core + UBE2D1 + 3× Zn²⁺)",
            "C-term C4H2 ZnF (aa 118–224, crimson) makes 0 contacts with RNF220 or UBE2D1; excess off-target ZN_4 omitted for clarity.",
        ),
        (
            gs[0, 1], im_b,
            f"B. RNF220_RING–UBE2D1 Superposition: WT vs Q118X (Cα RMSD = {rmsd_ring_e2:.3f} Å)",
            "Static E2 recruitment fully intact (WT ipTM=0.82, 31 contacts vs Q118X ipTM=0.79, 29 contacts; RING ZN_1/ZN_2 coordinated).",
        ),
        (
            gs[1, 0], im_c,
            f"C. ZC4H2–RNF220 Coiled-Coil Core: WT vs Q118X (Cα RMSD = {rmsd_cc_core:.3f} Å)",
            "Excluding flexible linker RNF220(252–299), binding core is preserved (WT 42 contacts, ipTM=0.43 vs Q118X 39 contacts, ipTM=0.55).",
        ),
        (
            gs[1, 1], im_d,
            "D. S7_03 ZC4H2_C_ZF + HDAC5_Cat + 3× Zn²⁺ (All 3 Pockets Coordinated)",
            "All 3 Zn²⁺ correctly bound (11 ligands, 1.94–2.41 Å), yet no stable static protein–protein interface predicted (pair ipTM=0.27, pTM=0.76).",
        ),
    ]
    for spec, img, ttl, cap in panels:
        ax = fig.add_subplot(spec)
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#d1d5db"); sp.set_linewidth(1.1)
        ax.set_title(ttl, fontsize=11.0, fontweight="bold", pad=8, color="#111827")
        ax.text(0.5, -0.025, cap, transform=ax.transAxes, ha="center", va="top", fontsize=7.9, color="#374151")

    leg_chains = [
        Patch(fc="#ea580c", ec="#111111", lw=0.5, label="ZC4H2 N-term (aa 1–117)"),
        Patch(fc="#dc2626", ec="#111111", lw=0.5, label="ZC4H2 C-term / C4H2 ZnF (aa 118–224)"),
        Patch(fc="#1d4ed8", ec="#111111", lw=0.5, label="RNF220_Core (aa 220–566)"),
        Patch(fc="#0d9488", ec="#111111", lw=0.5, label="UBE2D1 (E2) / HDAC5_Cat (675–1019)"),
        Patch(fc="#f59e0b", ec="#111111", lw=0.5, alpha=0.75, label="S7_02 Q118X (superposed)"),
        Patch(fc="#94a3b8", ec="#111111", lw=0.5, alpha=0.45, label="Disordered loops (pLDDT < 50)"),
    ]
    leg_geom = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#9333ea", markeredgecolor="#4c1d95", markersize=9, label="Zn²⁺ ion (expected pocket)"),
        Line2D([0], [0], color="#7e22ce", lw=1.8, linestyle="--", label="Zn²⁺ coordination (≤ 2.8 Å)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#facc15", markeredgecolor="#854d0e", markersize=9, label="p.Q118 truncation site"),
        Line2D([0], [0], color="#db2777", lw=2.0, linestyle="--", label="High-conf. interface contact"),
    ]
    fig.legend(
        handles=leg_chains, loc="lower left", bbox_to_anchor=(0.028, 0.008), ncol=3,
        fontsize=8.1, frameon=True, facecolor="#f9fafb", edgecolor="#d1d5db",
        title="Protein Chains & Superposition", title_fontsize=8.5,
    )
    fig.legend(
        handles=leg_geom, loc="lower right", bbox_to_anchor=(0.972, 0.008), ncol=2,
        fontsize=8.1, frameon=True, facecolor="#f9fafb", edgecolor="#d1d5db",
        title="Cofactors & Interface Annotations", title_fontsize=8.5,
    )

    fig.suptitle(
        "Fig 7E: Publication 3D Renders of Stage 7 Domain-Sliced + Zn²⁺ AlphaFold 3 Complexes (Model 0)",
        fontsize=15.0, fontweight="bold", y=0.955,
    )
    for ext in ("png", "pdf"):
        out_p = S7_DIR / f"Fig7E_AF3_S7_3D_Publication_Renders.{ext}"
        fig.savefig(out_p, dpi=300, facecolor="white")
    plt.close(fig)

    # ── Interactive HTML viewer for S7_01 WT ternary ─────────────────────────
    print("Writing interactive 3D HTML viewer (S7_01 WT ternary)...", flush=True)
    inter_js = f"""
viewer.setStyle({{model:0}}, {{cartoon: {{style: "oval", thickness: 0.20, opacity: 0.16, color: "#94a3b8"}}}});
viewer.setStyle({{model:0, predicate: function(a){{ return a.chain==="A" && a.resi<=117 && a.b>=50; }}}}, {{cartoon: {{color: "#ea580c", thickness: 0.52}}}});
viewer.setStyle({{model:0, predicate: function(a){{ return a.chain==="A" && a.resi>=118 && a.b>=50; }}}}, {{cartoon: {{color: "#dc2626", thickness: 0.52}}}});
viewer.setStyle({{model:0, predicate: function(a){{ return a.chain==="B" && a.b>=50; }}}}, {{cartoon: {{color: "#1d4ed8", thickness: 0.52}}}});
viewer.setStyle({{model:0, predicate: function(a){{ return a.chain==="C" && a.b>=50; }}}}, {{cartoon: {{color: "#0d9488", thickness: 0.52}}}});
{zn_js_a}
{contact_cyl_js(s7_01_a, ring_pairs + cc_pairs, radius=0.10)}
viewer.zoomTo({{predicate: function(a){{ return a.b>=50 || a.elem==="ZN"; }}}});
viewer.zoom(0.84);
"""
    if q118:
        inter_js += f'\nviewer.addSphere({{center:{{x:{q118[0]},y:{q118[1]},z:{q118[2]}}},radius:2.0,color:"#facc15"}});'
        inter_js += "\n" + label_js("p.Q118", q118, "#854d0e", "rgba(254,249,195,0.94)", "#ca8a04", font_size=20, dy=4.5)
    write_render_html(OUT_DIR / "AF3_Stage7_Interactive_3D_Viewer.html", [pdb_a], inter_js, width=1280, height=900)
    print(f"DONE Stage 7 3D Renders in {(time.time() - t0):.1f}s!", flush=True)


if __name__ == "__main__":
    main()
