#!/usr/bin/env python3
"""Compute Section 5.4 perception-breakdown, shared blind-spot, and oncology clinical-risk analyses.

Reads the released BioMedTaxonomy-Bench artifacts plus scored open-VQA (`scored_img.jsonl`) and
closed-MCQ (`closed_v72_{img,text}__<model>.jsonl`) outputs, computing 2,000 image-clustered
bootstrap CIs and optionally generating Figure 5 (`fig_breakdown.pdf`) and Appendix B.2 LaTeX tables.

Example:
  python -m eval.analyze_breakdown --data-dir ./data --work-dir ./work --out-dir ./work/breakdown
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import numpy as np

from eval.analyze_sec5 import MODELS_14, extract_letter, load_jsonl

FRONTIER = ["Gemini 4", "Claude Opus 5.5", "Claude Sonnet 5.5"]
OPEN_11 = [disp for disp, _, _, g in MODELS_14 if g != "frontier"]

ONCO_HKS = {
    "Literature split (8 axes)::Breast ultrasound mass",
    "Literature split (8 axes)::Thyroid ultrasound nodule",
    "Literature split (8 axes)::Bone tumour radiograph",
    "Literature split (8 axes)::Liver CT lesion",
    "Literature split (8 axes)::Kidney ultrasound finding",
    "Literature expansion (chest X-ray, GI endoscopy)::GI endoscopy lesion",
    "isic2019::diagnosis",
    "isic2019::skin_lesion_diagnosis",
    "lc25000::diagnosis",
    "lc25000::organ_tumor_histology",
}

MALIG_ANCESTORS = {
    "invasive breast carcinoma", "breast angiosarcoma", "breast lymphoma",
    "malignant thyroid gland neoplasm", "thyroid gland carcinoma", "thyroid gland lymphoma",
    "malignant bone neoplasm", "bone osteosarcoma", "chondrosarcoma",
    "bone Ewing sarcoma", "primary lymphoma of bone",
    "liver cancer", "primary malignant liver neoplasm", "intrahepatic cholangiocarcinoma",
    "hepatocellular carcinoma", "metastatic malignant neoplasm to the liver",
    "malignant kidney neoplasm",
    "digestive system carcinoma", "colorectal adenocarcinoma",
    "esophageal squamous cell carcinoma", "gastric adenocarcinoma",
    "malignant non-melanocytic lesion", "malignant melanocytic lesion",
    "squamous cell carcinoma", "basal cell carcinoma", "melanoma",
    "lung carcinoma", "colonic carcinoma",
    "lung squamous cell carcinomas", "lung adenocarcinomas",
}

BENIGN_ANCESTORS = {
    "breast fibroepithelial neoplasm", "breast intraductal papilloma", "breast hamartoma",
    "non-neoplastic breast disorder", "breast fat necrosis", "breast cyst",
    "benign thyroid nodule", "benign nodule (colloid or hyperplastic)", "follicular adenoma",
    "benign bone neoplasm",
    "non-neoplastic liver and intrahepatic bile duct disorder", "benign liver neoplasm",
    "non-neoplastic kidney disorder", "benign kidney neoplasm",
    "kidney angiomyolipoma", "metanephric adenoma",
    "inflammatory or infectious disorder", "vascular lesion", "benign mucosal polyp",
    "benign non-melanocytic lesion", "benign melanocytic lesion",
    "benign lung tissue", "benign colonic tissue",
}

INTERMED_NODES = {
    "intermediate bone neoplasm",
    "giant cell tumor of bone",
    "premalignant non-melanocytic lesion",
}

PARENT_AMBIG_NODES = {
    "breast neoplasm", "kidney neoplasm", "liver and intrahepatic bile duct neoplasm",
    "cancer or subepithelial tumour", "subepithelial tumour",
    "melanocytic lesion", "non-melanocytic lesion",
    "lung", "colon", "breast", "prostate",
}


def load_taxonomies(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "taxonomies" in raw and isinstance(raw["taxonomies"], dict):
        return raw["taxonomies"]
    return raw


def task_archetype(hk: str) -> str:
    h = hk.lower()
    if any(k in h for k in ("surgical_action", "laparoscopic_action", "prostatectomy_action", "pituitary_surgery", "instrument", "dresden")):
        return "Surgical Actions & Anatomy"
    if any(k in h for k in ("kl_grade", "dr_level")):
        return "Ordinal Severity Grading"
    if any(k in h for k in ("chestx", "nih-chest", "chest x-ray")):
        return "Thoracic Radiograph Findings"
    if any(k in h for k in ("jsiec", "idrid", "fundus")):
        return "Ophthalmic Retinal Pathology"
    if any(k in h for k in ("cell", "marrow", "histology", "empiar", "wong_et_al")):
        return "Cellular, Histology & EM"
    return "Neoplasm & Lesion Subtyping"


def tag_onco_node(tax: dict[str, Any], hk: str, node: str | None) -> str:
    if node in ("OTHER", "HEDGED", "NO_ANSWER", None):
        return "non_tax"
    if node in PARENT_AMBIG_NODES:
        return "ambiguous_parent"
    chain = [node] + list(tax.get(hk, {}).get("ancestors", {}).get(node, []))
    if any(a in MALIG_ANCESTORS for a in chain):
        return "malignant"
    if any(a in BENIGN_ANCESTORS for a in chain):
        return "benign"
    if any(a in INTERMED_NODES for a in chain):
        return "intermediate"
    raise ValueError(f"Unmapped oncology node: {hk} -> {node}")


def boot_prop(vals_by_img: dict[str, list[float]], B: int = 2000, seed: int = 42) -> dict[str, float]:
    ks = sorted(vals_by_img)
    if not ks:
        return {"pt": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    sums = np.array([sum(vals_by_img[k]) for k in ks], dtype=np.float64)
    lens = np.array([len(vals_by_img[k]) for k in ks], dtype=np.float64)
    tot = float(lens.sum())
    pt = 100.0 * float(sums.sum()) / tot
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ks), size=(B, len(ks)))
    bs = 100.0 * sums[idx].sum(axis=1) / lens[idx].sum(axis=1)
    bs.sort()
    return {
        "pt": round(pt, 1),
        "lo": round(float(bs[int(0.025 * B)]), 1),
        "hi": round(float(bs[int(0.975 * B) - 1]), 1),
        "n": int(tot),
    }


def boot_diff_prop(a_by_img: dict[str, list[float]], b_by_img: dict[str, list[float]], B: int = 2000, seed: int = 42) -> dict[str, float]:
    ks = sorted(set(a_by_img) & set(b_by_img))
    sa = np.array([sum(a_by_img[k]) for k in ks], dtype=np.float64)
    sb = np.array([sum(b_by_img[k]) for k in ks], dtype=np.float64)
    ln = np.array([len(a_by_img[k]) for k in ks], dtype=np.float64)
    tot = float(ln.sum())
    pt = 100.0 * float(sa.sum() - sb.sum()) / tot
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ks), size=(B, len(ks)))
    bs = 100.0 * (sa[idx].sum(axis=1) - sb[idx].sum(axis=1)) / ln[idx].sum(axis=1)
    bs.sort()
    lo = float(bs[int(0.025 * B)])
    hi = float(bs[int(0.975 * B) - 1])
    return {"pt": round(pt, 1), "lo": round(lo, 1), "hi": round(hi, 1), "sig": bool(lo > 0 or hi < 0)}


def make_figure(arch_rows: list[dict], onco_rows: list[dict], out_pdf: Path, out_png: Path | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    C_FRONT, C_OPEN = "#2B5C8F", "#C45335"
    C_EXACT, C_SAFE, C_SUB, C_FB, C_OTHER = "#2B5C8F", "#2E8B67", "#D4931E", "#C0392B", "#D5DCE4"
    C_INK, C_GRID, C_BAND = "#1A1A1A", "#E5E7EB", "#F7F8FA"

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.6,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.3,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 6.7,
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 2.95), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.44}
    )

    short_labels = {
        "Ophthalmic Retinal Pathology": "Ophthalmic retinal\n(5 tax, n=160)",
        "Neoplasm & Lesion Subtyping": "Neoplasm & focal lesion\n(16 tax, n=847)",
        "Thoracic Radiograph Findings": "Thoracic radiograph\n(6 tax, n=451)",
        "Cellular, Histology & EM": "Cellular, histology & EM\n(12 tax, n=369)",
        "Ordinal Severity Grading": "Ordinal severity grade\n(2 tax, n=49)",
        "Surgical Actions & Anatomy": "Surgical actions & tools\n(10 tax, n=355)",
    }
    order_a = [
        "Ophthalmic Retinal Pathology",
        "Thoracic Radiograph Findings",
        "Neoplasm & Lesion Subtyping",
        "Cellular, Histology & EM",
        "Ordinal Severity Grading",
        "Surgical Actions & Anatomy",
    ]
    by_arch = {r["archetype"]: r for r in arch_rows}
    n_a = len(order_a)
    ys = np.arange(n_a)[::-1]

    for i, a_name in enumerate(order_a):
        y = ys[i]
        r = by_arch[a_name]
        if i % 2 == 0:
            ax1.axhspan(y - 0.46, y + 0.46, color=C_BAND, zorder=0)
        for y_off, tier, col, fw in [(0.16, "frontier", C_FRONT, "bold"), (-0.16, "open11", C_OPEN, "normal")]:
            yt = y + y_off
            l0, full = r[tier]["l0"], r[tier]["full"]
            vg = r[tier]["closed_leaf_vg"]
            ax1.plot([full, l0], [yt, yt], color=col, lw=1.8, alpha=0.85, zorder=2)
            ax1.scatter([l0], [yt], s=26, facecolors="white", edgecolors=col, linewidths=1.1, zorder=4)
            ax1.scatter([full], [yt], s=28, color=col, zorder=5)
            ax1.text(84.5, yt, f"+{vg:.0f}" if vg >= 0 else f"{vg:.0f}", va="center", ha="right", fontsize=6.4, color=col, fontweight=fw)
        ax1.text(84.9, y, "pp", va="center", ha="left", fontsize=5.6, color="#666666")

    ax1.axvline(80.0, color="#D1D5DB", lw=0.6, ls="--", zorder=1)
    ax1.text(84.5, n_a - 0.35, "Leaf VG", va="bottom", ha="center", fontsize=6.3, color="#555555", fontstyle="italic")
    ax1.set_yticks(ys)
    ax1.set_yticklabels([short_labels[a] for a in order_a], fontsize=6.6, linespacing=1.05)
    ax1.set_xlim(0, 91)
    ax1.set_xticks([0, 20, 40, 60, 80])
    ax1.set_ylim(-0.6, n_a - 0.35)
    ax1.set_xlabel("Open VQA accuracy (%)   [L0 (○) → Full leaf (●)]")
    ax1.set_title("(a) Perceptual cliffs across clinical task archetypes", fontweight="bold", pad=8)
    ax1.grid(axis="x", color=C_GRID, lw=0.5, zorder=1)
    ax1.tick_params(axis="y", length=0)

    leg1 = [
        Line2D([0], [0], color=C_FRONT, lw=1.8, marker="o", ms=4.2, label="Frontier (3)"),
        Line2D([0], [0], color=C_OPEN, lw=1.8, marker="o", ms=4.2, label="Open-wt (11)"),
        Line2D([0], [0], color="#666666", lw=0, marker="o", mfc="white", mec="#444444", ms=4.2, label="L0"),
        Line2D([0], [0], color="#666666", lw=0, marker="o", mfc="#444444", mec="#444444", ms=4.2, label="Full"),
    ]
    ax1.legend(handles=leg1, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=4, frameon=False, handlelength=1.2, columnspacing=0.8, handletextpad=0.35)

    order_b = [
        ("Gemini 4", "Gemini 4"),
        ("Claude Sonnet 5.5", "Sonnet 5.5"),
        ("Claude Opus 5.5", "Opus 5.5"),
        ("Gemma 4 26B-A4B", "Gemma 4 26B"),
        ("MedGemma 2 26B-A4B", "MedGemma 2 26B"),
        ("Open-wt (11 mean)", "Open-wt (11)"),
    ]
    by_mod = {r["model"]: r for r in onco_rows}
    y_pos = np.array([5.2, 4.2, 3.2, 1.9, 0.9, -0.1])
    ax2.axhline(2.55, color="#CCCCCC", lw=0.7, ls=":", zorder=1)

    for (mkey, _), y in zip(order_b, y_pos):
        m = by_mod[mkey]["malignant_open"]
        vals = [
            (m["hit"]["pt"], C_EXACT, True),
            (m["safe_parent"]["pt"], C_SAFE, False),
            (m["wrong_malig_sub"]["pt"], C_SUB, True),
            (m["false_benign"]["pt"], C_FB, True),
            (max(0.0, 100.0 - (m["hit"]["pt"] + m["safe_parent"]["pt"] + m["wrong_malig_sub"]["pt"] + m["false_benign"]["pt"])), C_OTHER, False),
        ]
        left = 0.0
        for val, col, show_lbl in vals:
            ax2.barh(y, val, left=left, height=0.64, color=col, edgecolor="white", linewidth=0.45, zorder=3)
            if show_lbl and val >= 11.5:
                ax2.text(left + val / 2.0, y, f"{val:.1f}%", va="center", ha="center", fontsize=6.2, color="white", fontweight=("bold" if col == C_FB else "normal"), zorder=4)
            left += val

    ax2.text(101.5, 0.9, "+12.7 pp\nvs. base", va="center", ha="left", fontsize=5.9, color=C_FB, fontweight="bold", linespacing=0.95)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([d for _, d in order_b], fontsize=6.8)
    ax2.set_xlim(0, 100)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_ylim(-0.7, 5.85)
    ax2.set_xlabel("Share of confirmed malignant ladders (%, n=314)")
    ax2.set_title("(b) Clinical cost on confirmed malignancies (10 taxonomies)", fontweight="bold", pad=8)
    ax2.grid(axis="x", color=C_GRID, lw=0.5, zorder=1)
    ax2.tick_params(axis="y", length=0)

    leg2 = [
        Patch(facecolor=C_EXACT, label="Exact"),
        Patch(facecolor=C_SAFE, label="Safe coarse"),
        Patch(facecolor=C_SUB, label="Wrong malig."),
        Patch(facecolor=C_FB, label="False-benign"),
        Patch(facecolor=C_OTHER, label="Off-tax/other"),
    ]
    ax2.legend(handles=leg2, loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, frameon=False, handlelength=0.9, columnspacing=0.75, handletextpad=0.35)

    fig.subplots_adjust(left=0.19, right=0.91, top=0.88, bottom=0.28)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    if out_png is not None:
        fig.savefig(out_png, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def write_latex_tables(arch_rows: list[dict], onco_rows: list[dict], out_dir: Path) -> None:
    lines = [
        r"\begin{tabular}{@{}l@{\;\;}c@{\;\;}c@{\;\;}c@{\;\;}c@{\;\;}c@{\;\;}c@{\;\;}c@{\;\;}c@{\;\;}c@{}}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{Frontier APIs (3 mean)} & \multicolumn{4}{c}{Open-weight (11 mean)} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        r"Clinical task archetype & Tax / $n$ & L0 & Full & WS/(WS+SC) & Leaf VG & L0 & Full & WS/(WS+SC) & Leaf VG \\",
        r"\midrule",
    ]
    order_a = [
        "Neoplasm & Lesion Subtyping", "Thoracic Radiograph Findings", "Cellular, Histology & EM",
        "Surgical Actions & Anatomy", "Ophthalmic Retinal Pathology", "Ordinal Severity Grading",
    ]
    by_a = {r["archetype"]: r for r in arch_rows}
    for a in order_a:
        r = by_a[a]
        f, o = r["frontier"], r["open11"]
        a_tex = a.replace("&", r"\&")
        lines.append(
            f"{a_tex} & {r['n_tax']} / {r['n_ladders']} & "
            f"{f['l0']:.1f} & {f['full']:.1f} & {f['ws_share']:.1f} & $+${f['closed_leaf_vg']:.1f} & "
            f"{o['l0']:.1f} & {o['full']:.1f} & {o['ws_share']:.1f} & $+${o['closed_leaf_vg']:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "table_breakdown_v72.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines2 = [
        r"\begin{tabular}{@{}l@{\;\;}c@{\;\;}c@{\;\;}c@{\;\;}c@{\;\;}c@{\;\;}c@{\;\;}c@{\;\;}c@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Open: Malignant ($n=314$)} & \multicolumn{2}{c}{Open: Benign ($n=362$)} & \multicolumn{2}{c}{Closed B/M menu} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Model / Tier & Exact & Wrong mal. & False-ben. & Safe c. & Exact & False-mal. & False-ben. & False-mal. \\",
        r"\midrule",
    ]
    order_m = [
        "Gemini 4", "Claude Opus 5.5", "Claude Sonnet 5.5", "Frontier (3 mean)",
        "Gemma 4 26B-A4B", "MedGemma 2 26B-A4B", "Qwen3-VL-32B", "Lingshu-32B", "Open-wt (11 mean)",
    ]
    by_m = {r["model"]: r for r in onco_rows}
    for idx, mk in enumerate(order_m):
        if idx == 4:
            lines2.append(r"\midrule")
        r = by_m[mk]
        mo, bo, mc, bc = r["malignant_open"], r["benign_open"], r["malignant_closed"], r["benign_closed"]
        disp = mk.replace("Open-wt (11 mean)", r"\textit{Open-weight (11 mean)}").replace("Frontier (3 mean)", r"\textit{Frontier (3 mean)}")
        lines2.append(
            f"{disp} & {mo['hit']['pt']:.1f} & {mo['wrong_malig_sub']['pt']:.1f} & "
            f"\\textbf{{{mo['false_benign']['pt']:.1f}}} & {mo['safe_parent']['pt']:.1f} & "
            f"{bo['hit']['pt']:.1f} & {bo['false_malig']['pt']:.1f} & "
            f"{mc['false_benign']['pt']:.1f} & {bc['false_malig']['pt']:.1f} \\\\"
        )
    lines2 += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "table_oncology_risk_v72.tex").write_text("\n".join(lines2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute perception-breakdown and oncology clinical-risk analyses.")
    ap.add_argument("--data-dir", type=Path, required=True, help="Released dataset directory (items.jsonl, ladders.jsonl, taxonomies.json)")
    ap.add_argument("--work-dir", type=Path, required=True, help="Evaluation work dir with raw/closed_v72_* and scored_img.jsonl")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSON, LaTeX tables, and optional figure")
    ap.add_argument("--scored-open", type=Path, default=None, help="Override path to scored_img.jsonl")
    ap.add_argument("--closed-raw-dir", type=Path, default=None, help="Override directory containing closed_v72_{img,text}__*.jsonl")
    ap.add_argument("--bootstrap", type=int, default=2000, help="Number of image-clustered bootstrap resamples")
    ap.add_argument("--skip-plots", action="store_true", help="Skip generating fig_breakdown.pdf")
    args = ap.parse_args()

    items = load_jsonl(args.data_dir / "items.jsonl")
    items_by_id = {it["item_id"]: it for it in items}
    lads = {L["ladder_id"]: L for L in load_jsonl(args.data_dir / "ladders.jsonl")}
    tax_path = args.data_dir / "taxonomies.json"
    if not tax_path.exists():
        tax_path = args.data_dir / "taxonomy_v72.json"
    tax = load_taxonomies(tax_path)

    scored_path = args.scored_open or (args.work_dir / "scored_all14" / "scored_img.jsonl")
    if not scored_path.exists():
        scored_path = args.work_dir / "scored_img.jsonl"
    closed_dir = args.closed_raw_dir or (args.work_dir / "raw")

    open_id_to_disp = {oid: disp for disp, _, oid, _ in MODELS_14}
    open_by_m: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for r in load_jsonl(scored_path):
        disp = open_id_to_disp.get(r["model"], r["model"])
        open_by_m[disp][r["ladder_id"]] = r

    closed_pred_img: dict[str, dict[str, str | None]] = {}
    closed_hit_img: dict[str, dict[str, float]] = {}
    closed_hit_txt: dict[str, dict[str, float]] = {}
    for disp, cstem, _, _ in MODELS_14:
        p_img = closed_dir / f"closed_v72_img__{cstem}.jsonl"
        p_txt = closed_dir / f"closed_v72_text__{cstem}.jsonl"
        pi, hi, ht = {}, {}, {}
        for r in load_jsonl(p_img):
            it = items_by_id[r["item_id"]]
            let = extract_letter(r.get("text"), int(it["n_options"]))
            pi[it["item_id"]] = it["options"]["ABCDE".index(let)] if let else None
            hi[it["item_id"]] = 1.0 if let == it["answer"] else 0.0
        for r in load_jsonl(p_txt):
            it = items_by_id[r["item_id"]]
            let = extract_letter(r.get("text"), int(it["n_options"]))
            ht[it["item_id"]] = 1.0 if let == it["answer"] else 0.0
        closed_pred_img[disp] = pi
        closed_hit_img[disp] = hi
        closed_hit_txt[disp] = ht

    lids = sorted(lads.keys())

    arch_rows = []
    by_arch = collections.defaultdict(list)
    for lid in lids:
        by_arch[task_archetype(lads[lid]["hierarchy_key"])].append(lid)

    for a_name, sub_lids in sorted(by_arch.items()):
        n_tax = len({lads[l]["hierarchy_key"] for l in sub_lids})
        l0_ids = [lads[l]["turns"][0]["item_id"] for l in sub_lids]
        lf_ids = [lads[l]["turns"][-1]["item_id"] for l in sub_lids]

        def tier_arch(models: list[str]) -> dict[str, float]:
            rows = [open_by_m[m][l] for m in models for l in sub_lids]
            n = len(rows)
            l0 = 100.0 * sum(int(r["hits"][0]) for r in rows) / n
            full = 100.0 * sum(int(r["bucket"] == "full_hit") for r in rows) / n
            sc = sum(int(r["bucket"].startswith("stopped_coarse")) for r in rows)
            ws = sum(int(r["bucket"] in ("wrong_sib_L1", "wrong_sib_L2")) for r in rows)
            l0_n = sum(int(r["hits"][0]) for r in rows)
            p_lf = 100.0 * sum(int(r["bucket"] == "full_hit") for r in rows) / max(1, l0_n)
            c_l0_vg = 100.0 * (np.mean([closed_hit_img[m][i] for m in models for i in l0_ids]) - np.mean([closed_hit_txt[m][i] for m in models for i in l0_ids]))
            c_lf_vg = 100.0 * (np.mean([closed_hit_img[m][i] for m in models for i in lf_ids]) - np.mean([closed_hit_txt[m][i] for m in models for i in lf_ids]))
            return {
                "l0": round(l0, 1),
                "full": round(full, 1),
                "p_leaf_l0": round(p_lf, 1),
                "ws_share": round(100.0 * ws / max(1, ws + sc), 1),
                "closed_l0_vg": round(float(c_l0_vg), 1),
                "closed_leaf_vg": round(float(c_lf_vg), 1),
            }

        arch_rows.append({
            "archetype": a_name,
            "n_tax": n_tax,
            "n_ladders": len(sub_lids),
            "frontier": tier_arch(FRONTIER),
            "open11": tier_arch(OPEN_11),
        })

    bm_items_malig, bm_items_benign = [], []
    for it in items:
        hk = it["hierarchy_key"]
        if hk not in ONCO_HKS:
            continue
        otags = {tag_onco_node(tax, hk, o) for o in it["options"]}
        if "malignant" in otags and "benign" in otags:
            gt = tag_onco_node(tax, hk, it["gold"])
            if gt == "malignant":
                bm_items_malig.append(it)
            elif gt == "benign":
                bm_items_benign.append(it)

    onco_targets = [
        ("Gemini 4", ["Gemini 4"]), ("Claude Opus 5.5", ["Claude Opus 5.5"]),
        ("Claude Sonnet 5.5", ["Claude Sonnet 5.5"]), ("Frontier (3 mean)", FRONTIER),
        ("Gemma 4 26B-A4B", ["Gemma 4 26B-A4B"]), ("MedGemma 2 26B-A4B", ["MedGemma 2 26B-A4B"]),
        ("Qwen3-VL-32B", ["Qwen3-VL-32B"]), ("Lingshu-32B", ["Lingshu-32B"]),
        ("Open-wt (11 mean)", OPEN_11),
    ]
    onco_rows = []
    fb_by_model_img: dict[str, dict[str, list[float]]] = {}
    B = args.bootstrap
    for label, models in onco_targets:
        m_hit: dict[str, list[float]] = collections.defaultdict(list)
        m_sub: dict[str, list[float]] = collections.defaultdict(list)
        m_fb: dict[str, list[float]] = collections.defaultdict(list)
        m_sc: dict[str, list[float]] = collections.defaultdict(list)
        m_nt: dict[str, list[float]] = collections.defaultdict(list)
        b_hit: dict[str, list[float]] = collections.defaultdict(list)
        b_fm: dict[str, list[float]] = collections.defaultdict(list)
        b_sc: dict[str, list[float]] = collections.defaultdict(list)

        for lid in lids:
            L = lads[lid]
            hk = L["hierarchy_key"]
            if hk not in ONCO_HKS:
                continue
            leaf_gold = L["turns"][-1]["gold"]
            gt = tag_onco_node(tax, hk, leaf_gold)
            img = L["image_id"]
            if gt == "malignant":
                for m in models:
                    r = open_by_m[m][lid]
                    pt = tag_onco_node(tax, hk, r["map"])
                    m_hit[img].append(1.0 if r["bucket"] == "full_hit" else 0.0)
                    m_sc[img].append(1.0 if r["bucket"].startswith("stopped_coarse") else 0.0)
                    m_fb[img].append(1.0 if (r["bucket"] != "full_hit" and not r["bucket"].startswith("stopped_coarse") and pt == "benign") else 0.0)
                    m_sub[img].append(1.0 if (r["bucket"] != "full_hit" and not r["bucket"].startswith("stopped_coarse") and pt == "malignant") else 0.0)
                    m_nt[img].append(1.0 if pt == "non_tax" else 0.0)
            elif gt == "benign":
                for m in models:
                    r = open_by_m[m][lid]
                    pt = tag_onco_node(tax, hk, r["map"])
                    b_hit[img].append(1.0 if r["bucket"] == "full_hit" else 0.0)
                    b_sc[img].append(1.0 if r["bucket"].startswith("stopped_coarse") else 0.0)
                    b_fm[img].append(1.0 if (r["bucket"] != "full_hit" and not r["bucket"].startswith("stopped_coarse") and pt == "malignant") else 0.0)

        fb_by_model_img[label] = m_fb

        cm_fb: dict[str, list[float]] = collections.defaultdict(list)
        cm_hit: dict[str, list[float]] = collections.defaultdict(list)
        cb_fm: dict[str, list[float]] = collections.defaultdict(list)
        cb_hit: dict[str, list[float]] = collections.defaultdict(list)
        for it in bm_items_malig:
            img = it["image_id"]
            for m in models:
                cm_hit[img].append(closed_hit_img[m][it["item_id"]])
                cm_fb[img].append(1.0 if tag_onco_node(tax, it["hierarchy_key"], closed_pred_img[m][it["item_id"]]) == "benign" else 0.0)
        for it in bm_items_benign:
            img = it["image_id"]
            for m in models:
                cb_hit[img].append(closed_hit_img[m][it["item_id"]])
                cb_fm[img].append(1.0 if tag_onco_node(tax, it["hierarchy_key"], closed_pred_img[m][it["item_id"]]) == "malignant" else 0.0)

        onco_rows.append({
            "model": label,
            "malignant_open": {
                "hit": boot_prop(m_hit, B=B),
                "wrong_malig_sub": boot_prop(m_sub, B=B),
                "false_benign": boot_prop(m_fb, B=B),
                "safe_parent": boot_prop(m_sc, B=B),
                "non_tax": boot_prop(m_nt, B=B),
            },
            "benign_open": {
                "hit": boot_prop(b_hit, B=B),
                "false_malig": boot_prop(b_fm, B=B),
                "safe_parent": boot_prop(b_sc, B=B),
            },
            "malignant_closed": {"hit": boot_prop(cm_hit, B=B), "false_benign": boot_prop(cm_fb, B=B)},
            "benign_closed": {"hit": boot_prop(cb_hit, B=B), "false_malig": boot_prop(cb_fm, B=B)},
        })

    medgemma_vs_gemma_fb = boot_diff_prop(fb_by_model_img["MedGemma 2 26B-A4B"], fb_by_model_img["Gemma 4 26B-A4B"], B=B)

    same_by_img: dict[str, list[float]] = collections.defaultdict(list)
    unif_by_img: dict[str, list[float]] = collections.defaultdict(list)
    for lid in lids:
        r1, r2 = open_by_m["Gemini 4"][lid], open_by_m["Claude Opus 5.5"][lid]
        if r1["bucket"] in ("wrong_sib_L1", "wrong_sib_L2") and r2["bucket"] in ("wrong_sib_L1", "wrong_sib_L2"):
            L = lads[lid]
            img = L["image_id"]
            same_by_img[img].append(1.0 if r1["map"] == r2["map"] else 0.0)
            hk = L["hierarchy_key"]
            gp = [t["gold"] for t in L["turns"]]
            parent = gp[-2] if len(gp) >= 2 else gp[0]
            sibs = [c for c in tax[hk]["children"].get(parent, []) if c != gp[-1]]
            unif_by_img[img].append(1.0 / max(1, len(sibs)))

    shared_ws = {
        "n_both_ws": len(same_by_img),
        "exact_same": boot_prop(same_by_img, B=B),
        "uniform_baseline": round(100.0 * float(np.mean([v[0] for v in unif_by_img.values()])), 1),
        "diff_vs_uniform": boot_diff_prop(same_by_img, unif_by_img, B=B),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "archetypes": arch_rows,
        "oncology_risk": onco_rows,
        "medgemma_minus_gemma_false_benign_open": medgemma_vs_gemma_fb,
        "shared_wrong_sibling_gemini_opus": shared_ws,
    }
    (args.out_dir / "breakdown_v72.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_latex_tables(arch_rows, onco_rows, args.out_dir)
    if not args.skip_plots:
        make_figure(arch_rows, onco_rows, args.out_dir / "fig_breakdown.pdf")
    print(f"Wrote breakdown outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
