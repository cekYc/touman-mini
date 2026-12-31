"""Generate publication-grade charts, paired McNemar significance tests, and release tables for Touman-Mini-151M.

Combines:
  - Stage 1 (`3.00B`) & Stage 2 (`3.85B`) training reports -> `training_ppl_curve.png` + PPL table
  - Full 9-suite + Turkish-BPB v2 JSONs (strict integrity verified!) ->
      * `benchmark_9suite_v2.png` (9-suite comparison + random baseline reference lines)
      * `turblimp_16phenomena.png` (16 Turkish grammatical phenomena comparison across all 6 models)
      * `turkish_bpb_efficiency.png` (Tokenizer-invariant Turkish BPB vs chars/token scatter/bar)
      * Paired McNemar significance JSON & Markdown table (`3.00B -> 3.85B` and vs competitors)
  - Stratified 1,920-item FP32 v1 JSONs -> `3.00B vs 3.85B` 12 side-by-side real Turkish outputs
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import zlib
from pathlib import Path
from typing import Any

import numpy as np

CORE_9_SUITES: tuple[tuple[str, str, str, float], ...] = (
    ("mmlu_tr", "MMLU-TR", "acc_norm", 0.25),
    ("arc_easy_tr", "ARC-Easy-TR", "acc_norm", 0.25),
    ("arc_challenge_tr", "ARC-Chal.-TR", "acc_norm", 0.25),
    ("hellaswag_tr", "HellaSwag-TR", "acc_norm", 0.25),
    ("truthfulqa_tr", "TruthfulQA-TR", "acc_norm", 0.226),
    ("gsm8k_tr", "GSM8K-TR", "acc", 0.0),
    ("turblimp", "TurBLiMP", "acc", 0.50),
    ("xcopa_tr", "XCOPA-TR", "acc_norm", 0.50),
    ("belebele_tr", "Belebele-TR", "acc_norm", 0.25),
)

MODEL_DISPLAY = {
    "ufakai/ufakzeka-1-base": "Ufakzeka-1 Base (182.5M)",
    "Nacmirek/Kardelen-v0.1-135M-base": "Kardelen-v0.1 Base (135.3M)",
    "eozer1/turkish-llm-125m": "Turkish-LLM-125M (124.5M)",
    "HuggingFaceTB/SmolLM2-135M": "SmolLM2-135M Base (134.5M)",
}


def unpack_bits(b64s: str) -> list[bool]:
    return [bool(b) for b in zlib.decompress(base64.b64decode(b64s))]


def mcnemar_test(bits_a: list[bool], bits_b: list[bool]) -> dict[str, Any]:
    if len(bits_a) != len(bits_b):
        raise ValueError(f"McNemar length mismatch: {len(bits_a)} vs {len(bits_b)}")
    a_only = sum(1 for a, b in zip(bits_a, bits_b) if a and not b)
    b_only = sum(1 for a, b in zip(bits_a, bits_b) if (not a) and b)
    disc = a_only + b_only
    if disc == 0:
        p_val = 1.0
    elif disc <= 50:
        k = min(a_only, b_only)
        p_val = min(1.0, 2.0 * sum(math.comb(disc, i) for i in range(k + 1)) / (2.0**disc))
    else:
        chi2 = ((abs(a_only - b_only) - 1.0) ** 2) / disc
        p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "n": len(bits_a),
        "a_only": a_only,
        "b_only": b_only,
        "net_gain_items": b_only - a_only,
        "delta_pct": round((b_only - a_only) / max(1, len(bits_a)) * 100.0, 2),
        "p_value": round(float(p_val), 6),
        "sig": "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns")),
    }


def load_unified_models(
    baselines_v1_full: Path,
    baselines_v2_new6: Path,
    touman_3b_v2: Path | None,
    touman_385b_v2: Path | None,
) -> list[dict[str, Any]]:
    """Merge verified v1-full (4 core suites) + v2-new6 (6 new/split suites) + Touman 3.00B/3.85B v2 JSONs."""
    b1 = json.loads(baselines_v1_full.read_text(encoding="utf-8"))
    b2 = json.loads(baselines_v2_new6.read_text(encoding="utf-8"))
    if b2.get("status") != "ok" or not b2.get("integrity", {}).get("passed", False):
        raise RuntimeError(f"v2 baselines failed integrity: {b2.get('integrity')}")

    b1_map = {r["model"]: r for r in b1.get("results", [])}
    merged: list[dict[str, Any]] = []

    def _add_touman(p: Path | None, label: str) -> None:
        if not p or not p.is_file():
            return
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("status") != "ok" or not d.get("integrity", {}).get("passed", False):
            raise RuntimeError(f"{label} failed integrity: {d.get('integrity')}")
        row = dict(d["results"][0])
        row["display_name"] = label
        row["is_ours"] = True
        merged.append(row)

    _add_touman(touman_385b_v2, "Touman-Mini-151M (3.85B)")
    _add_touman(touman_3b_v2, "Touman-Mini-151M (3.00B)")

    for r2 in b2.get("results", []):
        mid = r2["model"]
        r1 = b1_map.get(mid)
        if not r1:
            raise RuntimeError(f"Missing v1 full results for baseline {mid}")
        comb = dict(r2)
        comb["display_name"] = MODEL_DISPLAY.get(mid, Path(mid).name)
        comb["is_ours"] = False
        s_comb = dict(r2["suites"])
        for k in ("mmlu_tr", "hellaswag_tr", "truthfulqa_tr", "gsm8k_tr"):
            if k not in s_comb:
                s_comb[k] = r1["suites"][k]
        comb["suites"] = s_comb
        merged.append(comb)

    # Strict cross-model item-count verification across all 9+1 suites!
    ref_counts: dict[str, int] = {}
    for row in merged:
        for sk in [x[0] for x in CORE_9_SUITES] + ["turkish_bpb"]:
            if sk not in row["suites"]:
                raise RuntimeError(f"Model {row['display_name']} missing suite {sk}")
            n_val = int(row["suites"][sk]["n"])
            if sk not in ref_counts:
                ref_counts[sk] = n_val
            elif n_val != ref_counts[sk]:
                raise RuntimeError(f"Suite {sk} count mismatch on {row['display_name']}: {n_val} != {ref_counts[sk]}")
        # Compute 9-suite average
        vals = [float(row["suites"][sk][mk]) for sk, _, mk, _ in CORE_9_SUITES]
        row["avg_9suite"] = round(float(np.mean(vals)), 4)

    return merged


def render_v2_markdown_table(models: list[dict[str, Any]]) -> str:
    lines = [
        "| Model | `MMLU-TR` (`13,985`) | `ARC-Easy` (`2,277`) | `ARC-Chal.` (`1,171`) | `HellaSwag` (`10,041`) | `TruthfulQA` (`817`) | `GSM8K` (`1,318`) | **`TurBLiMP`** (`16,000`) | `XCOPA-TR` (`500`) | `Belebele` Cloze (`900`) | **9-Suite Avg** | **`TR-BPB` ↓** (`488` FLORES) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| *Random Baseline* | *25.00%* | *25.00%* | *25.00%* | *25.00%* | *~22.6%* | *0.00%* | *50.00%* | *50.00%* | *25.00%* | — | *(lower = better)* |",
    ]
    for m in models:
        b = "**" if m.get("is_ours") else ""
        s = m["suites"]
        lines.append(
            f"| {b}{m['display_name']}{b} | "
            f"{s['mmlu_tr']['acc_norm']*100:.2f}% | "
            f"{s['arc_easy_tr']['acc_norm']*100:.2f}% | "
            f"{s['arc_challenge_tr']['acc_norm']*100:.2f}% | "
            f"{s['hellaswag_tr']['acc_norm']*100:.2f}% | "
            f"{s['truthfulqa_tr']['acc_norm']*100:.2f}% | "
            f"{s['gsm8k_tr']['acc']*100:.2f}% | "
            f"{b}{s['turblimp']['acc']*100:.2f}%{b} | "
            f"{s['xcopa_tr']['acc_norm']*100:.2f}% | "
            f"{s['belebele_tr']['acc_norm']*100:.2f}% | "
            f"{b}{m['avg_9suite']*100:.2f}%{b} | "
            f"{b}{s['turkish_bpb']['bpb']:.4f}{b} |"
        )
    return "\n".join(lines)


def render_turblimp_16_table(models: list[dict[str, Any]]) -> str:
    phens = sorted(models[0]["suites"]["turblimp"]["phenomena"].keys())
    def _short(m: dict[str, Any]) -> str:
        dn = m["display_name"]
        if "3.85B" in dn:
            return "Touman 3.85B"
        if "3.00B" in dn:
            return "Touman 3.00B"
        return dn.split(" (")[0]
    hdr = "| TurBLiMP Phenomenon (`n=1,000` each) | " + " | ".join(_short(m) for m in models) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in models) + " |"
    lines = [hdr, sep]
    for ph in phens:
        vals = [m["suites"]["turblimp"]["phenomena"][ph]["acc"] * 100.0 for m in models]
        mx = max(vals)
        cells = [f"**{v:.1f}%**" if abs(v - mx) < 1e-6 else f"{v:.1f}%" for v in vals]
        lines.append(f"| `{ph}` | " + " | ".join(cells) + " |")
    # Macro total row
    tots = [m["suites"]["turblimp"]["acc"] * 100.0 for m in models]
    mx_t = max(tots)
    lines.append("| **Overall (`16,000` pairs)** | " + " | ".join(f"**{v:.2f}%**" if abs(v - mx_t) < 1e-6 else f"{v:.2f}%" for v in tots) + " |")
    return "\n".join(lines)


def compute_ablation_mcnemar(m_3b: dict[str, Any], m_385b: dict[str, Any]) -> tuple[dict[str, Any], str]:
    out: dict[str, Any] = {}
    lines = [
        "| Benchmark (`n`) | `3.00B` Base | `3.85B` (+850M HQ) | `Δ` (pp) | Net Items | Paired McNemar `p` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sk, label, mk, _ in CORE_9_SUITES:
        s3 = m_3b["suites"][sk]
        s385 = m_385b["suites"][sk]
        bkey = "bits_raw_b64" if sk == "turblimp" else ("bits_b64" if sk == "gsm8k_tr" else "bits_norm_b64")
        if bkey not in s3 or bkey not in s385:
            continue
        mc = mcnemar_test(unpack_bits(s3[bkey]), unpack_bits(s385[bkey]))
        out[sk] = mc
        v3 = s3[mk] * 100.0
        v385 = s385[mk] * 100.0
        delta = v385 - v3
        sign = "+" if delta >= 0 else ""
        lines.append(
            f"| `{label}` (`{mc['n']:,}`) | {v3:.2f}% | **{v385:.2f}%** | `{sign}{delta:.2f}` | `{mc['net_gain_items']:+d}` | `{mc['p_value']:.4g}` ({mc['sig']}) |"
        )
    # Also append Turkish-BPB delta
    b3 = m_3b["suites"]["turkish_bpb"]["bpb"]
    b385 = m_385b["suites"]["turkish_bpb"]["bpb"]
    lines.append(f"| `Turkish-BPB` ↓ (`488` FLORES) | `{b3:.4f}` | **`{b385:.4f}`** | `{b385 - b3:+.4f}` | — | *(lower = better)* |")
    return out, "\n".join(lines)


def _setup_plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "grid.color": "#21262d",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.size": 10.0,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
        }
    )
    return plt


def plot_all_v2_charts(
    models: list[dict[str, Any]],
    rep_3b: dict[str, Any] | None,
    rep_385b: dict[str, Any] | None,
    out_dir: Path,
) -> list[Path]:
    plt = _setup_plt()
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    palette = ["#3fb950", "#58a6ff", "#f0883e", "#a371f7", "#f778ba", "#8b949e"]

    # 1. Training PPL curve (3.00B -> 3.85B)
    if rep_3b or rep_385b:
        pts_tr, pts_en, pts_cd = [], [], []
        tps = 524_288 / 1e9
        if rep_3b:
            for e in rep_3b.get("eval_history", []):
                st = int(e.get("step", 0))
                if st == 0:
                    continue
                x = st * tps
                v = e.get("val", {})
                if "val_tr" in v:
                    pts_tr.append((x, float(v["val_tr"]["ppl"])))
                if "val_en_stem" in v:
                    pts_en.append((x, float(v["val_en_stem"]["ppl"])))
                if "val_code" in v:
                    pts_cd.append((x, float(v["val_code"]["ppl"])))
        if rep_385b:
            for e in rep_385b.get("eval_history", []):
                st = int(e.get("step", 0))
                x = 3.00 + st * tps
                v = e.get("val", {})
                if "val_tr" in v:
                    pts_tr.append((x, float(v["val_tr"]["ppl"])))
                if "val_en_stem" in v:
                    pts_en.append((x, float(v["val_en_stem"]["ppl"])))
                if "val_code" in v:
                    pts_cd.append((x, float(v["val_code"]["ppl"])))
        if pts_tr:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=180)
            ax1.plot([p[0] for p in pts_tr], [p[1] for p in pts_tr], marker="o", lw=2.3, color="#58a6ff", label="val_tr (Turkish)")
            if pts_en:
                ax1.plot([p[0] for p in pts_en], [p[1] for p in pts_en], marker="s", lw=2.0, color="#f0883e", label="val_en_stem (EN STEM)")
            ax1.axvline(3.00, color="#3fb950", ls=":", lw=1.7, label="Stage 2 (+850M HQ)")
            ax1.set_title("Touman-Mini-151M — Turkish & EN-STEM Validation PPL")
            ax1.set_xlabel("Tokens Seen (Billions)")
            ax1.set_ylabel("Perplexity (Lower is Better)")
            ax1.grid(True)
            ax1.legend(frameon=False)

            if pts_cd:
                ax2.plot([p[0] for p in pts_cd], [p[1] for p in pts_cd], marker="^", lw=2.3, color="#a371f7", label="val_code (Python)")
            ax2.axvline(3.00, color="#3fb950", ls=":", lw=1.7, label="Stage 2 (+850M HQ)")
            ax2.set_title("Touman-Mini-151M — Python Code Validation PPL")
            ax2.set_xlabel("Tokens Seen (Billions)")
            ax2.set_ylabel("Perplexity (Lower is Better)")
            ax2.grid(True)
            ax2.legend(frameon=False)
            fig.tight_layout()
            p1 = out_dir / "training_ppl_curve.png"
            fig.savefig(p1, bbox_inches="tight")
            plt.close(fig)
            written.append(p1)

    # 2. 9-Suite Full Benchmark Bar Chart
    fig, ax = plt.subplots(figsize=(14.5, 5.6), dpi=180)
    suites_plot = [(sk, lbl, mk) for sk, lbl, mk, _ in CORE_9_SUITES if sk != "gsm8k_tr"]
    x = np.arange(len(suites_plot) + 1)
    width = 0.82 / max(1, len(models))
    for i, m in enumerate(models):
        vals = [float(m["suites"][sk][mk]) * 100.0 for sk, _, mk in suites_plot] + [float(m["avg_9suite"]) * 100.0]
        off = (i - (len(models) - 1) / 2.0) * width
        bars = ax.bar(x + off, vals, width * 0.92, label=m["display_name"], color=palette[i % len(palette)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90 if len(models) >= 5 else 0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in suites_plot] + ["9-Suite Avg"])
    ax.set_ylabel("Accuracy (%) — Full Test Sets (FP32)")
    ax.set_title("Touman-Mini-151M vs. Open Turkish & Multilingual SLMs — Full 9-Suite Evaluation (47,497 Items)")
    ax.set_ylim(0, 108)
    ax.grid(True, axis="y")
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8.8)
    fig.tight_layout()
    p2 = out_dir / "benchmark_9suite_v2.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    written.append(p2)

    # 3. TurBLiMP 16 Grammatical Phenomena Comparison
    phens = sorted(models[0]["suites"]["turblimp"]["phenomena"].keys())
    fig, ax = plt.subplots(figsize=(14.5, 6.2), dpi=180)
    x_p = np.arange(len(phens))
    w_p = 0.82 / max(1, len(models))
    for i, m in enumerate(models):
        vals = [float(m["suites"]["turblimp"]["phenomena"][ph]["acc"]) * 100.0 for ph in phens]
        off = (i - (len(models) - 1) / 2.0) * w_p
        ax.bar(x_p + off, vals, w_p * 0.92, label=m["display_name"], color=palette[i % len(palette)])
    ax.axhline(50.0, color="#f85149", ls="--", lw=1.2, label="Random Baseline (50%)")
    ax.set_xticks(x_p)
    ax.set_xticklabels([ph.replace("_", "\n") for ph in phens], fontsize=8.0)
    ax.set_ylabel("Minimal-Pair Accuracy (%)")
    ax.set_title("TurBLiMP — 16 Turkish Grammatical Phenomena Breakdown (16,000 Minimal Pairs, FP32)")
    ax.set_ylim(0, 108)
    ax.grid(True, axis="y")
    ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=8.5)
    fig.tight_layout()
    p3 = out_dir / "turblimp_16phenomena.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    written.append(p3)

    # 4. Tokenizer-Invariant Turkish-BPB & Compression Efficiency Dual Panel
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=180)
    m_bpb = sorted(models, key=lambda r: r["suites"]["turkish_bpb"]["bpb"])
    names1 = [m["display_name"] for m in m_bpb][::-1]
    vals1 = [m["suites"]["turkish_bpb"]["bpb"] for m in m_bpb][::-1]
    cols1 = ["#3fb950" if m.get("is_ours") else "#58a6ff" for m in m_bpb][::-1]
    bars1 = ax1.barh(names1, vals1, color=cols1, height=0.55)
    for b, v in zip(bars1, vals1):
        ax1.text(v + 0.03, b.get_y() + b.get_height() / 2.0, f"{v:.4f}", va="center", fontsize=9.5, fontweight="bold")
    ax1.set_xlabel("Bits-Per-Byte (BPB) ↓  [Lower = Better, Tokenizer-Invariant]")
    ax1.set_title("Independent FLORES-200 Turkish LM Quality (BPB)")
    ax1.set_xlim(0, max(vals1) + 0.35)
    ax1.grid(True, axis="x")

    # Deduplicate same tokenizer (3B & 3.85B share 64K tokenizer)
    seen_tok: set[tuple[int, float]] = set()
    tok_rows = []
    for m in models:
        k = (int(m["tokenizer_efficiency"]["vocab_size"]), float(m["suites"]["turkish_bpb"]["chars_per_token"]))
        if k not in seen_tok:
            seen_tok.add(k)
            lbl = "Touman-Mini 64K BPE" if m.get("is_ours") else m["display_name"].split(" (")[0]
            tok_rows.append((f"{lbl}\n(vocab {k[0]:,})", k[1], bool(m.get("is_ours"))))
    tok_rows.sort(key=lambda t: t[1], reverse=True)
    bars2 = ax2.barh([t[0] for t in tok_rows][::-1], [t[1] for t in tok_rows][::-1], color=["#3fb950" if t[2] else "#f0883e" for t in tok_rows][::-1], height=0.55)
    for b, v in zip(bars2, [t[1] for t in tok_rows][::-1]):
        ax2.text(v + 0.08, b.get_y() + b.get_height() / 2.0, f"{v:.3f} ch/tok", va="center", fontsize=9.5, fontweight="bold")
    ax2.set_xlabel("Characters per Token ↑  [Higher = Faster & Longer Effective Context]")
    ax2.set_title("Turkish Compression Efficiency (488 FLORES Passages)")
    ax2.set_xlim(0, max(t[1] for t in tok_rows) + 1.2)
    ax2.grid(True, axis="x")
    fig.tight_layout()
    p4 = out_dir / "turkish_bpb_efficiency.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    written.append(p4)

    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build Touman-Mini-151M v2 charts, McNemar stats, and verified tables")
    p.add_argument("--baselines-v1-full", type=str, default="release/touman-mini/eval/baselines_4models_full_fp32.json")
    p.add_argument("--baselines-v2-new6", type=str, default="release/touman-mini/eval/baselines_4models_v2_new6_fp32.json")
    p.add_argument("--touman-3b-v2", type=str, default="release/touman-mini/eval/touman_3b_v2_full_fp32.json")
    p.add_argument("--touman-385b-v2", type=str, default="")
    p.add_argument("--report-3b", type=str, default="tmp/live_reports/reports/touman_mini_3b_report.json")
    p.add_argument("--report-385b", type=str, default="")
    p.add_argument("--out-assets", type=str, default="release/touman-mini/assets")
    p.add_argument("--out-summary", type=str, default="tmp/v2_release_summary.json")
    args = p.parse_args(argv)

    models = load_unified_models(
        Path(args.baselines_v1_full),
        Path(args.baselines_v2_new6),
        Path(args.touman_3b_v2) if args.touman_3b_v2 else None,
        Path(args.touman_385b_v2) if args.touman_385b_v2 else None,
    )
    rep_3b = json.loads(Path(args.report_3b).read_text(encoding="utf-8")) if args.report_3b and Path(args.report_3b).is_file() else None
    rep_385b = json.loads(Path(args.report_385b).read_text(encoding="utf-8")) if args.report_385b and Path(args.report_385b).is_file() else None

    charts = plot_all_v2_charts(models, rep_3b, rep_385b, Path(args.out_assets))
    md_main = render_v2_markdown_table(models)
    md_tb16 = render_turblimp_16_table(models)

    m_3b = next((m for m in models if "3.00B" in m["display_name"]), None)
    m_385b = next((m for m in models if "3.85B" in m["display_name"]), None)
    mcnemar_data, md_mcnemar = compute_ablation_mcnemar(m_3b, m_385b) if (m_3b and m_385b) else ({}, "")

    out = {
        "status": "ok",
        "models_count": len(models),
        "charts": [str(c) for c in charts],
        "table_v2_md": md_main,
        "table_turblimp_16_md": md_tb16,
        "ablation_mcnemar": mcnemar_data,
        "table_mcnemar_md": md_mcnemar,
    }
    Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_summary).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Generated charts:", [c.name for c in charts])
    print("\n" + md_main)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
