"""Generate publication-quality charts for Touman-Mini HF Model Card, GitHub & Ceky Labs release.

Reads real JSON reports (`touman_mini_3b_report.json`, `touman_mini_3_85b_report.json`,
`fair_benchmark_all6.json`) and exports crisp high-DPI PNG charts:
  1. `training_ppl_curve.png` — Validation PPL descent (`val_tr`, `val_en_stem`, `val_code`) across 3.00B -> 3.85B.
  2. `benchmark_comparison.png` — Fair 6-model 5-suite Turkish benchmark comparison (`acc_norm`).
  3. `tokenizer_efficiency.png` — Turkish compression (`chars/token`) across all compared models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _setup_style() -> Any:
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
            "font.size": 10.5,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
        }
    )
    return plt


def plot_ppl_curves(rep_3b: dict[str, Any] | None, rep_385b: dict[str, Any] | None, out_path: Path) -> None:
    plt = _setup_style()
    pts_tr, pts_en, pts_cd = [], [], []
    toks_per_step = 524_288 / 1e9  # billions

    if rep_3b:
        for e in rep_3b.get("eval_history", []):
            st = int(e.get("step", 0))
            if st == 0:
                continue
            x = st * toks_per_step
            v = e.get("val", {})
            if "val_tr" in v:
                pts_tr.append((x, float(v["val_tr"]["ppl"])))
            if "val_en_stem" in v:
                pts_en.append((x, float(v["val_en_stem"]["ppl"])))
            if "val_code" in v:
                pts_cd.append((x, float(v["val_code"]["ppl"])))

    base_offset_b = 3.00
    if rep_385b:
        for e in rep_385b.get("eval_history", []):
            st = int(e.get("step", 0))
            x = base_offset_b + st * toks_per_step
            v = e.get("val", {})
            if "val_tr" in v:
                pts_tr.append((x, float(v["val_tr"]["ppl"])))
            if "val_en_stem" in v:
                pts_en.append((x, float(v["val_en_stem"]["ppl"])))
            if "val_code" in v:
                pts_cd.append((x, float(v["val_code"]["ppl"])))

    if not pts_tr:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    ax1.plot([p[0] for p in pts_tr], [p[1] for p in pts_tr], marker="o", lw=2.3, color="#58a6ff", label="val_tr (Turkish)")
    if pts_en:
        ax1.plot([p[0] for p in pts_en], [p[1] for p in pts_en], marker="s", lw=2.0, color="#f0883e", label="val_en_stem (EN STEM)")
    ax1.axvline(3.00, color="#3fb950", ls=":", lw=1.6, label="Stage 2 (+850M HQ Mid-Train)")
    ax1.set_title("Touman-Mini (151M) — Turkish & EN-STEM Validation PPL")
    ax1.set_xlabel("Tokens Seen (Billions)")
    ax1.set_ylabel("Perplexity (Lower is Better)")
    ax1.grid(True)
    ax1.legend(frameon=False)

    if pts_cd:
        ax2.plot([p[0] for p in pts_cd], [p[1] for p in pts_cd], marker="^", lw=2.3, color="#a371f7", label="val_code (Python)")
    ax2.axvline(3.00, color="#3fb950", ls=":", lw=1.6, label="Stage 2 (+850M HQ Mid-Train)")
    ax2.set_title("Touman-Mini (151M) — Python Code Validation PPL")
    ax2.set_xlabel("Tokens Seen (Billions)")
    ax2.set_ylabel("Perplexity (Lower is Better)")
    ax2.grid(True)
    ax2.legend(frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_comparison(bench: dict[str, Any], out_path: Path) -> None:
    plt = _setup_style()
    if bench.get("status") == "failed_integrity" or (
        isinstance(bench.get("integrity"), dict) and bench["integrity"].get("passed") is False
    ):
        raise RuntimeError(f"Refusing to plot failed_integrity benchmark payload: {bench.get('integrity')}")
    raw_rows = bench.get("results", [])
    expected_counts = bench.get("suite_counts") or {}
    for r in raw_rows:
        if r.get("status") == "error" or r.get("error") or "suites" not in r:
            raise RuntimeError(f"Refusing to plot benchmark with errored model: {r.get('model')} ({r.get('error')})")
        for sk in ("mmlu_tr", "arc_tr", "hellaswag_tr", "truthfulqa_tr", "gsm8k_tr"):
            got_n = int(r["suites"].get(sk, {}).get("n", -1))
            exp_n = int(expected_counts.get(sk, 0))
            if got_n <= 0 or (exp_n > 0 and got_n != exp_n):
                raise RuntimeError(f"Refusing to plot mismatched count for {r.get('model')} suite {sk}: n={got_n} != {exp_n}")
    rows = raw_rows
    if not rows:
        return

    labels = [r.get("display_name") or Path(r["model"]).name for r in rows]
    metrics = [
        ("mmlu_tr", "acc_norm", "MMLU-TR"),
        ("arc_tr", "acc_norm", "ARC-TR"),
        ("hellaswag_tr", "acc_norm", "HellaSwag-TR"),
        ("truthfulqa_tr", "acc_norm", "TruthfulQA-TR"),
    ]
    colors = ["#58a6ff", "#3fb950", "#f0883e", "#a371f7", "#f778ba", "#79c0ff"]

    import numpy as np

    x = np.arange(len(metrics) + 1)
    width = 0.80 / max(1, len(rows))
    fig, ax = plt.subplots(figsize=(12.5, 5.2), dpi=180)
    for idx, r in enumerate(rows):
        vals = [float(r["suites"][k][m]) * 100.0 for k, m, _ in metrics] + [float(r["mc4_avg_norm"]) * 100.0]
        offset = (idx - (len(rows) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width * 0.92, label=labels[idx], color=colors[idx % len(colors)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels([m[2] for m in metrics] + ["4-Suite Avg"])
    ax.set_ylabel("Byte-Normalized Accuracy (%)")
    ax.set_title("Fair Turkish Small-LLM Benchmark Comparison (FP32, Identical Harness)")
    ax.set_ylim(0, min(100, max(55, ax.get_ylim()[1] + 6)))
    ax.grid(True, axis="y")
    ax.legend(frameon=False, ncol=min(3, len(rows)), loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_tokenizer_efficiency(bench: dict[str, Any], out_path: Path) -> None:
    plt = _setup_style()
    rows = [r for r in bench.get("results", []) if "tokenizer_efficiency" in r]
    if not rows:
        return
    # Deduplicate Touman-Mini 3B & 3.85B if they share the same tokenizer
    seen: set[tuple[int, float]] = set()
    uniq = []
    for r in rows:
        te = r["tokenizer_efficiency"]
        key = (int(te["vocab_size"]), float(te["chars_per_token"]))
        if key not in seen:
            seen.add(key)
            uniq.append((r.get("display_name") or Path(r["model"]).name, int(te["vocab_size"]), float(te["chars_per_token"])))

    uniq.sort(key=lambda t: t[2], reverse=True)
    names = [f"{n}\n(vocab {v:,})" for n, v, _ in uniq]
    vals = [c for _, _, c in uniq]
    colors = ["#3fb950" if "Touman" in n else "#58a6ff" for n in names]

    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=180)
    bars = ax.barh(names[::-1], vals[::-1], color=colors[::-1], height=0.58)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 0.08, b.get_y() + b.get_height() / 2.0, f"{v:.2f} chars/tok", va="center", fontsize=10, fontweight="bold")
    ax.set_xlabel("Characters per Token on Held-Out Turkish Text (Higher = More Efficient)")
    ax.set_title("Turkish Tokenizer Compression Efficiency")
    ax.set_xlim(0, max(vals) + 1.1)
    ax.grid(True, axis="x")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description="Generate Touman-Mini launch plots")
    p.add_argument("--report-3b", type=str, default="")
    p.add_argument("--report-385b", type=str, default="")
    p.add_argument("--benchmark-json", type=str, default="")
    p.add_argument("--out-dir", type=str, default="release/assets")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    rep_3b = json.loads(Path(args.report_3b).read_text(encoding="utf-8")) if args.report_3b and Path(args.report_3b).is_file() else None
    rep_385b = json.loads(Path(args.report_385b).read_text(encoding="utf-8")) if args.report_385b and Path(args.report_385b).is_file() else None
    if rep_3b or rep_385b:
        plot_ppl_curves(rep_3b, rep_385b, out_dir / "training_ppl_curve.png")
        print("Wrote", out_dir / "training_ppl_curve.png")
    if args.benchmark_json and Path(args.benchmark_json).is_file():
        bench = json.loads(Path(args.benchmark_json).read_text(encoding="utf-8"))
        plot_benchmark_comparison(bench, out_dir / "benchmark_comparison.png")
        plot_tokenizer_efficiency(bench, out_dir / "tokenizer_efficiency.png")
        print("Wrote benchmark & tokenizer charts to", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
