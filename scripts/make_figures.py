#!/usr/bin/env python3
"""Poster/report figures from judge scores."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_strategies import scores  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/runs/figures"
BASE = "per_question"
# Pseudo-strategy (2026-12-12, Wesley): mixture score minus the PARTNER's baseline (DeepSeek; for DeepSeek: GLM),
# i.e. is the pair better than just using the stronger model? Drawn as triangles in the partner's colour.
VS_PARTNER = "pq_mixture@partner"
PARTNER_MARKERS = {"official_tuning": "^", "official_heldout": "v"}
# Fixed order and colour per model (Okabe-Ito, colour-blind safe); colour follows the model in every figure.
MODELS = [("DeepSeek-V4.1-Flash-1017", "DeepSeek V4.1 Flash", "#0072B2"),
          ("GLM-5.3-Flash", "GLM-5.3 Flash", "#009E73"),
          ("Mistral-Small-3.2-24B-Instruct-2506", "Mistral Small 3.2", "#E69F00"),
          ("Apertus-v1.5-70B", "Apertus 70B", "#CC79A7")]
HARNESSES = [("pq_prompt", "Prompting"), ("pq_revision", "Self-revision"), ("pq_parallel", "Parallel (2 + combine)"),
             ("pq_debate", "Debate (3 agents)"), ("pq_mixture", "Mixture (vs. own baseline)"),
             (VS_PARTNER, "Mixture vs. partner alone"),
             ("pq_textbook", "Textbook retrieval"), ("pq_wiki", "Wikipedia retrieval")]
RETRIEVAL = [("pq_textbook", "Textbook, per page"), ("pq_textbook_pp", "Textbook, per problem"),
             ("pq_wiki", "Wikipedia, per page"), ("pq_wiki_pp", "Wikipedia, per problem")]
SPLITS = [("official_tuning", "Tuning (10 exams)", "o"), ("official_heldout", "Held-out (4 exams)", "D")]
INK, MUTED, GRID = "#1f2933", "#616e7c", "#d9dee3"
SHORT = {"DeepSeek V4.1 Flash": "DeepSeek\nV4.1 Flash", "GLM-5.3 Flash": "GLM-5.3\nFlash",
         "Mistral Small 3.2": "Mistral\nSmall 3.2", "Apertus 70B": "Apertus\n70B"}  # poster labels
REPORT = False  # --report: like the poster figures (no title/footnote, value labels) but all 4 models, names *_report
POSTER = False  # --poster: large fonts, no title or footnote (the poster caption carries them), names *_poster

plt.rcParams.update({"font.family": "sans-serif", "font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "pdf.fonttype": 42})


def partner(m):
    return MODELS[1][0] if m == MODELS[0][0] else MODELS[0][0]


def diff_ci(S, s, exams, boot=10000, base=None):
    """mean(strategy - baseline) over shared exams, 95% bootstrap CI, n. None if no shared exams.
    base: another model's score dict whose baseline is subtracted instead (mixture vs. partner alone)."""
    B = (base if base is not None else S).get(BASE, {})
    common = [e for e in exams if e in S.get(s, {}) and e in B]
    if not common:
        return None
    d = [S[s][e] - B[e] for e in common]
    rng = random.Random(0)
    b = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(boot))
    return sum(d) / len(d), b[int(0.025 * boot)], b[int(0.975 * boot)], len(common)


def save(fig, name):
    name += "_poster" if POSTER else "_report" if REPORT else ""
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}.(svg|pdf|png)")


def fig_scores(data):
    fig, ax = plt.subplots(figsize=(10, 6) if POSTER or REPORT else (10, 5))
    both = all(any(data[sp][m][0].get(BASE) for m, _, _ in MODELS) for sp, _, _ in SPLITS)
    w = 0.38 if both else 0.55
    for i, (m, label, col) in enumerate(MODELS):
        for j, (split, slabel, _) in enumerate(SPLITS):
            S, exams = data[split][m]
            vals = [S[BASE][e] for e in exams if e in S.get(BASE, {})]
            if not vals:
                continue
            v = sum(vals) / len(vals)
            x = i + ((j - 0.5) * w if both else 0)
            ax.bar(x, v, w * 0.92, color=col, alpha=1.0 if j == 0 else 0.45, linewidth=0)
            ax.text(x, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=plt.rcParams["font.size"] - 1, color=INK)
    ax.set_xticks(range(len(MODELS)), [SHORT[lab] if POSTER or REPORT else lab for _, lab, _ in MODELS])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (% of points)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    handles = [Patch(color=MUTED, alpha=a, label=lab) for (sp, lab, _), a in zip(SPLITS, (1.0, 0.45))
               if any(data[sp][m][0].get(BASE) for m, _, _ in MODELS)]
    ax.legend(handles=handles, frameon=False, loc="upper right", bbox_to_anchor=(1, 1.22 if POSTER or REPORT else 1.12), ncol=2)
    if not (POSTER or REPORT):
        ax.set_title("Baseline score per model (one problem per request)", loc="left", color=INK, pad=28)
    save(fig, "fig1_model_scores")


def fig_effect(data, strategies, name, title, note):
    # Poster: only the two weak models (DeepSeek/GLM sit at the ceiling, every effect ~0; said in the caption)
    models = MODELS[2:] if POSTER else MODELS
    # Poster: one column of the 4-column template, so the two models are stacked (shared x axis)
    fig, axes = (plt.subplots(len(models), 1, figsize=(13, 2 * (0.72 * len(strategies) + 1.0)), sharex=True) if POSTER
                 else plt.subplots(1, len(models), figsize=(20, 0.95 * len(strategies) + 3) if REPORT
                                   else (15, 0.55 * len(strategies) + 2.2), sharey=True))
    lo_all, hi_all = 0, 0
    both = all(any(diff_ci(data[sp][m][0], s, data[sp][m][1], boot=50) for m, _, _ in models for s, _ in strategies)
               for sp, _, _ in SPLITS)
    for ax, (m, label, col) in zip(axes, models):
        for k, (s, _) in enumerate(strategies):
            y = len(strategies) - 1 - k
            for j, (split, _, marker) in enumerate(SPLITS):
                S, exams = data[split][m]
                pc = col
                if s == VS_PARTNER:
                    pm = partner(m)
                    r = diff_ci(S, "pq_mixture", exams, base=data[split][pm][0])
                    pc, marker = next(c for k, _, c in MODELS if k == pm), PARTNER_MARKERS[split]
                else:
                    r = diff_ci(S, s, exams)
                if r is None:
                    continue
                mean, lo, hi, n = r
                lo_all, hi_all = min(lo_all, lo), max(hi_all, hi)
                yy = y + ((0.2 if j == 0 else -0.2) if both else 0)
                ax.plot([lo, hi], [yy, yy], color=pc, linewidth=6 if POSTER else 3.5 if REPORT else 2, alpha=1.0 if j == 0 else 0.6, solid_capstyle="round")
                ax.plot(mean, yy, marker=marker, markersize=20 if POSTER else 14 if REPORT else 9, color=pc, markeredgecolor="white", markeredgewidth=2,
                        alpha=1.0 if j == 0 else 0.6)
                if (POSTER or REPORT) and (lo > 0 or hi < 0):  # label only effects whose CI excludes 0
                    ax.text(hi + 1.2, yy, f"{mean:+.0f}", va="center", ha="left", fontsize=plt.rcParams["font.size"] - 2,
                            fontweight="bold", color=INK)
        ax.axvline(0, color=MUTED, linewidth=1.2)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(SHORT[label] if REPORT else label, color=INK, fontsize=plt.rcParams["font.size"] + 2, fontweight="bold" if POSTER else "normal")
        if not (POSTER or REPORT):
            ax.set_xlabel("Change vs. baseline (points)")
        ax.tick_params(axis="y", length=0)
    pad = 2
    for ax in axes:
        ax.set_xlim(lo_all - pad, hi_all + (7 if POSTER or REPORT else pad))
    for ax in (axes if POSTER else axes[:1]):
        ax.set_yticks(range(len(strategies)), [lab for _, lab in reversed(strategies)])
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=MUTED, marker=mk, linestyle="-", markersize=8, label=lab, alpha=a)
               for (split, lab, mk), a in zip(SPLITS, (1.0, 0.6))
               if any(diff_ci(data[split][m][0], s, data[split][m][1], boot=200) for m, _, _ in models for s, _ in strategies)]
    if any(s == VS_PARTNER for s, _ in strategies):
        handles += [Line2D([], [], color=c, marker=PARTNER_MARKERS["official_tuning"], linestyle="-", markersize=8,
                           label=f"vs. {lab} alone") for k, lab, c in MODELS[:2]]
    if POSTER or REPORT:
        for h in handles:
            h.set_markersize(16); h.set_linewidth(5)
        fig.supxlabel("Change vs. baseline (points)", color=INK, y=0.02)
        fig.legend(handles=handles, frameon=False, loc="upper center", ncol=2,
                   bbox_to_anchor=(0.6, 0.0 if POSTER else -0.02))
    else:
        fig.legend(handles=handles, frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.02))
    if not (POSTER or REPORT):
        fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=15)
    if not (POSTER or REPORT):
        fig.text(0.01, -0.04, "Dot: mean over exams; bar: 95% bootstrap CI over exams. Judge: Qwen3.8-27B, mean of 2 gradings (DeepSeek, GLM on tuning: 1). " + note,
             fontsize=11, color=MUTED)
    fig.tight_layout()
    save(fig, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", nargs="+", default=["qwen38"])
    ap.add_argument("--poster", action="store_true", help="large fonts, no title/footnote; files *_poster")
    ap.add_argument("--report", action="store_true", help="all models, no title/footnote; files *_report")
    args = ap.parse_args()
    global POSTER, REPORT
    POSTER, REPORT = args.poster, args.report
    if REPORT:
        plt.rcParams.update({"font.size": 22})
    if POSTER:
        plt.rcParams.update({"font.size": 24})
    splits = json.loads((ROOT / "benchmark/splits.json").read_text(encoding="utf-8"))
    data = {sp: {m: (scores(splits[sp], args.judge, m), splits[sp]) for m, _, _ in MODELS} for sp, _, _ in SPLITS}
    fig_scores(data)
    fig_effect(data, HARNESSES, "fig2_harness_effect", "Effect of each harness on the score",
               "Mixture shows the model the answer of DeepSeek (for DeepSeek: GLM). No textbook for Systembiologie.")
    fig_effect(data, RETRIEVAL, "fig3_retrieval_pp", "Retrieval: one shared excerpt set per exam vs. excerpts per problem",
               "No textbook for Systembiologie.")


if __name__ == "__main__":
    main()
