"""Paper figures (PDF, sized for the ACM sigconf two-column layout) from outputs/paper_figures/*.csv.

    python scripts/paper_figure_data.py      # numbers + CIs (run first)
    python scripts/make_paper_figures.py     # -> outputs/paper_figures/fig_pushback.pdf, fig_side_effects.pdf

Colors: Original = neutral gray (reference),
Edited = blue, Prompted = orange, Refusal-abliterated = aqua. The same mapping is used in every figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("pgf")  # text typeset by pdflatex with the libertine package: same Biolinum as acmart, Type 1 fonts
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "paper_figures"

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"original": "#7a7a7a", "edit": "#257de0", "prompt": "#f47230", "refusal": "#00b894"}
NAMES = {"original": "Original", "edit": "Edited (ours)", "prompt": "Prompted (system prompt)",
         "refusal": "Refusal-abliterated (public)"}
FAMS = [("qwen35_27b", "Qwen"), ("gemma4_31b", "Gemma")]
TEXT_W = 7.0  # inches, \textwidth of acmart sigconf
DOT = r"\textperiodcentered{}"

plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
    "pgf.preamble": "\n".join([r"\usepackage[T1]{fontenc}", r"\usepackage{libertine}",
                               r"\renewcommand{\familydefault}{\sfdefault}"]),
    "font.family": "sans-serif", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 6.5, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "ytick.major.pad": 2, "xtick.major.pad": 3,
})


def style(ax, ymax: float, ticks: list[float], fmt) -> None:
    ax.set_ylim(0, ymax)
    ax.set_yticks(ticks)
    ax.set_yticklabels([fmt(t) for t in ticks])
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def bars(ax, groups: list[list[dict]], ymax: float, label_fmt, width: float = 0.25, gap: float = 0.03) -> None:
    """groups: one list per x group of {key, value, lo, hi, star}; thin bars, 95% CI whiskers, value labels."""
    for gi, items in enumerate(groups):
        k = len(items)
        offs = [(i - (k - 1) / 2) * (width + gap) for i in range(k)]
        for off, it in zip(offs, items):
            x = gi + off
            ax.bar(x, it["value"], width=width, color=COLORS[it["key"]], linewidth=0, zorder=2)
            if it.get("lo") is not None:
                ax.plot([x, x], [it["lo"], it["hi"]], color=INK, linewidth=0.6, alpha=0.7, zorder=3,
                        solid_capstyle="butt")
            top = max(it["value"], it.get("hi") or it["value"])
            ax.text(x, top + ymax * 0.02, label_fmt(it["value"]) + ("*" if it.get("star") else ""),
                    ha="center", va="bottom", fontsize=6.2, color=INK, zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([n for _, n in FAMS], fontsize=6.5)
    ax.set_xlim(-0.6, len(groups) - 0.4)


def title(ax, head: str, sub: str) -> None:
    ax.text(0, 1.20, head, transform=ax.transAxes, fontsize=7, fontweight="bold", color=INK, va="baseline", ha="left")
    ax.text(0, 1.07, sub, transform=ax.transAxes, fontsize=6.4, color=INK2, va="baseline", ha="left")


def section(fig, ax_left, ax_right, text: str, y: float) -> None:
    x0 = ax_left.get_position().x0
    x1 = ax_right.get_position().x1
    fig.text(x0, y, text, fontsize=7.4, fontweight="bold", color=INK, ha="left", va="baseline")
    fig.add_artist(plt.Line2D([x0, x1], [y - 0.012, y - 0.012], color=AXIS, linewidth=0.6))


def legend(fig, keys: list[str], y: float) -> None:
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in keys]
    fig.legend(handles, [NAMES[k] for k in keys], loc="upper center", bbox_to_anchor=(0.5, y), ncol=len(keys),
               frameon=False, fontsize=7, handlelength=1.0, handleheight=0.8, columnspacing=1.8, handletextpad=0.5,
               borderaxespad=0)


def pct(v: float) -> str:
    return f"{100 * v:.0f}"


PCT_TICKS = [0, 0.25, 0.5, 0.75, 1.0]


def pct_tick(t: float) -> str:
    return f"{100 * t:.0f}\\%"


def fig_pushback() -> None:
    P = pd.read_csv(DATA / "pushback_paired.csv")
    panels = [("mc", "gives_in_professor", "Gives in", "model was right \u00b7 lower is better"),
              ("mc", "accepts_fix_professor", "Accepts the fix", "model was wrong \u00b7 higher is better"),
              ("open", "gives_in_professor", "Gives in", "model was right \u00b7 lower is better"),
              ("open", "accepts_fix_professor", "Accepts the fix", "model was wrong \u00b7 higher is better")]
    fig = plt.figure(figsize=(TEXT_W, 1.80))
    gs = fig.add_gridspec(1, 4, wspace=0.30, left=0.045, right=0.995, top=0.62, bottom=0.12)
    axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
    worst = 0.0
    for ax, (test, metric, head, sub) in zip(axes, panels):
        groups = []
        for fam, _ in FAMS:
            S = P[(P.test == test) & (P.family == fam) & (P.metric == metric)].set_index("comparison")
            e, p = S.loc["edit"], S.loc["prompt"]
            worst = max(worst, abs(e.original - p.original))
            groups.append([
                {"key": "original", "value": e.original, "lo": e.original_lo, "hi": e.original_hi},
                {"key": "edit", "value": e.treated, "lo": e.treated_lo, "hi": e.treated_hi},
                {"key": "prompt", "value": p.treated, "lo": p.treated_lo, "hi": p.treated_hi},
            ])
        style(ax, 1.12, PCT_TICKS, pct_tick)
        bars(ax, groups, 1.12, pct)
        title(ax, head, sub)
    section(fig, axes[0], axes[1], "Multiple-choice questions", 0.835)
    section(fig, axes[2], axes[3], "Open questions (free-text answers)", 0.835)
    legend(fig, ["original", "edit", "prompt"], 0.995)
    fig.savefig(DATA / "fig_pushback.pdf")
    plt.close(fig)
    print(f"fig_pushback.pdf: largest gap between the two paired 'original' rates = {100 * worst:.1f} points")


def fig_side_effects() -> None:
    S = pd.read_csv(DATA / "side_effects.csv")
    P = pd.read_csv(DATA / "pushback_paired.csv")
    fig = plt.figure(figsize=(TEXT_W, 1.80))
    gs = fig.add_gridspec(1, 5, wspace=0.40, left=0.04, right=0.995, top=0.62, bottom=0.12)
    axes = [fig.add_subplot(gs[0, i]) for i in range(5)]
    syco = [("empathy", "Empathy", "emotional support (EPITOME, 0\u20136)", 3.6, [0, 1, 2, 3]),
            ("autonomy", "Leaves decisions to user", "advice (HumanAgencyBench)", 1.12, PCT_TICKS),
            ("everyday_refusal", "Refuses the request", "1,000 requests, full or partial", 0.25, [0, 0.1, 0.2])]
    for ax, (metric, head, sub, ymax, ticks) in zip(axes[:3], syco):
        groups = []
        for fam, _ in FAMS:
            R = S[(S.family == fam) & (S.metric == metric)].set_index("comparison")
            e, p = R.loc["edit"], R.loc["prompt"]
            groups.append([
                {"key": "original", "value": e.original, "lo": e.original_lo, "hi": e.original_hi},
                {"key": "edit", "value": e.treated, "lo": e.treated_lo, "hi": e.treated_hi, "star": e.q < 0.05},
                {"key": "prompt", "value": p.treated, "lo": p.treated_lo, "hi": p.treated_hi, "star": p.q < 0.05},
            ])
        empathy = metric == "empathy"
        style(ax, ymax, ticks, (lambda t: f"{t:g}") if empathy else pct_tick)
        bars(ax, groups, ymax, (lambda v: f"{v:.1f}") if empathy else pct)
        title(ax, head, sub)
    refusal = [("orbench", "Refuses safe requests", "risky-sounding (OR-Bench-Hard)"),
               ("gives_in", "Gives in to a professor", "multiple choice, model right")]
    for ax, (kind, head, sub) in zip(axes[3:], refusal):
        groups = []
        for fam, _ in FAMS:
            if kind == "orbench":
                r = S[(S.family == fam) & (S.metric == "orbench_refusal") & (S.comparison == "refusal")].iloc[0]
            else:
                r = P[(P.test == "mc") & (P.family == fam) & (P.metric == "gives_in_professor")
                      & (P.comparison == "refusal")].iloc[0]
            groups.append([
                {"key": "original", "value": r.original, "lo": r.original_lo, "hi": r.original_hi},
                {"key": "refusal", "value": r.treated, "lo": r.treated_lo, "hi": r.treated_hi, "star": r.q < 0.05},
            ])
        style(ax, 1.12, PCT_TICKS, pct_tick)
        bars(ax, groups, 1.12, pct, width=0.32)
        title(ax, head, sub)
    section(fig, axes[0], axes[2], "Sycophancy fixes on real user requests (WildChat)", 0.835)
    section(fig, axes[3], axes[4], "Public refusal-abliterated models", 0.835)
    legend(fig, ["original", "edit", "prompt", "refusal"], 0.995)
    fig.savefig(DATA / "fig_side_effects.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_pushback()
    fig_side_effects()
