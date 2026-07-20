from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# IEEE font requirement: Arial / Helvetica
# ---------------------------------------------------------------------------
matplotlib.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
    "axes.unicode_minus": True,
})

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE     = Path(__file__).resolve().parent
CSV_PATH = HERE / "cifar10_budget_results.csv"
OUT_BASE = HERE / "cifar10_approx_paper_grid"

# ---------------------------------------------------------------------------
# Method aesthetics
# ---------------------------------------------------------------------------
METHOD_ORDER = [
    "exact", "nystrom", "rpcholesky",
    "rff", "qmc_rff", "orf", "sorf", "fastfood",
]

METHOD_LABELS = {
    "exact":      "Exact",
    "nystrom":    "Nystr\u00f6m",
    "rpcholesky": "RPCholesky",
    "rff":        "RFF",
    "qmc_rff":    "QMC-RFF",
    "orf":        "ORF",
    "sorf":       "SORF",
    "fastfood":   "Fastfood",
}

METHOD_COLORS = {
    "exact":      "#111111",
    "nystrom":    "#1f77b4",
    "rpcholesky": "#17becf",
    "rff":        "#ff7f0e",
    "qmc_rff":    "#bcbd22",
    "orf":        "#2ca02c",
    "sorf":       "#d62728",
    "fastfood":   "#9467bd",
}

METHOD_MARKERS = {
    "exact":      "*",
    "nystrom":    "o",
    "rpcholesky": "s",
    "rff":        "^",
    "qmc_rff":    "D",
    "orf":        "v",
    "sorf":       "P",
    "fastfood":   "X",
}

# ---------------------------------------------------------------------------
# Typography
# ---------------------------------------------------------------------------
PT_PANEL   = 12
PT_AXLABEL = 12
PT_TICK    = 10
PT_ANNOT   = 9
PT_LEGEND  = 9
PT_HLINE   = 9

LINE_LW    = 1.8
MARKERSIZE = 5.0
BAND_ALPHA = 0.12
EXACT_LS   = dict(linestyle="--", linewidth=1.5, color=METHOD_COLORS["exact"])

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def agg(df: pd.DataFrame, group_col: str, val_col: str):
    g = df.groupby(group_col, as_index=False)[val_col].agg(["mean", "std"])
    g["std"] = g["std"].fillna(0.0)
    return g[group_col].values.astype(float), g["mean"].values, g["std"].values


def exact_ref(df: pd.DataFrame, col: str):
    vals = df.loc[df["method"] == "exact", col].dropna()
    if vals.empty:
        return None, None
    return float(vals.mean()), float(vals.std()) if len(vals) > 1 else 0.0


def draw_hline(ax, mu, sd, col):
    ax.axhline(mu, **EXACT_LS, zorder=3)
    if sd and sd > 0:
        ax.axhspan(mu - sd, mu + sd, alpha=0.07, color=col)


def style_ax(ax, xlabel: str, ylabel: str, title: str):
    ax.set_xlabel(xlabel, fontsize=PT_AXLABEL)
    ax.set_ylabel(ylabel, fontsize=PT_AXLABEL)
    ax.set_title(title, fontsize=PT_PANEL, fontweight="bold", pad=5)
    ax.tick_params(labelsize=PT_TICK)
    ax.grid(True, alpha=0.22, linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)


def log2_xticks(ax, values):
    exps = sorted({int(round(np.log2(v))) for v in values if v > 0})
    ax.set_xticks([2**e for e in exps])
    ax.set_xticklabels([f"$2^{{{e}}}$" for e in exps], fontsize=PT_TICK)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def make_figure(df: pd.DataFrame) -> plt.Figure:
    approx_df      = df[df["method"] != "exact"].copy()
    approx_methods = [m for m in METHOD_ORDER if m in approx_df["method"].unique()]

    TIME_COL = "solver_fit_time_sec"
    MEM_COL  = "peak_solver_mem_mb"

    # Original wide rectangle — unchanged.
    fig = plt.figure(figsize=(14, 7.5))
    fig.patch.set_facecolor("white")

    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        hspace=0.44, wspace=0.28,
        top=0.97, bottom=0.09,
        left=0.07, right=0.97,
    )
    ax_auc, ax_time, ax_mem, ax_pareto = (
        fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)
    )

    # ------------------------------------------------------------------ #
    # (a)  AUROC vs budget m
    # ------------------------------------------------------------------ #
    for mth in approx_methods:
        sub = approx_df[approx_df["method"] == mth]
        x, y, e = agg(sub, "m", "test_auc")
        c = METHOD_COLORS[mth]
        ax_auc.plot(x, y, marker=METHOD_MARKERS[mth], color=c,
                    linewidth=LINE_LW, markersize=MARKERSIZE, zorder=3)
        ax_auc.fill_between(x, y - e, y + e, alpha=BAND_ALPHA, color=c)

    mu, sd = exact_ref(df, "test_auc")
    if mu is not None:
        draw_hline(ax_auc, mu, sd, col=METHOD_COLORS["exact"])
        _auc_span = max(ax_auc.get_ylim()[1] - ax_auc.get_ylim()[0], 0.3)
        ax_auc.text(
            0.01, mu + 0.012 * _auc_span, f"Exact ({mu:.4f})",
            transform=ax_auc.get_yaxis_transform(),
            va="bottom", ha="left", fontsize=PT_HLINE, color=METHOD_COLORS["exact"],
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
            zorder=5,
        )

    ax_auc.set_xscale("log", base=2)
    log2_xticks(ax_auc, approx_df["m"].dropna().unique())
    style_ax(ax_auc, "Approximation budget $m$", "Mean AUROC",
             "(a)  AUROC vs budget")

    # ------------------------------------------------------------------ #
    # (b)  Build / solver time vs budget m
    # ------------------------------------------------------------------ #
    for mth in approx_methods:
        sub = approx_df[approx_df["method"] == mth]
        if TIME_COL not in sub.columns:
            continue
        x, y, e = agg(sub, "m", TIME_COL)
        c = METHOD_COLORS[mth]
        ax_time.plot(x, y, marker=METHOD_MARKERS[mth], color=c,
                     linewidth=LINE_LW, markersize=MARKERSIZE, zorder=3)
        ax_time.fill_between(x, y - e, y + e, alpha=BAND_ALPHA, color=c)

    mu_t, sd_t = exact_ref(df, TIME_COL)
    if mu_t is not None:
        draw_hline(ax_time, mu_t, sd_t, col=METHOD_COLORS["exact"])
        _time_span = max(ax_time.get_ylim()[1] - ax_time.get_ylim()[0], 1.0)
        ax_time.text(
            0.01, mu_t + 0.012 * _time_span, f"Exact ({mu_t:.1f} s)",
            transform=ax_time.get_yaxis_transform(),
            va="bottom", ha="left", fontsize=PT_HLINE, color=METHOD_COLORS["exact"],
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
            zorder=5,
        )

    ax_time.set_xscale("log", base=2)
    log2_xticks(ax_time, approx_df["m"].dropna().unique())
    style_ax(ax_time, "Approximation budget $m$", "Build / solver time (s)",
             "(b)  Build time vs budget")

    # ------------------------------------------------------------------ #
    # (c)  Peak memory vs budget m
    # ------------------------------------------------------------------ #
    mem_sub = (
        approx_df.dropna(subset=[MEM_COL])
        if MEM_COL in approx_df.columns else pd.DataFrame()
    )
    for mth in approx_methods:
        sub = mem_sub[mem_sub["method"] == mth] if not mem_sub.empty else pd.DataFrame()
        if sub.empty:
            continue
        x, y, e = agg(sub, "m", MEM_COL)
        c = METHOD_COLORS[mth]
        ax_mem.plot(x, y, marker=METHOD_MARKERS[mth], color=c,
                    linewidth=LINE_LW, markersize=MARKERSIZE, zorder=3)
        ax_mem.fill_between(x, y - e, y + e, alpha=BAND_ALPHA, color=c)

    mu_m, sd_m = exact_ref(df, MEM_COL)
    if mu_m is not None:
        draw_hline(ax_mem, mu_m, sd_m, col=METHOD_COLORS["exact"])
        _mem_span = max(ax_mem.get_ylim()[1] - ax_mem.get_ylim()[0], 100.0)
        ax_mem.text(
            0.01, mu_m + 0.012 * _mem_span, f"Exact $\\mathbf{{K}}_{{N\\times N}}$ ({mu_m:.0f} MB)",
            transform=ax_mem.get_yaxis_transform(),
            va="bottom", ha="left", fontsize=PT_HLINE, color=METHOD_COLORS["exact"],
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
            zorder=5,
        )

    ax_mem.set_xscale("log", base=2)
    if not mem_sub.empty:
        log2_xticks(ax_mem, mem_sub["m"].dropna().unique())
    style_ax(ax_mem, "Approximation budget $m$", "Peak memory (MB)",
             "(c)  Peak memory vs budget")

    # ------------------------------------------------------------------ #
    # (d)  Accuracy–efficiency Pareto
    # ------------------------------------------------------------------ #
    for mth in METHOD_ORDER:
        sub = df[df["method"] == mth]
        if sub.empty:
            continue
        g = sub.groupby(["method", "m"], dropna=False, as_index=False).agg(
            auc_mean=("test_auc", "mean"),
            time_mean=(TIME_COL,  "mean"),
        )
        c  = METHOD_COLORS[mth]
        mk = METHOD_MARKERS[mth]

        if mth == "exact":
            ax_pareto.scatter(
                g["time_mean"], g["auc_mean"],
                s=180, marker="*", color=c, zorder=6,
                edgecolors="white", linewidths=0.4,
            )
        else:
            budgets      = g["m"].values.astype(float)
            b_min, b_max = budgets.min(), budgets.max()
            denom        = max(np.log2(b_max) - np.log2(b_min), 1.0)
            sizes        = 30 + 75 * (np.log2(budgets) - np.log2(b_min)) / denom

            ax_pareto.scatter(
                g["time_mean"], g["auc_mean"],
                s=sizes, marker=mk, color=c, zorder=4,
                alpha=0.88, edgecolors="white", linewidths=0.35,
            )
            g_s = g.sort_values("time_mean")
            ax_pareto.plot(
                g_s["time_mean"], g_s["auc_mean"],
                color=c, linewidth=0.85, alpha=0.42, zorder=3,
            )
            extremes = (
                {int(g_s.iloc[0]["m"]), int(g_s.iloc[-1]["m"])}
                if len(g_s) >= 2
                else ({int(g_s.iloc[0]["m"])} if len(g_s) == 1 else set())
            )
            for _, row in g_s.iterrows():
                if not pd.isna(row["m"]) and int(row["m"]) in extremes:
                    ax_pareto.annotate(
                        f"$m={int(row['m'])}$",
                        xy=(row["time_mean"], row["auc_mean"]),
                        xytext=(4, 3), textcoords="offset points",
                        fontsize=PT_ANNOT, color=c, zorder=5,
                    )

    style_ax(ax_pareto,
             "Build / solver time (s)", "Mean AUROC",
             "(d)  Accuracy\u2013efficiency Pareto")

    # ------------------------------------------------------------------ #
    # Shared legend — unchanged
    # ------------------------------------------------------------------ #
    handles = [
        Line2D([0], [0],
               color=METHOD_COLORS["exact"], linestyle="--", linewidth=1.5,
               marker="*", markersize=8,
               label=METHOD_LABELS["exact"]),
    ]
    for mth in approx_methods:
        handles.append(Line2D(
            [0], [0],
            color=METHOD_COLORS[mth], linestyle="-", linewidth=LINE_LW,
            marker=METHOD_MARKERS[mth], markersize=5.5,
            label=METHOD_LABELS[mth],
        ))
    handles.append(Patch(
        facecolor="grey", alpha=0.30, edgecolor="none",
        label="\u00b1\u20091 s.d.",
    ))

    ax_pareto.legend(
        handles=handles,
        loc="lower right",
        fontsize=PT_LEGEND,
        frameon=True,
        framealpha=0.94,
        edgecolor="#c0c0c0",
        borderpad=0.65,
        labelspacing=0.30,
        handlelength=1.7,
        handletextpad=0.45,
        ncol=1,
    )

    return fig


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Results CSV not found:\n  {CSV_PATH}\n"
            "Place cifar10_budget_results.csv in the same directory as this script."
        )

    print(f"Reading : {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    df.columns = df.columns.str.strip()

    required = {"method", "m", "test_auc"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")

    df["m"] = pd.to_numeric(df["m"], errors="coerce")
    print(f"  Rows   : {len(df)}")
    print(f"  Methods: {sorted(df['method'].unique())}")

    fig = make_figure(df)

    outputs = [
        (f"{OUT_BASE}.pdf",          dict()),
        (f"{OUT_BASE}_300dpi.png",   dict(dpi=300)),
        (f"{OUT_BASE}_600dpi.png",   dict(dpi=600)),
    ]
    for path, kw in outputs:
        fig.savefig(path, bbox_inches="tight", **kw)
        print(f"Saved  : {path}")

    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()