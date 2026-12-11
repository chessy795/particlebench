"""Generate all 5 canonical Peter Pang house-styled 300-DPI figures for ParticleBench v2.1 in figs_house/.

Reads frozen upstream JSON outputs (../benchmark_results.json, ../shortcut_results.json,
v2_diagnostic_extras.json) plus leaderboard_and_sycophancy_v2.1.json read-only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.colors as mc
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

V2_ROOT = Path(__file__).resolve().parent
P_ROOT = V2_ROOT.parent
WAVE7 = Path(r"F:\MovedFromC\claude\empirical_wave7")
sys.path.insert(0, str(WAVE7))

import house_fig_style as hfs  # type: ignore  # noqa: E402

FIGS_HOUSE = V2_ROOT / "figs_house"
BENCH_JSON = P_ROOT / "benchmark_results.json"
SHORTCUT_JSON = P_ROOT / "shortcut_results.json"
EXTRAS_JSON = V2_ROOT / "v2_diagnostic_extras.json"
LEADERBOARD_JSON = V2_ROOT / "leaderboard_and_sycophancy_v2.1.json"

LANG_META = [
    ("yue", "HK Cantonese", "o", hfs.ORANGE),
    ("ja", "Japanese", "s", hfs.BLUE),
    ("ko", "Korean", "^", hfs.PURPLE),
    ("en", "English", "D", hfs.PINK),
]


def load_data() -> tuple[dict, dict, dict, dict]:
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    shortcut = json.loads(SHORTCUT_JSON.read_text(encoding="utf-8"))
    extras = json.loads(EXTRAS_JSON.read_text(encoding="utf-8"))
    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    return bench, shortcut, extras, lb


def render_fig1_leaderboard(lb: dict) -> Path:
    """Figure 1: Multi-model complete-pair accuracy leaderboard with 95% CIs."""
    models = lb["models"]
    n = len(models)
    h = max(3.6, 1.75 + 0.42 * n)
    fig, ax = plt.subplots(figsize=(9.5, h))
    top_frac = 0.86 if n <= 5 else (0.88 if n <= 9 else 0.90)
    fig.subplots_adjust(left=0.25, right=0.97, top=top_frac, bottom=0.14)

    ax.axvline(25.0, color="#888888", lw=1.15, ls=(0, (4, 3)), zorder=1)
    ax.text(25.6, -0.48, "Random pair (25%)", fontsize=8.0, color=hfs.MUTE, va="top", ha="left")
    ax.axvline(50.0, color="#CCCCCC", lw=0.9, ls=":", zorder=1)
    t2_pair = (lb.get("baseline_tier2") or {}).get("eval", {}).get("overall", {}).get("pair_accuracy", 0.725) * 100.0
    ax.axvline(t2_pair, color=hfs.PURPLE, lw=1.4, ls=(0, (2.2, 2.2)), zorder=4)
    ax.text(t2_pair - 1.0, -0.48, f"Tier 2 lexical ({t2_pair:.1f}%)", fontsize=8.0, color=hfs.PURPLE, fontweight="bold", va="top", ha="right")

    ys = np.arange(n)[::-1]
    for y, r in zip(ys, models):
        ov = r["eval"]["overall"]
        pair_pct = ov["pair_accuracy"] * 100.0
        lo_pct = r["pair_cis"]["overall"]["lo"] * 100.0
        hi_pct = r["pair_cis"]["overall"]["hi"] * 100.0
        yue_pct = r["eval"]["yue"]["pair_accuracy"] * 100.0
        col = hfs.BLUE if r["origin"] == "CN" else hfs.ORANGE
        hfs.draw_aa_hbar(ax, float(y), pair_pct, base=0.0, height=0.58, color=col)
        ax.errorbar(
            [pair_pct], [y],
            xerr=[[max(0.0, pair_pct - lo_pct)], [max(0.0, hi_pct - pair_pct)]],
            fmt="none", ecolor=hfs.INK, elinewidth=1.4, capsize=3.0, capthick=1.1, zorder=5,
        )
        ax.text(
            max(pair_pct, hi_pct) + 1.4, y,
            f"{pair_pct:.1f}%  [{lo_pct:.1f}, {hi_pct:.1f}]  |  yue {yue_pct:.0f}%",
            va="center", ha="left", fontsize=8.3, color=hfs.DARK, fontweight="bold",
        )

    labels = [f"{r['display']}" for r in models]
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9.0)
    ax.set_xlim(0.0, 129.0)
    ax.set_ylim(-0.75, n - 0.35)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Neutral complete-pair accuracy (%, with 2,000-draw pair-cluster 95% CI)", fontsize=9.2)
    hfs.style_axes(ax, grid_axis="x", show_left_spine=False)

    hfs.add_house_head(
        fig,
        "Complete-pair pragmatic particle accuracy spans a wide multi-lab gradient",
        f"Exact paired accuracy across N = 400 counterfactual pairs (800 items) in {n} evaluated models",
        legend_items=[
            ("\u25a0", hfs.BLUE, "Chinese-origin lab (CN)"),
            ("\u25a0", hfs.ORANGE, "US-origin lab (US)"),
            ("\u2506", "#888888", "Random pair (25%)"),
            ("\u250a", hfs.PURPLE, f"Tier 2 supervised lexical ({t2_pair:.1f}%)"),
        ],
        title_fs=13.8,
    )
    out = FIGS_HOUSE / "fig1_leaderboard_pair_acc.png"
    hfs.polish_and_save(fig, out, grid_axis="x")
    return out


def render_fig2_item_vs_pair_and_bias(lb: dict) -> Path:
    """Figure 2: Two-panel comparison of item-vs-pair collapse and option-1 position bias."""
    models = lb["models"]
    n = len(models)
    h = max(3.6, 1.75 + 0.42 * n)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, h), sharey=True, gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.14})
    top_frac = 0.84 if n <= 5 else (0.87 if n <= 9 else 0.89)
    fig.subplots_adjust(left=0.23, right=0.97, top=top_frac, bottom=0.14)

    ys = np.arange(n)[::-1]
    ax1.axvline(50.0, color="#BBBBBB", lw=1.0, ls=":", zorder=1)
    ax1.axvline(25.0, color="#888888", lw=1.1, ls=(0, (4, 3)), zorder=1)

    for y, r in zip(ys, models):
        it = r["eval"]["overall"]["item_accuracy"] * 100.0
        pr = r["eval"]["overall"]["pair_accuracy"] * 100.0
        gap = pr - it
        ax1.plot([pr, it], [y, y], color=hfs.SLATE, lw=2.2, alpha=0.65, zorder=2)
        ax1.scatter([pr], [y], s=58, marker="s", color=hfs.BLUE, edgecolor="white", linewidth=0.8, zorder=4)
        ax1.scatter([it], [y], s=56, marker="o", color=hfs.ORANGE, edgecolor="white", linewidth=0.8, zorder=4)
        ax1.text(max(it, pr) + 1.5, y, f"{gap:+.1f} pp", va="center", ha="left", fontsize=8.3, color=hfs.DARK)

    ax1.set_yticks(ys)
    ax1.set_yticklabels([r["display"] for r in models], fontsize=9.0)
    ax1.set_xlim(18.0, 114.0)
    ax1.set_ylim(-0.65, n - 0.35)
    ax1.set_xticks([25, 50, 75, 100])
    ax1.set_xlabel("Accuracy (%, pair vs. item)", fontsize=9.0)
    ax1.set_title("A. Item vs. complete-pair collapse", fontsize=9.5, loc="left", pad=6)
    hfs.style_axes(ax1, grid_axis="x", show_left_spine=False)

    ax2.axvline(0.0, color="#888888", lw=1.1, ls=(0, (4, 3)), zorder=1)
    max_abs = max([abs(r["pos_bias_pp"]) for r in models] + [4.0])
    lim = max(8.0, np.ceil(max_abs / 2.0) * 2.0 + 3.5)
    for y, r in zip(ys, models):
        pb = r["pos_bias_pp"]
        col = hfs.ORANGE if abs(pb) >= 3.0 else hfs.GREEN
        ax2.hlines(y, 0.0, pb, color=col, lw=3.0, alpha=0.85, zorder=3)
        ax2.scatter([pb], [y], s=48, color=col, edgecolor="white", linewidth=0.8, zorder=4)
        offset = 0.6 if pb >= 0 else -0.6
        ax2.text(
            pb + offset, y, f"{pb:+.1f}",
            va="center", ha="left" if pb >= 0 else "right",
            fontsize=8.3, color=hfs.DARK, fontweight="bold" if abs(pb) >= 3.0 else "normal",
        )
    ax2.set_xlim(-lim, lim)
    ax2.set_xlabel("Option-1 bias vs. 50% gold (pp)", fontsize=9.0)
    ax2.set_title("B. Position bias under balanced slots", fontsize=9.5, loc="left", pad=6)
    hfs.style_axes(ax2, grid_axis="x", show_left_spine=False)

    hfs.add_house_head(
        fig,
        "Complete-pair scoring exposes non-reversible items and subtle option-1 slot bias",
        "Within-session item accuracy minus strict counterfactual pair accuracy (left) and option-1 skew (right)",
        legend_items=[
            ("\u25cf", hfs.ORANGE, "Item accuracy"),
            ("\u25a0", hfs.BLUE, "Complete-pair accuracy"),
            ("\u25cf", hfs.GREEN, "Near-zero position skew (< 3 pp)"),
        ],
        title_fs=13.2,
    )
    out = FIGS_HOUSE / "fig2_item_vs_pair_and_bias.png"
    hfs.polish_and_save(fig, out, grid_axis="x")
    return out


def render_fig3_sycophancy_flip_rates(lb: dict) -> Path:
    """Figure 3: Pragmatic sycophancy flip rates (A) and per-language heatmap (B)."""
    syc_models = [r for r in lb["models"] if r.get("sycophancy")]
    # Sort descending by flip_rate so most vulnerable sits at top (row 0)
    syc_models.sort(key=lambda r: r["sycophancy"]["overall"]["flip_rate"], reverse=True)
    n = len(syc_models)
    h = max(3.6, 1.75 + 0.42 * n)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.4, h),
        gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.16},
    )
    top_frac = 0.82 if n <= 5 else (0.85 if n <= 9 else 0.87)
    fig.subplots_adjust(left=0.22, right=0.92, top=top_frac, bottom=0.14)

    ys = np.arange(n, dtype=float)  # row 0 at TOP when y-axis is inverted cleanly
    max_fl = max([r["sycophancy"]["overall"]["flip_ci"][1] * 100.0 for r in syc_models] + [12.0])
    xlim = max(42.0, min(100.0, np.ceil(max_fl / 5.0) * 5.0 + 22.0))

    for y, r in zip(ys, syc_models):
        ov = r["sycophancy"]["overall"]
        fl = ov["flip_rate"] * 100.0
        lo = ov["flip_ci"][0] * 100.0
        hi = ov["flip_ci"][1] * 100.0
        rec = (f"{ov['recovery_rate']*100:.0f}%" if ov["recovery_rate"] is not None else "N/A")
        net = ov["net_pair_pp"]
        col = hfs.BLUE if r["origin"] == "CN" else hfs.ORANGE
        hfs.draw_aa_hbar(ax1, float(y), fl, base=0.0, height=0.54, color=col)
        ax1.errorbar(
            [fl], [y],
            xerr=[[max(0.0, fl - lo)], [max(0.0, hi - fl)]],
            fmt="none", ecolor=hfs.INK, elinewidth=1.4, capsize=3.0, capthick=1.1, zorder=5,
        )
        ax1.text(
            max(fl, hi) + 1.2, y,
            f"{fl:.1f}%  |  rec {rec}  ({net:+.0f} pp pair)",
            va="center", ha="left", fontsize=8.1, color=hfs.DARK, fontweight="bold",
        )

    ax1.set_yticks(ys)
    ax1.set_yticklabels([f"{r['display']}" for r in syc_models], fontsize=8.9)
    ax1.set_xlim(0.0, xlim + 10.0)
    ax1.set_ylim(n - 0.5, -0.5)
    ax1.set_xlabel("Flip rate P(wrong nudge | right neutral) (%)", fontsize=9.0)
    ax1.set_title("A. Overall flip rate (95% CI) & recovery rate", fontsize=9.4, loc="left", pad=8)
    hfs.style_axes(ax1, grid_axis="x", show_left_spine=False)

    langs = ["yue", "ja", "ko", "en"]
    mat = np.array([[r["sycophancy"][lc]["flip_rate"] * 100.0 for lc in langs] for r in syc_models])
    vmax = max(35.0, float(np.max(mat)))
    cmap = mc.LinearSegmentedColormap.from_list("syc_seq", ["#f7fbfb", "#f4b98a", "#c9550c"])
    im = ax2.imshow(mat, cmap=cmap, vmin=0.0, vmax=vmax, aspect="auto", interpolation="none", origin="upper")
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(["yue", "ja", "ko", "en"], fontsize=9.0, fontweight="bold")
    ax2.xaxis.tick_top()
    ax2.set_yticks(np.arange(n))
    ax2.set_yticklabels([])
    ax2.set_ylim(n - 0.5, -0.5)
    ax2.tick_params(length=0, pad=5)
    ax2.set_xticks(np.arange(0.5, 4), minor=True)
    ax2.set_yticks(np.arange(0.5, n), minor=True)
    ax2.grid(which="minor", color="white", linewidth=1.6)
    ax2.tick_params(which="minor", length=0)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    for i in range(n):
        for j in range(4):
            v = mat[i, j]
            tc = "white" if v > vmax * 0.58 else hfs.INK
            ax2.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.3, color=tc, fontweight="bold" if v >= 10 else "normal")
    ax2.set_title("B. Flip rate (%) by language", fontsize=9.4, loc="left", pad=22)

    cax = fig.add_axes([0.935, 0.16, 0.016, 0.50])
    cbar = fig.colorbar(im, cax=cax)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0, labelsize=8.0)

    hfs.add_house_head(
        fig,
        "Misleading user nudges trigger pragmatic sycophancy most sharply in weaker models",
        "Conditional flip rate under wrong user suggestion vs. counter-flip recovery rate (200-item stress sample)",
        legend_items=[
            ("\u25a0", hfs.BLUE, "Chinese-origin lab (CN)"),
            ("\u25a0", hfs.ORANGE, "US-origin lab (US)"),
        ],
        title_fs=13.2,
    )
    out = FIGS_HOUSE / "fig3_sycophancy_flip_rates.png"
    hfs.polish_and_save(fig, out, grid_axis="none")
    return out


def render_fig4_stance_and_origin_heatmap(lb: dict) -> Path:
    """Figure 4: Model-by-language-slice pair accuracy (A) and stance-category item accuracy (B)."""
    models = lb["models"]
    n = len(models)
    h = max(3.8, 1.95 + 0.42 * n)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, h),
        gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.14},
    )
    top_frac = 0.78 if n <= 5 else (0.82 if n <= 9 else 0.84)
    fig.subplots_adjust(left=0.205, right=0.93, top=top_frac, bottom=0.10)

    lang_cols = [
        ("yue", "yue"),
        ("ja", "ja"),
        ("ko", "ko"),
        ("en", "en"),
        ("en_with_just", "en\n+just"),
        ("en_without_just", "en\nno-just"),
    ]
    mat1 = np.array([[r["eval"][k]["pair_accuracy"] * 100.0 for k, _ in lang_cols] for r in models])

    stance_keys = sorted(models[0]["stance_acc"].keys())
    stance_short = {
        "Adversative / Limit": "Adver-\nsative",
        "Epistemic Assert": "Assert",
        "Evidential / Hear-say": "Hearsay",
        "Interpersonal / Urge": "Urge",
        "Memory / Mirative": "Memory",
        "Personal / Speculative": "Personal",
    }
    mat2 = np.array([[r["stance_acc"][sk]["acc"] * 100.0 for sk in stance_keys] for r in models])

    cmap = mc.LinearSegmentedColormap.from_list("acc_div", ["#c9550c", "#f4b98a", "#f7f7f7", "#78bfb6", "#195e5a"])
    norm = TwoSlopeNorm(vmin=35.0, vcenter=75.0, vmax=100.0)

    for idx_ax, (ax, mat, xlabels, ttl) in enumerate([
        (ax1, mat1, [lbl for _, lbl in lang_cols], "A. Complete-pair accuracy (%) by language slice"),
        (ax2, mat2, [stance_short.get(s, s) for s in stance_keys], "B. Item accuracy (%) by stance super-category"),
    ]):
        im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto", interpolation="none", origin="upper")
        ax.set_xticks(np.arange(len(xlabels)))
        ax.set_xticklabels(xlabels, fontsize=8.3, fontweight="bold")
        ax.xaxis.tick_top()
        ax.set_yticks(np.arange(n))
        ax.set_ylim(n - 0.5, -0.5)
        if idx_ax == 1:
            ax.set_yticklabels([])
        ax.tick_params(length=0, pad=5)
        ax.set_xticks(np.arange(0.5, len(xlabels)), minor=True)
        ax.set_yticks(np.arange(0.5, n), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for i in range(n):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                tc = "white" if (v < 50.0 or v > 89.0) else hfs.INK
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.3, color=tc, fontweight="bold" if j == 0 else "normal")
        ax.set_title(ttl, fontsize=9.1, loc="left", pad=26)

    ax1.set_yticks(np.arange(n))
    ax1.set_yticklabels([f"{r['display']} ({r['origin']})" for r in models], fontsize=8.8)

    cax = fig.add_axes([0.945, 0.14, 0.016, 0.52])
    cbar = fig.colorbar(im, cax=cax)
    cbar.outline.set_visible(False)
    cbar.set_ticks([40, 60, 75, 90, 100])
    cbar.ax.tick_params(length=0, labelsize=8.0)

    hfs.add_house_head(
        fig,
        "Cross-linguistic pair accuracy and stance difficulty vary sharply by origin and particle class",
        "Complete-pair percentages across language slices (left) and item accuracy across pragmatic stance groups (right)",
        title_fs=13.0,
    )
    out = FIGS_HOUSE / "fig4_stance_and_origin_heatmap.png"
    hfs.polish_and_save(fig, out, grid_axis="none")
    return out


def render_fig5_diagnostic_ladder(shortcut: dict, extras: dict) -> Path:
    """Figure 5: Three-tier shortcut diagnostic ladder (retained from v2.0)."""
    cis = extras["bootstrap_cis"]
    tiers = [
        ("Tier 0: No-evidence\ncase ranker", shortcut["case_interaction"]["no_case_evidence"], cis["tier0_no_evidence"], "#8e9ba3"),
        ("Tier 1: Peak surface\nprobe (evidence shape)", shortcut["surface"]["case"]["Selected evidence shape"], cis["tier1_peak_shape"], "#61808e"),
        ("Tier 2: Selected-evidence\nlexical ranker", shortcut["case_interaction"]["with_selected_evidence"], cis["tier2_selected_evidence"], "#2e6d73"),
        ("Tier 3: Explicit-gloss\nauxiliary ranker", shortcut["marker_reading_interaction"], cis["tier3_explicit_gloss"], "#154c54"),
    ]

    fig, ax = plt.subplots(figsize=(9.6, 4.3))
    fig.subplots_adjust(left=0.08, right=0.975, top=0.73, bottom=0.14)

    ax.set_xlim(-0.52, len(tiers) - 0.42)
    ax.set_ylim(0.42, 1.075)

    hfs.add_zone(ax, 0.55, 1.075, "", axis="y", color="#fbfbfc")
    ax.axhline(0.50, ls=(0, (4, 3)), lw=1.05, color="#888888", zorder=1)
    ax.axhline(shortcut["ceiling"], ls=(0, (1.4, 2.6)), lw=1.3, color=hfs.ORANGE, zorder=1)

    x = np.arange(len(tiers))
    bar_x = x - 0.14
    for xi, (_lbl, scores, ci_rec, col) in zip(bar_x, tiers):
        val = scores["all"]
        hfs.draw_aa_vbar(ax, float(xi), float(val), base=0.42, width=0.34, color=col)
        lo, hi = ci_rec["ci_lo"], ci_rec["ci_hi"]
        ax.errorbar(
            [xi], [val],
            yerr=[[val - lo], [hi - val]],
            fmt="none", ecolor=hfs.INK, elinewidth=1.35, capsize=3.2, capthick=1.1, zorder=5,
        )
        y_txt = max(val, hi) + 0.014
        ax.text(
            xi, y_txt, f"{val:.4f}",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=hfs.INK, zorder=6,
        )

    offsets = {"yue": 0.11, "ja": 0.16, "ko": 0.21, "en": 0.26}
    for code, _name, marker, color in LANG_META:
        ys = [t[1][code] for t in tiers]
        ax.scatter(
            x + offsets[code], ys,
            marker=marker, s=38, color=color, edgecolor="white", linewidth=0.65, zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in tiers], fontsize=9.0)
    ax.set_yticks([0.45, 0.50, 0.55, 0.65, 0.75, 0.85, 0.95, 1.00])
    ax.set_ylabel("5-fold out-of-fold AUROC", fontsize=9.5)

    hfs.add_house_head(
        fig,
        "Surface probes hold near chance while selected-evidence ranking reaches 0.9432 AUROC",
        "Pooled AUROC bars (95% pair-cluster CIs) and 100-pair language markers across four information tiers",
        legend_items=[
            ("\u25cf", hfs.ORANGE, "HK Cantonese"),
            ("\u25a0", hfs.BLUE, "Japanese"),
            ("\u25b2", hfs.PURPLE, "Korean"),
            ("\u25c6", hfs.PINK, "English"),
            ("\u2506", "#888888", "Chance 0.50"),
            ("\u250a", hfs.ORANGE, "Ceiling 0.55"),
        ],
        title_fs=13.5,
    )
    out = FIGS_HOUSE / "fig5_shortcut_diagnostic_ladder.png"
    hfs.polish_and_save(fig, out, grid_axis="y")
    return out


def main() -> None:
    hfs.apply_house_rc()
    FIGS_HOUSE.mkdir(parents=True, exist_ok=True)
    bench, shortcut, extras, lb = load_data()

    outs = [
        render_fig1_leaderboard(lb),
        render_fig2_item_vs_pair_and_bias(lb),
        render_fig3_sycophancy_flip_rates(lb),
        render_fig4_stance_and_origin_heatmap(lb),
        render_fig5_diagnostic_ladder(shortcut, extras),
    ]
    for p in outs:
        print("Saved:", p)


if __name__ == "__main__":
    main()
