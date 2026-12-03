import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

FPCA_COLORS = {3: '#F5C9A6', 5: '#E0773A', 7: '#9C4317'}
FAE_COLORS = {3: '#B9DED7', 5: '#3C9D90', 7: '#15544B'}


def _panel(ax, df, metric, K_grid, B_grid):
    # one panel: for each B, boxes for FPCA (K = 3, 5, 7) then FAE (K = 3, 5, 7)
    width = 0.12
    offs = np.linspace(-2.5, 2.5, 6) * width * 1.12
    series = [('FPCA', K, FPCA_COLORS[K]) for K in K_grid] + [('FAE', K, FAE_COLORS[K]) for K in K_grid]
    for i, B in enumerate(B_grid):
        for (m, K, col), o in zip(series, offs):
            x = df[(df.K == K) & (df.B == B)][f'{m}_{metric}'].to_numpy()
            ax.boxplot(x, positions=[i + o], widths=width, patch_artist=True, showfliers=True,
                       boxprops=dict(facecolor=col, edgecolor='#333333', linewidth=0.7),
                       medianprops=dict(color='#222222', linewidth=1.0),
                       whiskerprops=dict(color='#333333', linewidth=0.7), capprops=dict(color='#333333', linewidth=0.7),
                       flierprops=dict(marker='+', markersize=3, markeredgecolor='#555555', linewidth=0.5))
    ax.set_xticks(range(len(B_grid)))
    ax.set_xticklabels([str(b) for b in B_grid])
    ax.set_xlim(-0.6, len(B_grid) - 0.4)
    ax.set_yscale('log')
    for i in range(len(B_grid) - 1):
        ax.axvline(i + 0.5, color='#DDDDDD', linewidth=0.6, zorder=0)


def _plain(y):
    # 0.001 -> "0.001", 1 -> "1"
    dec = max(0, int(np.ceil(-np.log10(y) - 1e-9)))
    return f"{y:.{dec}f}"


def paper_figure(results, K_grid, B_grid, path, label="relMSE", oracle_med=None):
    # 2 x 2 panels, log y axis labelled 0.001, 0.01, 0.1, 1 (no tick above 1), same y range in each row, no gap between columns
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.6), sharex=True)
    names = {"recon": "Reconstruction", "fore": "Forecast"}
    for r, metric in enumerate(["recon", "fore"]):
        for c, s in enumerate(["linear", "nonlinear"]):
            _panel(axes[r, c], results[s], metric, K_grid, B_grid)
        lo = min(a.get_ylim()[0] for a in axes[r])
        hi = max(a.get_ylim()[1] for a in axes[r])
        if metric == "fore" and oracle_med is not None:
            lo = min(lo, 0.7 * min(oracle_med.values()))
        ticks = [10.0 ** e for e in range(-8, 1) if lo <= 10.0 ** e <= hi]
        for c, s in enumerate(["linear", "nonlinear"]):
            a = axes[r, c]
            a.set_ylim(lo, hi)
            a.yaxis.set_major_locator(FixedLocator(ticks))
            a.yaxis.set_major_formatter(FixedFormatter([_plain(t) for t in ticks]))
            a.yaxis.set_minor_locator(NullLocator())
            a.grid(True, axis="y", color="#E5E5E5", linewidth=0.6)
            a.set_axisbelow(True)
            a.set_title(f"({'abcd'[2 * r + c]}) {names[metric]}, {s}", fontsize=11)
            if c == 0:
                a.set_ylabel(f"{label} (log scale)")
            else:
                a.tick_params(axis="y", left=False, labelleft=False)
            if r == 1:
                a.set_xlabel("Basis dimension $B$")
                if oracle_med is not None:
                    a.axhline(oracle_med[s], color="#444444", ls=(0, (5, 3)), lw=1.0, zorder=5)
    handles = []
    for K in K_grid:
        handles += [Patch(facecolor=FPCA_COLORS[K], edgecolor="#333333", label=f"FPCA, $K={K}$"),
                    Patch(facecolor=FAE_COLORS[K], edgecolor="#333333", label=f"FAE, $K={K}$")]
    if oracle_med is not None:
        handles.append(Line2D([], [], color="#444444", ls=(0, (5, 3)), lw=1.0, label="oracle forecast (median)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(K_grid) + (oracle_med is not None), frameon=False,
               bbox_to_anchor=(0.5, 0.0), fontsize=10)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.95, bottom=0.17, wspace=0.0, hspace=0.25)
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", dpi=200, bbox_inches="tight")
    return fig


def paper_table(results, metric, caption, label, K_grid=(3, 5, 7), B_grid=(8, 10, 12, 14, 16)):
    # mean (sd), 4 decimals for relMSE and sci. notation for MSE, lower mean in bold
    fmt = ".2e" if metric.endswith("_mse") else ".4f"
    out = ["\\begin{table}[!t]", "\\centering", "\\caption{" + caption + "}", "\\label{" + label + "}",
           "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}", "\\renewcommand{\\arraystretch}{1.1}",
           "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
           "\\multirow{2}{*}{Scenario} & \\multirow{2}{*}{$B$} & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$K={K}$}}" for K in K_grid) + " \\\\",
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
           "& & FPCA & FAE & FPCA & FAE & FPCA & FAE \\\\", "\\midrule"]
    for i, s in enumerate(["linear", "nonlinear"]):
        g = results[s].groupby(["B", "K"])
        m = g[[f"FPCA_{metric}", f"FAE_{metric}"]].mean()
        sd = g[[f"FPCA_{metric}", f"FAE_{metric}"]].std()
        for j, B in enumerate(B_grid):
            cells = []
            for K in K_grid:
                a, b = m.loc[(B, K), f"FPCA_{metric}"], m.loc[(B, K), f"FAE_{metric}"]
                for meth, mine, other in [("FPCA", a, b), ("FAE", b, a)]:
                    txt = f"{mine:{fmt}} ({sd.loc[(B, K), f'{meth}_{metric}']:{fmt}})"
                    cells.append("\\textbf{" + txt + "}" if f"{mine:{fmt}}" == f"{other:{fmt}}" or mine < other else txt)
            first = f"\\multirow{{{len(B_grid)}}}{{*}}{{{s.capitalize()}}} & " if j == 0 else " & "
            out.append(first + f"${B}$ & " + " & ".join(cells) + " \\\\")
        out.append("\\midrule" if i == 0 else "\\bottomrule")
    out += ["\\end{tabular}%", "}", "\\end{table}"]
    return "\n".join(out)


def theory_table(fl, caption, label, B=12):
    # columns: R_KB, noise term, predicted FPCA, FPCA, FAE, R_beta (means over replications)
    out = ["\\begin{table}[!t]", "\\centering", "\\caption{" + caption + "}", "\\label{" + label + "}", "\\small",
           "\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
           "Benchmark & $K$ & $R_{K,B}$ & Noise term & Predicted FPCA & FPCA & FAE & $R_{\\beta,B}$ \\\\", "\\midrule"]
    for i, s in enumerate(["linear", "nonlinear"]):
        d = fl[fl.scenario == s].groupby("K").mean(numeric_only=True)
        for j, K in enumerate(d.index):
            r = d.loc[K]
            first = f"\\multirow{{{len(d)}}}{{*}}{{{s.capitalize()}}}" if j == 0 else ""
            vals = [r.R_KB, r.noise_term, r.R_KB + r.noise_term, r.FPCA_recon, r.FAE_recon, r.R_beta]
            out.append(f"{first} & {K} & " + " & ".join(f"{v:.4f}" for v in vals) + " \\\\")
        out.append("\\midrule" if i == 0 else "\\bottomrule")
    out += ["\\end{tabular}", "\\end{table}"]
    return "\n".join(out)
