"""Redraw the research figures from the stored JSON results.

Run from the repository root: ``python research/make_figures.py``.
No experiment is re-run; the numbers come from the committed JSON files.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).parent
FAMILIES = ["QFT", "Adder", "QPE", "ToffoliChain", "VQEansatz", "Random", "Grover", "GHZ", "QAOA"]


def load(path):
    return json.loads((HERE / path).read_text())


def save(fig, path):
    fig.savefig(HERE / path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def by_family(key):
    """Average of ``key`` over the instances of each circuit family."""
    rows = load("benchmarks/circuit_dataset_with_spectral.json")
    return [float(np.mean([r[key] for r in rows if r["name"].split("_")[0] == f])) for f in FAMILIES]


def technique_family_heatmap():
    gain, sparsity = by_family("zx_tcount_reduction_pct"), by_family("spectral_sparsifiability")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"wspace": 0.75})
    im = axes[0].imshow([gain], cmap="RdYlGn", vmin=0, vmax=90, aspect="auto")
    fig.colorbar(im, ax=axes[0], label="% T-count reduction")
    axes[1].imshow([sparsity], cmap="Blues", aspect="auto")
    axes[0].set_yticks([0], ["ZX-calculus gain\n(T-count, measured)"])
    axes[1].set_yticks([0], ["spectral_sparsifiability\n(predictor feature, 70.4% LOFO)"])
    axes[0].set_title("Actual ZX-calculus gain by family\n(full_reduce, average of measured instances)", fontsize=10)
    axes[1].set_title("Predictor feature by family -- note: QAOA has high\n"
                      "sparsifiability but actual gain = 0% (unsolved case)", fontsize=10)
    for ax, values, fmt, dark in ((axes[0], gain, "{:.0f}%", 70), (axes[1], sparsity, "{:.3f}", 0.1)):
        ax.set_xticks(range(len(FAMILIES)), FAMILIES, rotation=45, ha="right")
        for i, v in enumerate(values):
            ax.text(i, 0, fmt.format(v), ha="center", va="center", fontsize=9, color="white" if v > dark else "black")
    save(fig, "benchmarks/technique_family_heatmap.png")


def ftqc_crossover_heatmap():
    rows = [r for r in load("decision-layer/ftqc_crossover_sweep_results.json") if r["p_phys"] == 1e-3]
    names = list(dict.fromkeys(r["archetype"] for r in rows))
    scales = sorted({r["scale"] for r in rows})
    budgets = sorted({r["qubit_budget"] for r in rows})
    colors = ["#b91c1c", "#f59e0b", "#15803d"]
    fig, axes = plt.subplots(1, len(names), figsize=(17, 4), sharey=True)
    for ax, name in zip(axes, names):
        grid = np.zeros((len(budgets), len(scales)))
        for r in rows:
            if r["archetype"] == name:
                cell = 2 if r["clear_ftqc_advantage"] else int(r["feasible"])
                grid[budgets.index(r["qubit_budget"]), scales.index(r["scale"])] = cell
        ax.imshow(grid, origin="lower", cmap=ListedColormap(colors), vmin=0, vmax=2, aspect="auto")
        ax.set_title(name, fontsize=10)
        ax.set_xticks(range(len(scales)), [f"{s}x" for s in scales])
        ax.set_yticks(range(len(budgets)), [f"{b:,}" for b in budgets])
        ax.set_xlabel("problem scale\n(real T-count x factor)")
    axes[0].set_ylabel("physical qubit budget")
    fig.suptitle("At what point can FTQC be applied? -- p_physical fixed at 0.1% (real hardware measured today)", y=1.03)
    labels = ["Infeasible in qubits", "Feasible, no clear advantage", "Clear FTQC advantage (>10x)"]
    fig.legend(handles=[Patch(color=c, label=t) for c, t in zip(colors, labels)],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17))
    save(fig, "decision-layer/ftqc_crossover_heatmap.png")


def qec_threshold_plot():
    rows = load("qec/qec_surface_code_results.json")
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for d in (3, 5, 7):
        pts = [r for r in rows if r["distance"] == d]
        ax.errorbar([r["p_physical"] for r in pts], [r["p_logical"] for r in pts],
                    yerr=[r["p_logical_stderr"] for r in pts], marker="o", capsize=3, label=f"d={d}")
    ax.axvline(0.008, color="gray", ls="--", lw=1, label="observed threshold ~0.8-1.0%")
    ax.set(xscale="log", yscale="log", xlabel="physical error rate p",
           ylabel="logical error rate p_L (Monte Carlo, 20000 shots)",
           title="Rotated surface code: measured threshold (Stim + PyMatching MWPM)")
    ax.title.set_fontsize(11)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "qec/qec_threshold_plot.png")


def qaoa_depth_sweep():
    rows = load("techniques/qaoa_ising_ground_state/qaoa_depth_sweep_results.json")
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for p in (1, 2, 3):
        pts = [r for r in rows if r["p"] == p]
        ax.plot([f"n{r['n']}_d{r['density']}" for r in pts], [r["ratio_qaoa_over_exact"] for r in pts],
                marker="o", label=f"p={p}")
    ax.axhline(1, color="black", ls="--", label="classical annealing (always = 1.0)")
    ax.set_ylabel("approximation ratio QAOA / exact optimum")
    ax.set_title("QAOA p=1,2,3 vs classical annealing\nno depth beats the classical method", fontsize=11)
    ax.tick_params(axis="x", rotation=60, labelsize=8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "techniques/qaoa_ising_ground_state/qaoa_depth_sweep.png")


def qaoa_vs_classical():
    rows = load("techniques/qaoa_ising_ground_state/qaoa_ising_ground_state_results.json")
    sizes = sorted({r["n"] for r in rows})
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for n, color in zip(sizes, plt.cm.viridis(np.linspace(0, 0.85, len(sizes)))):
        pts = sorted((r["density"], r["ratio_qaoa_optimized_over_exact"]) for r in rows if r["n"] == n)
        ax.plot(*zip(*pts), marker="o", color=color, label=f"n={n}")
    ax.axhline(1, color="black", ls="--", lw=1, label="classical annealing (always = 1.0, exact optimum)")
    ax.set(ylim=(0.4, 1.05), xlabel="density of the problem graph",
           ylabel="approximation ratio\n(optimized QAOA p=1 / exact optimum)")
    ax.set_title("QAOA p=1 vs. true MaxCut optimum (brute force)\n"
                 "Classical simulated annealing matches the optimum in 24/24 instances", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    save(fig, "techniques/qaoa_ising_ground_state/qaoa_vs_classical_ground_state.png")


def tensor_network_correlation():
    rows = {r["family"]: r["log2_flops"] for r in
            load("techniques/tensor_network_simulability/tensor_network_contraction_results.json")}
    cost = [rows[f] for f in FAMILIES]
    gain, sparsity = by_family("zx_tcount_reduction_pct"), by_family("spectral_sparsifiability")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    panels = ((axes[0], sparsity, cost, "tab:blue", "practically no correlation",
               "spectral_sparsifiability", "log2(flops) of tensor contraction"),
              (axes[1], cost, gain, "darkorange", "moderate correlation -- 9 points, no LOFO",
               "log2(flops) of tensor contraction", "actual ZX-calculus gain (%)"))
    for ax, x, y, color, note, xlabel, ylabel in panels:
        ax.scatter(x, y, s=60, color=color)
        for f, a, b in zip(FAMILIES, x, y):
            ax.annotate(f, (a, b), xytext=(4, 5), textcoords="offset points", fontsize=8)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=f"r = {np.corrcoef(x, y)[0, 1]:.3f}\n({note})")
        ax.margins(x=0.12, y=0.1)
        ax.grid(alpha=0.3)
    fig.suptitle("Tensor-network contraction cost (cotengra) vs. other metrics -- 1 instance per family", y=1.03)
    save(fig, "techniques/tensor_network_simulability/tensor_network_correlation.png")


if __name__ == "__main__":
    technique_family_heatmap()
    ftqc_crossover_heatmap()
    qec_threshold_plot()
    qaoa_depth_sweep()
    qaoa_vs_classical()
    tensor_network_correlation()
