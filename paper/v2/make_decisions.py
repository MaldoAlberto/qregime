"""Tables, figures and numbers of the measured-suppression sections.

    python paper/v2/make_decisions.py        # seconds

Reads the stored results of research/case_studies (published_lambda_2026,
decision_flips_2026, decoder_effect_2026) and research/comparison
(external_estimators). Writes numbers_decisions.tex, table_tools.tex,
table_lambda.tex, table_flips.tex, table_targets.tex, table_decoder.tex, fig_lambda.pdf and
fig_decisions.pdf.
"""
from __future__ import annotations

import json
import os
import statistics

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.join(HERE, "..", "..", "research")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
TOP = "1000000"
CHIPS = {  # key in decision_flips: (key in published_lambda, name, citation)
    "google_sycamore": ("google_sycamore_2022", "Google Sycamore", "google2022"),
    "google_willow": ("google_willow_2024", "Google Willow", "google2024"),
    "ustc_zuchongzhi": ("ustc_zuchongzhi_2025", "USTC Zuchongzhi 3.2", "he2025"),
    "harvard_atoms": ("harvard_atoms_2025", "Harvard atoms", "bluvstein2025"),
    "ibm_nighthawk": ("ibm_nighthawk_2026", "IBM Nighthawk", "kan2026"),
}
DECODERS = (
    ("google_willow", "matching (published)", "Willow: matching$^*$"),
    ("google_willow", "ensembled matching synthesis (published)", "Willow: ensembled matching$^*$"),
    ("google_willow", "neural network (published)", "Willow: neural network$^*$"),
    ("harvard_atoms", "most_likely_error", "Atoms: most likely error"),
    ("harvard_atoms", "most_likely_error_with_loss", "Atoms: same, with atom loss"),
    ("harvard_atoms", "neural_hybrid_with_loss (published)", "Atoms: neural hybrid, with loss$^*$"),
    ("google_sycamore", "pymatching", "Sycamore: matching"),
    ("google_sycamore", "tensor_network_contraction", "Sycamore: tensor network"),
)


def load():
    def read(*path):
        with open(os.path.join(RESEARCH, *path)) as f:
            return json.load(f)
    return {"lambda": read("case_studies", "published_lambda_2026_results.json")["devices"],
            "flips": read("case_studies", "decision_flips_2026_results.json"),
            "decoder": read("case_studies", "decoder_effect_2026_results.json"),
            "tools": read("comparison", "external_estimators_results.json")["rows"]}


def changes(chip, model, budget=None):
    """Decisions that differ from the ones with the measured suppression."""
    indices = range(3) if budget is None else [[10_000, 100_000, 1_000_000].index(budget)]
    return sum(r["decisions"][model][i] != r["decisions"]["measured"][i]
               for r in chip["rows"].values() for i in indices)


def encoded(chip, model):
    """Circuits solved by partial QEC or FTQC at the largest budget."""
    return sum(r["decisions"][model][2] in ("PARTIAL_QEC", "FTQC") for r in chip["rows"].values())


def needy(chip):
    """Circuits that unencoded execution does not solve."""
    return sum(r["decisions"]["fit"][2] != "QEM" for r in chip["rows"].values())


def write(res):
    chips = res["flips"]["chips"]

    def save(name, lines):
        with open(os.path.join(HERE, name), "w") as f:
            f.write("\n".join(lines) + "\n")

    save("table_lambda.tex", [
        f"{name}~\\cite{{{cite}}} & {100 * x['p']:.3f} & {x['lambda']:.2f} & "
        f"{x['threshold_1pct']:.2f} & {x['fit_si1000']:.2f} & {x['sim_si1000']:.2f} \\\\"
        for key, name, cite in CHIPS.values() for x in [res["lambda"][key]]])
    save("table_flips.tex", [
        f"{name} & {needy(chips[k])} & "
        f"{changes(chips[k], 'fit', 1_000_000)} & {changes(chips[k], 'one_pct', 1_000_000)} & "
        f"{encoded(chips[k], 'measured')} [{encoded(chips[k], 'low')}, {encoded(chips[k], 'high')}] \\\\"
        for k, (_, name, _c) in CHIPS.items()])
    save("table_targets.tex", [
        f"{name} & " + " & ".join(f"{s['need']} & {s['changed']['fit']} & {s['changed']['one_pct']}"
                                  for s in chips[k]["sensitivity"].values()) + " \\\\"
        for k, (_, name, _c) in CHIPS.items()])
    save("table_decoder.tex", [
        f"{label} & {row['lambda']:.2f} & {100 * row['error_per_round']:.2f} & "
        f"{row['decisions'][TOP].get('PARTIAL_QEC', 0) + row['decisions'][TOP].get('FTQC', 0)} of "
        f"{needy(chips[chip])} \\\\"
        for chip, decoder, label in DECODERS for row in [res["decoder"][chip][decoder]]])

    def ratios(device, tool):
        return [r["full"][tool]["qubits"] / r["full"]["qregime"]["qubits"]
                for k, r in res["tools"].items() if k.startswith(device + "/")]
    lines = []
    for tool, label in (("azure", "Azure QRE"), ("qualtran_lit", "Qualtran, Litinski blocks"),
                        ("qualtran_gf", "Qualtran, Gidney--Fowler"),
                        ("qregime_azfit", "Our layout, Azure constants")):
        cells = []
        for device in ("trapped_ion_quantinuum_h2", "superconductor_ibm_heron"):
            x = ratios(device, tool)
            cells.append(f"{statistics.median(x):.2f} ({min(x):.2f}--{max(x):.2f})")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    save("table_tools.tex", lines)

    total = 3 * res["flips"]["circuits"] * len(chips)
    fit, one = (sum(changes(c, m) for c in chips.values()) for m in ("fit", "one_pct"))
    macros = {
        "NCirc": res["flips"]["circuits"], "NFam": res["flips"]["families"],
        "NDecisions": f"{total:,}".replace(",", "{,}"),
        "FlipFit": fit, "FlipFitPct": f"{100 * fit / total:.1f}\\%",
        "FlipOne": one, "FlipOnePct": f"{100 * one / total:.1f}\\%",
        "FlipFitTop": sum(changes(c, "fit", 1_000_000) for c in chips.values()),
        "TopTotal": res["flips"]["circuits"] * len(chips),
        "NightFitSolved": encoded(chips["ibm_nighthawk"], "fit"),
        "NightSolved": encoded(chips["ibm_nighthawk"], "measured"),
        "WillowMatching": res["decoder"]["google_willow"]["matching (published)"][
            "decisions"][TOP].get("PARTIAL_QEC", 0),
        "WillowNeural": res["decoder"]["google_willow"]["neural network (published)"][
            "decisions"][TOP].get("PARTIAL_QEC", 0),
        "AtomLoss": res["decoder"]["harvard_atoms"]["most_likely_error_with_loss"][
            "decisions"][TOP].get("PARTIAL_QEC", 0),
        "NightCostRatio": f"{statistics.median(r['costs']['measured']['partial']['qubits'] / r['costs']['fit']['partial']['qubits'] for r in chips['ibm_nighthawk']['rows'].values() if r['decisions']['measured'][2] == 'PARTIAL_QEC'):.1f}",
        "TargetLow": sum(c["sensitivity"]["0.1"]["changed"]["fit"] for c in chips.values()),
        "TargetHigh": sum(c["sensitivity"]["0.9"]["changed"]["fit"] for c in chips.values()),
        "MaxD": max(r["costs"]["measured"]["partial"]["d"] for c in chips.values()
                    for r in c["rows"].values() if r["decisions"]["measured"][2] == "PARTIAL_QEC"),
        "FlipFitMid": sum(changes(c, "fit", 100_000) for c in chips.values()),
        "FlipFitLow": sum(changes(c, "fit", 10_000) for c in chips.values()),
        "SuperLow": sum(changes(c, "low") for k, c in chips.items() if k != "harvard_atoms"),
        "SuperHigh": sum(changes(c, "high") for k, c in chips.items() if k != "harvard_atoms"),
        "SuperTotal": 3 * res["flips"]["circuits"] * (len(chips) - 1),
        "AtomLow": changes(chips["harvard_atoms"], "low"),
        "AtomHigh": changes(chips["harvard_atoms"], "high"),
        "AtomTotal": 3 * res["flips"]["circuits"]}
    for name, key in (("Willow", "google_willow"), ("Night", "ibm_nighthawk"), ("Atom", "harvard_atoms"),
                      ("Zuch", "ustc_zuchongzhi")):
        macros[f"{name}Flips"] = changes(chips[key], "fit", 1_000_000)
        macros[f"{name}Needy"] = needy(chips[key])
        macros[f"{name}Fam"] = chips[key]["summary"][TOP]["families_changed_from_fit"]
    save("numbers_decisions.tex", ["% Written by make_decisions.py. Do not edit."] + [
        f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()])
    return macros


def draw(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "legend.frameon": False, "pdf.fonttype": 42})

    def save(fig, name):
        fig.savefig(os.path.join(HERE, name), bbox_inches="tight", pad_inches=0.02,
                    metadata={"CreationDate": None})
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    p = np.linspace(0.15, 0.8, 200)
    p_th = 100 * res["lambda"]["google_willow_2024"]["fit_si1000"] * res["lambda"]["google_willow_2024"]["p"]
    ax.plot(p, 1 / p, color=AQUA, lw=1.6, label="1% threshold")
    ax.plot(p, p_th / p, color=ORANGE, lw=1.6, label="SI1000 fit")
    ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    place = {"google_sycamore": (0, -22, "center"), "google_willow": (0, -11, "center"),
             "ustc_zuchongzhi": (7, 9, "center"), "harvard_atoms": (0, 6, "center"),
             "ibm_nighthawk": (-2, 14, "left")}
    for i, (key, (stored, name, _)) in enumerate(CHIPS.items()):
        x = res["lambda"][stored]
        ax.plot(100 * x["p"], x["lambda"], "o", ms=5.5, color=BLUE, mec="white", mew=1,
                label="Measured" if i == 0 else None, zorder=3)
        dx, dy, ha = place[key]
        ax.annotate(name.replace("USTC ", "").replace(" 3.2", ""), (100 * x["p"], x["lambda"]),
                    (dx, dy), textcoords="offset points", ha=ha, fontsize=7)
    ax.set(xlim=(0.15, 0.8), ylim=(0, 5.5), xlabel="Two-qubit error $p$ (%)",
           ylabel="Suppression factor $\\Lambda$")
    ax.legend(loc="upper right", fontsize=7)
    save(fig, "fig_lambda.pdf")

    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    chips = res["flips"]["chips"]
    models = (("fit", ORANGE, "SI1000 fit"), ("one_pct", AQUA, "1% threshold"),
              ("measured", BLUE, "Measured"))
    for i, (model, color, label) in enumerate(models):
        y = np.arange(len(CHIPS)) + 0.27 * (i - 1)
        n = [encoded(chips[k], model) for k in CHIPS]
        ax.barh(y, n, height=0.22, color=color, label=label)
        for yy, v in zip(y, n):
            ax.text(v + 0.6, yy, str(v), va="center", fontsize=6.5)
    ax.plot([needy(chips[k]) for k in CHIPS], np.arange(len(CHIPS)), "|", ms=20, mew=1.2,
            color=MUTED)
    ax.set_yticks(range(len(CHIPS)), [n.replace("USTC ", "").replace(" 3.2", "")
                                      for _, n, _c in CHIPS.values()])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, 50), xlabel="Circuits that encoding solves within $10^6$ qubits")
    ax.legend(loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=3, fontsize=7,
              columnspacing=1, handlelength=1.4)
    save(fig, "fig_decisions.pdf")


def main():
    res = load()
    for k, v in write(res).items():
        print(k, "=", v)
    draw(res)


if __name__ == "__main__":
    main()
