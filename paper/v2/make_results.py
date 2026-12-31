"""Every computed number, table and figure of paper/v2/qregime_v2.tex.

    python paper/v2/make_results.py        # about a minute on 4 cores

Writes results.json, numbers.tex (LaTeX macros), table_*.tex and fig_*.pdf in
this folder. The Stim validation and the case studies are read from their
committed results in research/; their own scripts regenerate them.
"""
from __future__ import annotations

import importlib.util
import json
import os
from concurrent.futures import ProcessPoolExecutor
from unittest import mock

import numpy as np

import qregime
from qregime import resources

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
CIRCUITS = {  # file name: label
    "vqe_ansatz": "VQE ansatz", "grover": "Grover", "qft10": "QFT",
    "adder8": "Adder", "qaoa_farm": "QAOA", "kicked_ising_analog_16q": "Kicked Ising",
    "shor_like_sequential": "Shor-like"}
DEVICES = {
    "trapped_ion_quantinuum_h2": "Quantinuum H2, two-qubit error 0.10\\%",
    "superconductor_ibm_heron": "IBM Heron, 2026 calibration (\\texttt{ibm\\_boston}), 0.13\\%",
    "superconductor_ibm": "IBM Heron, earlier calibration (\\texttt{ibm\\_torino}), 0.32\\%"}
BUDGETS = (10_000, 100_000, 1_000_000)
N, T_PYZX, T_SYNTH = 16, 3930, 66313
P_ION = 1e-3
TARGET = 0.5
stim = resources.stim_error_rate  # published average infidelity -> fit convention
D_MAX = resources.MAX_DISTANCE


def decide(job):
    circuit, device = job
    rows = {}
    for budget in BUDGETS:
        r = qregime.decide_regime(os.path.join(ROOT, "examples", "circuits", circuit + ".qasm"),
                                  hardware=device, physical_qubit_budget=budget)
        rows[str(budget)] = {
            "regime": r["regime"], "qubits": r["cost_physical_qubits"],
            "ftqc_qubits": r["ftqc"]["cost_qubits"],
            "qem_reliability": r["qem"]["reliability"],
            "qem_metric": r["qem"]["reliability_metric"],
            "zne_shots": r["qem"]["mitigation"]["total_shots"],
            "partial_qec": r["partial_qec"], "band": r["ftqc_noise_band"]["per_model"],
            "n": r["profile"]["num_qubits"], "two_qubit_gates": r["profile"]["two_qubit_count"],
            "t_pyzx": r["synthesis"]["pyzx_tcount"], "t_synth": r["synthesis"]["tcount"]}
    return rows


def cheapest_partial(tcount, p, noise, target=TARGET):
    """Cheapest point that reaches the target, from the package's own sweep.
    ``p`` is the depolarizing probability, as in the fits."""
    points = resources.code_points(N, tcount, p, resources._load_fit(noise), D_MAX)
    c = min((c for c in points if c["reliability"] >= target),
            key=lambda c: c["cost_qubits"], default=None)
    return c and {"d": c["d"], "qubits": c["cost_qubits"], "reliability": c["reliability"]}


def full(tcount, p, noise, budget):
    f = qregime.estimate_ftqc(N, tcount, p, error_budget=budget, noise_model=noise)
    return {"d": f["codeDistance"], "qubits": f["physicalQubits"]} if f["feasible"] else None


def bare_points(n, tcount, p, fit, d_max=D_MAX, **_):
    """The model of qregime 0.2.0: bare patches, exposed for d rounds per T gate."""
    for d in range(3, d_max + 1, 2):
        rate = resources.logical_failure_rate(d, p, fit)
        for f in resources.DISTILLATION_PROTOCOLS:
            t_error = f.output_error(p)
            yield {"d": d, "data_block": "bare", "factory_protocol": f.name, "num_factories": 1,
                   "data_qubits": n * 2 * d * d, "factory_qubits": f.qubits(d),
                   "cost_qubits": (n + f.tiles) * 2 * d * d, "code_cycles": tcount * 12,
                   "tile_cycles": n * tcount, "p_logical_per_tile_cycle": rate,
                   "distillation_error_total": tcount * t_error,
                   "failure_bound": n * tcount * rate + tcount * t_error,
                   "reliability": (1 - rate) ** (n * tcount) * (1 - t_error) ** tcount}


def corrections() -> list:
    """What each correction of the model does to the flagship circuit at p = 0.1%."""
    rows = []
    one_basis = resources.predicted_logical_error_rate
    two_bases = resources.logical_failure_rate
    layouts = resources.code_points
    for label, rate, points, tcount, p in (
            ("One T per rotation, one basis", one_basis, bare_points, T_PYZX, P_ION),
            ("+ both logical bases", two_bases, bare_points, T_PYZX, P_ION),
            ("+ synthesized rotations", two_bases, bare_points, T_SYNTH, P_ION),
            ("+ waiting and routing", two_bases, layouts, T_SYNTH, P_ION),
            ("+ error rate convention", two_bases, layouts, T_SYNTH,
             resources.stim_error_rate(P_ION))):
        budget = 0.01 if tcount == T_PYZX else 0.008  # synthesis takes 0.002 of the 1%
        with mock.patch.object(resources, "logical_failure_rate", rate), \
                mock.patch.object(resources, "code_points", points):
            rows.append({"label": label, "tcount": tcount, **{
                noise: {"partial": cheapest_partial(tcount, p, noise),
                        "full": full(tcount, p, noise, budget)}
                for noise in ("toy", "si1000")}})
    return rows


def sweep() -> dict:
    """Qubits against two-qubit error rate, SI1000."""
    ps = np.round(np.geomspace(3e-4, 4e-3, 260), 7)
    out = {"p": ps.tolist(), "partial": [], "full": []}
    for p in ps:
        a, b = cheapest_partial(T_SYNTH, stim(p), "si1000"), full(T_SYNTH, stim(p), "si1000", 0.008)
        out["partial"].append(a and a["qubits"])
        out["full"].append(b and b["qubits"])
    return out


def largest_p(tcount_fn, limit) -> float:
    """Largest error rate at which the cost exists and is at most ``limit``, to 1e-6."""
    lo, hi = 1e-4, 4e-3
    while hi - lo > 1e-6:
        mid = (lo + hi) / 2
        r = tcount_fn(mid)
        lo, hi = (mid, hi) if r and r["qubits"] <= limit else (lo, mid)
    return lo


def validation() -> dict:
    with open(os.path.join(ROOT, "research", "qec", "validate_partial_qec_results.json")) as f:
        points = json.load(f)["points"]
    for q in points:
        rate = q["rate_per_interval"] if q["blocks"] > 1 else q["p_fail"]
        q["ratio"] = rate / q["model_p_L"]
        q["ratio_stderr"] = q["ratio"] / np.sqrt(q["fails"])
    return points


def large_distance() -> list:
    with open(os.path.join(ROOT, "research", "qec", "validate_large_distance_results.json")) as f:
        return json.load(f)["points"]


def case_study(name):
    path = os.path.join(ROOT, "research", "case_studies", name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def nighthawk() -> dict:
    study = case_study("ibm_nighthawk_2026_projection")
    ds = list(range(3, 90, 2))
    return {"d": ds, "curves": {
        name: study.reliability_by_distance(f, T_SYNTH, ds) for name, f in study.models().items()},
        "projection": study.compute()["tcounts"][str(T_SYNTH)]}


def compute() -> dict:
    jobs = [(c, h) for h in DEVICES for c in CIRCUITS]
    with ProcessPoolExecutor(4) as pool:
        decisions = {f"{h}/{c}": r for (c, h), r in zip(jobs, pool.map(decide, jobs))}
    cultivation = case_study("google_cultivation_2026").compute()
    limits = {}
    for name, fn in (("partial", lambda p: cheapest_partial(T_SYNTH, stim(p), "si1000")),
                     ("full", lambda p: full(T_SYNTH, stim(p), "si1000", 0.008))):
        limits[name] = {"any": largest_p(fn, 10 ** 9), "20000": largest_p(fn, 20_000)}
    budgets = [int(b) for b in np.unique(np.geomspace(1_000, 40_000, 300).astype(int))]
    stairs = []
    for b in budgets:
        r = qregime.best_within_budget(N, T_SYNTH, stim(P_ION), b, noise_model="toy")
        stairs.append(r["reliability"] if r["realizable"] else 0.0)
    return {"decisions": decisions, "corrections": corrections(), "sweep": sweep(),
            "largest_p": limits, "stairs": {"budget": budgets, "reliability": stairs},
            "validation": validation(), "large_distance": large_distance(),
            "nighthawk": nighthawk(),
            "cultivation": {k: cultivation[k][str(T_SYNTH)] for k in
                            ("t_state", "cultivation_instead_of_distillation")},
            "fits": {m: {k: resources._load_fit(m)[k] for k in ("A", "p_th", "p_th_stderr")}
                     for m in ("sd6", "si1000", "toy")}}


# --- output -----------------------------------------------------------------

def num(x):
    if x is None:
        return "none"
    return f"{x:,.0f}".replace(",", "{,}")


def power(x):
    mantissa, exponent = f"{x:.0e}".split("e")
    return f"{x:.2f}" if x >= 0.01 else f"{mantissa}\\times10^{{{int(exponent)}}}"


def regime_cell(row):
    r = row["regime"]
    if r.startswith("PARTIAL"):
        return f"pQEC, {num(row['qubits'])}"
    return "\\textsc{gap}" if r == "GAP" else f"{r}, {num(row['qubits'])}"


def write_tables(res):
    lines = []
    for device, p in DEVICES.items():
        lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{p}}}}} \\\\")
        for c, label in CIRCUITS.items():
            rows = res["decisions"][f"{device}/{c}"]
            r = rows["100000"]
            cells = [regime_cell(rows[str(b)]) for b in BUDGETS]
            ft = num(r["ftqc_qubits"]) if r["ftqc_qubits"] else "none"
            lines.append(f"{label} & {r['n']} & {num(r['t_synth'])} & "
                         f"{r['qem_reliability']:.3f} & {ft} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    with open(os.path.join(HERE, "table_decisions.tex"), "w") as f:
        f.write("\n".join(lines[:-1]) + "\n")

    lines = []
    for row in res["corrections"]:
        cells = [f"{num(row[m][k]['qubits'])} ({row[m][k]['d']})"
                 for m in ("toy", "si1000") for k in ("partial", "full")]
        lines.append(f"{row['label']} & {num(row['tcount'])} & " + " & ".join(cells) + " \\\\")
    with open(os.path.join(HERE, "table_corrections.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def write_numbers(res):
    flag = res["decisions"]["trapped_ion_quantinuum_h2/shor_like_sequential"]["100000"]
    one = [q["ratio"] for q in res["validation"] if q["blocks"] == 1]
    many = [q["ratio"] for q in res["validation"] if q["blocks"] > 1]
    cult = res["cultivation"]["cultivation_instead_of_distillation"]
    proj = res["nighthawk"]["projection"]
    half = {k: proj[k]["half_success"] for k in proj}
    measured_at = dict(zip(res["nighthawk"]["d"], res["nighthawk"]["curves"]["measured_ml"]))
    last = res["corrections"][-1]
    first = res["corrections"][0]
    far = res["large_distance"]
    solid = [q["ratio"] for q in far if q["fails"] >= 20]
    macros = {
        "FlagPartialQubits": num(flag["partial_qec"]["cost_qubits"]),
        "FlagPartialD": flag["partial_qec"]["code_distance"],
        "FlagPartialRel": f"{100 * flag['partial_qec']['reliability']:.0f}\\%",
        "FlagFullQubits": num(flag["ftqc_qubits"]),
        "FlagSaving": f"{100 * (1 - flag['partial_qec']['cost_qubits'] / flag['ftqc_qubits']):.0f}\\%",
        "FlagQemRel": f"{flag['qem_reliability']:.3f}",
        "FlagTwoQ": num(flag["two_qubit_gates"]),
        "FlagZneShots": f"{flag['zne_shots']:.0e}".replace("e+", "\\times10^{") + "}",
        "BandMin": num(min(m["physical_qubits"] for m in flag["band"].values())),
        "BandMax": num(max(m["physical_qubits"] for m in flag["band"].values())),
        "OldPartialQubits": num(first["toy"]["partial"]["qubits"]),
        "OldFullQubits": num(first["toy"]["full"]["qubits"]),
        "PartialGrowth": f"{last['toy']['partial']['qubits'] / first['toy']['partial']['qubits']:.1f}",
        "FullGrowth": f"{last['toy']['full']['qubits'] / first['toy']['full']['qubits']:.1f}",
        "PartialAnyP": f"{100 * res['largest_p']['partial']['any']:.2f}\\%",
        "FullAnyP": f"{100 * res['largest_p']['full']['any']:.2f}\\%",
        "PartialCheapP": f"{100 * res['largest_p']['partial']['20000']:.2f}\\%",
        "FullCheapP": f"{100 * res['largest_p']['full']['20000']:.2f}\\%",
        "ValMin": f"{min(one):.2f}", "ValMax": f"{max(one):.2f}", "ValCount": len(one),
        "ValWithin": sum(0.75 <= r <= 1.35 for r in one),
        "LongMin": f"{min(many):.2f}", "LongMax": f"{max(many):.2f}", "LongCount": len(many),
        "NightFitD": half["qregime_si1000"]["d"],
        "NightFitQubits": num(half["qregime_si1000"]["cost_qubits"]),
        "NightAtFit": power(measured_at[half["qregime_si1000"]["d"]]),
        "NightHalfD": half["measured_ml"]["d"], "NightHalfQubits": num(half["measured_ml"]["cost_qubits"]),
        "NightHalfDLow": half["measured_ml_high"]["d"], "NightHalfDHigh": half["measured_ml_low"]["d"],
        "OldModelRel": power(max(r["reliability"] for r in resources.code_points(
            N, T_SYNTH, P_ION, resources._load_fit("toy"), 11) if r["d"] == 11)),
        "FarCount": len(far), "FarSolid": len(solid),
        "FarMin": f"{min(solid):.2f}", "FarMax": f"{max(solid):.2f}",
        "NightNeedD": proj["measured_ml"]["distance_needed"],
        "NightNeedQubits": num(proj["measured_ml"]["data_qubits_at_distance_needed"]),
        "NightDefaultQubits": num(proj["qregime_si1000"]["ftqc"]["physicalQubits"]),
        "NightMedianQubits": num(proj["deltakit_median"]["ftqc"]["physicalQubits"]),
        "CultQubits": num(cult["cultivation"]["reliability_50pct"]["qubits"]),
        "DistQubits": num(cult["15-to-1"]["reliability_50pct"]["qubits"]),
        "CultCap": f"{100 * cult['cultivation']['success_from_T_errors_alone']:.0f}\\%",
        "WillowSuccess":
            f"{100 * res['cultivation']['t_state']['circuit_success_from_T_errors_alone']['willow_measured']:.2f}\\%",
        "WillowGap": f"{res['cultivation']['t_state']['gap_factor_vs_measured']:.0f}",
    }
    with open(os.path.join(HERE, "numbers.tex"), "w") as f:
        f.write("% Written by make_results.py. Do not edit.\n")
        f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())
    return macros


BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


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

    # Cost: error rate needed, and what a budget buys.
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.35), gridspec_kw={"wspace": 0.28})
    s = res["sweep"]
    p = 100 * np.array(s["p"])
    for key, color, label in (("partial", BLUE, "Partial QEC, 50% target"),
                              ("full", ORANGE, "Full fault tolerance, 1% budget")):
        a.plot(p, [np.nan if q is None else q for q in s[key]], color=color, lw=1.6, label=label)
    a.axvline(0.32, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    a.text(0.313, 2.2e3, "ibm_torino\nprofile", ha="right", va="bottom", fontsize=7, color=MUTED)
    a.set(xscale="log", yscale="log", xlim=(0.03, 0.4), ylim=(2e3, 4e6),
          xlabel="Two-qubit error rate (%)", ylabel="Physical qubits")
    a.set_xticks([0.03, 0.05, 0.1, 0.2, 0.32], ["0.03", "0.05", "0.1", "0.2", "0.32"])
    a.minorticks_off()
    a.legend(loc="upper left", fontsize=7)
    a.set_title("(a) SI1000 noise", loc="left", fontsize=8)
    st = res["stairs"]
    b.step(np.array(st["budget"]) / 1000, st["reliability"], where="post", color=BLUE, lw=1.6)
    b.axhline(TARGET, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    b.text(39.5, TARGET + 0.02, "50% target", ha="right", fontsize=7, color=MUTED)
    last = res["corrections"][-1]["toy"]
    for point, label, dy in ((last["partial"], "partial QEC", -0.24), (last["full"], "full", -0.13)):
        rel = next(r for q, r in zip(st["budget"], st["reliability"]) if q >= point["qubits"])
        b.plot(point["qubits"] / 1000, rel, "o", ms=5, color=BLUE, mec="white", mew=1)
        b.text(point["qubits"] / 1000 + 0.8, rel + dy, f"{label}\n{point['qubits']:,}",
               fontsize=7, va="center")
    b.set(xlim=(0, 40), ylim=(0, 1.04), xlabel="Qubit budget (thousands)",
          ylabel="Best reachable reliability")
    b.set_title("(b) Trapped-ion noise, error 0.10%", loc="left", fontsize=8)
    save(fig, "fig_cost.pdf")

    # Validation: simulated over modelled logical error.
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.0), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, noise, title in zip(axes, ("toy", "si1000"), ("Trapped-ion", "SI1000")):
        for basis, color, dx in (("z", BLUE, -0.22), ("x", ORANGE, 0.22)):
            pts = [q for q in res["validation"] if q["model"] == noise and q["basis"] == basis
                   and q["blocks"] == 1]
            ps = sorted({q["p"] for q in pts})
            x = [q["d"] + dx + 0.3 * (ps.index(q["p"]) - (len(ps) - 1) / 2) for q in pts]
            ax.errorbar(x, [q["ratio"] for q in pts], yerr=[2 * q["ratio_stderr"] for q in pts],
                        fmt="o", ms=3.2, color=color, lw=0.8, label=f"{basis.upper()} memory")
        ax.axhline(1, color=MUTED, lw=0.8)
        ax.set(xticks=[3, 5, 7, 9, 11], xlabel="Code distance", ylim=(0, 2.6))
        ax.set_title(title, loc="left", fontsize=8)
    axes[0].set_ylabel("Simulated / modelled")
    axes[0].legend(loc="upper right", fontsize=6.5, handletextpad=0.2, borderpad=0)
    save(fig, "fig_validation.pdf")

    # Nighthawk: reliability against distance.
    fig, ax = plt.subplots(figsize=(3.45, 2.15))
    n = res["nighthawk"]
    c = n["curves"]
    ax.fill_between(n["d"], c["measured_ml_low"], c["measured_ml_high"], color=BLUE, alpha=0.18, lw=0)
    ax.plot(n["d"], c["measured_ml"], color=BLUE, lw=1.6, label="Measured $\\Lambda$ (band: 95% interval)")
    ax.plot(n["d"], c["qregime_si1000"], color=ORANGE, lw=1.6, label="SI1000 fit")
    ax.plot(n["d"], c["deltakit_median"], color=AQUA, lw=1.6, label="Median calibration")
    ax.axhline(TARGET, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set(xlim=(3, 89), ylim=(0, 1.04), xlabel="Code distance", ylabel="Success, logical errors only")
    ax.legend(loc="lower center", bbox_to_anchor=(0.46, 1.0), fontsize=6.5, ncol=2,
              columnspacing=1, handlelength=1.4)
    save(fig, "fig_nighthawk.pdf")


def main():
    res = compute()
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    macros = write_numbers(res)
    write_tables(res)
    draw(res)
    print("\n".join(f"{k} = {v}" for k, v in macros.items()))


if __name__ == "__main__":
    main()
