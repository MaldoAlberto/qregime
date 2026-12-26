"""
Fits the STANDARD analytic model of the surface-code threshold (Fowler et al.
2012):

    p_L(d) = A * (p_phys / p_th) ** ((d+1)/2)

but instead of using the values of A and p_th published in the paper (or those
Azure QRE uses internally, which we cannot audit), A and p_th are fitted
directly to the 27 points we ALREADY MEASURED with our own actual Monte Carlo
simulation (Stim + PyMatching, qec_surface_code_results.json).

This is what makes it possible to build an FTQC resource estimator that does
not depend on any vendor number (neither Azure nor NVIDIA): the formula is
public (Fowler 2012), but the CONSTANTS come from our own data, not from
somebody else's table.
"""
import json
import numpy as np
from scipy.optimize import curve_fit


def load_data(path="qec_surface_code_results.json"):
    rows = json.load(open(path))
    d = np.array([r["distance"] for r in rows], dtype=float)
    p = np.array([r["p_physical"] for r in rows], dtype=float)
    p_l = np.array([r["p_logical"] for r in rows], dtype=float)
    n = np.array([r["num_shots"] for r in rows], dtype=float)
    errs = np.array([r["num_logical_errors"] for r in rows], dtype=float)
    return d, p, p_l, n, errs


def model_log(X, log_A, p_th):
    d, p = X
    # log p_L = log A + (d+1)/2 * log(p / p_th)
    return log_A + (d + 1.0) / 2.0 * np.log(p / p_th)


def fit(verbose=True, p_max_for_fit=0.01):
    d, p, p_l, n, errs = load_data()

    # HONEST FINDING during the fit: for p_physical >= ~0.02, p_logical
    # saturates at ~0.5 for the 3 distances (3, 5 and 7 give practically the
    # same ~0.50) -- this is the "coin toss" regime (the logical qubit no longer
    # retains any information), not a region where the power-law form
    # p_L = A*(p/p_th)^((d+1)/2) can apply. A first naive fit over all 27 points
    # gave R^2=0.28 (very poor) because it forced that saturation into a model
    # that does not contemplate it. The correction, exactly as in the literature
    # (Fowler et al. fit only in the sub-threshold regime where the model is
    # valid): use only the points with p_physical <= p_max_for_fit for the fit.
    mask = (errs > 0) & (p <= p_max_for_fit)
    n_excluded_zero = int(((errs == 0)).sum())
    n_excluded_saturation = int((p > p_max_for_fit).sum())

    y = np.log(p_l[mask])
    X = (d[mask], p[mask])

    # weights: error propagation (delta method) of Var(log X) = Var(X)/X^2, with
    # the binomial standard error the simulation itself reported for each point
    all_rows = json.load(open("qec_surface_code_results.json"))
    stderr_all = np.array([r["p_logical_stderr"] for r in all_rows])
    sigma_log = stderr_all[mask] / p_l[mask]

    p0 = [np.log(0.1), 0.006]
    popt, pcov = curve_fit(model_log, X, y, p0=p0, sigma=sigma_log,
                            absolute_sigma=True, maxfev=20000)
    log_A_fit, p_th_fit = popt
    A_fit = np.exp(log_A_fit)
    perr = np.sqrt(np.diag(pcov))
    p_th_stderr = perr[1]

    # goodness of fit (on the subset used for the fit)
    y_pred = model_log(X, *popt)
    residuals = y - y_pred
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot

    result = {
        "A": A_fit, "p_th": p_th_fit, "p_th_stderr": p_th_stderr,
        "r2_log_fit": r2, "n_points_used": int(mask.sum()),
        "n_points_excluded_zero_errors": n_excluded_zero,
        "n_points_excluded_saturation_regime": n_excluded_saturation,
        "p_max_used_for_fit": p_max_for_fit,
    }

    if verbose:
        print("Fit of the threshold model p_L(d) = A * (p/p_th)^((d+1)/2)")
        print(f"  on our own {int(mask.sum())} measured points (out of 27 in total):")
        print(f"    - {n_excluded_zero} excluded for having 0 observed logical errors")
        print(f"    - {n_excluded_saturation} excluded for being in the saturation regime "
              f"(p_physical > {p_max_for_fit*100:.1f}%, p_logical saturates at ~0.50 whatever d is)")
        print(f"  A (fitted)        = {A_fit:.4f}")
        print(f"  p_th (fitted)     = {p_th_fit*100:.3f}%  +/- {p_th_stderr*100:.3f}pp")
        print(f"  R^2 (on a log scale) = {r2:.4f}")
        print()
        print("  Comparison: the crossing seen by eye in the sweep was ~0.5%-0.8%;")
        print(f"  the published value (Fowler et al. 2012, depolarizing noise) is ~1.0%.")
        print(f"  Our fit ({p_th_fit*100:.2f}%) is our own, not taken from either of the two sources.")

    json.dump(result, open("threshold_fit_result.json", "w"), indent=2)
    return result


if __name__ == "__main__":
    fit()
