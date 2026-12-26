"""
ml_lofo_combined_predictor.py -- answers the second request for improvement:
"add further predictors/metrics, possibly through ML, to improve predictive
power."

IMPORTANT CONTEXT (why this had not been done before, honestly): an earlier
version of this project DID train a decision tree (85.1%) and a logistic
regression (88.8%) on a smaller dataset (62 instances, 4 families), but with
ORDINARY 5-fold CROSS-VALIDATION -- not "leave-one-family-out" (LOFO). When
the SINGLE-feature rule (spectral_sparsifiability) was later re-checked with
real LOFO on the full dataset of 98 instances / 9 families, the honest figure
fell to 70.4% -- exactly equal to the trivial baseline. The COMBINED ML models
were never re-evaluated with that same honest protocol. This script does it.

METHOD: it combines ALL the structural features already computed for the 98
instances (including the tensor-network contraction cost, which the paper only
used on 9 points for a raw correlation -- here it is used as a feature of a
real classifier, for all 98 instances), trains logistic regression and a
decision tree, and evaluates with LeaveOneGroupOut BY FAMILY -- not a single
instance of the test family was seen in the training of that fold, the same
standard the rest of this project demands.

SECOND TEST, harder still: the same models, trained on ALL 98 instances, are
evaluated on the set of 18 LARGE, never-seen circuits of
large_scale_generalization_test.py -- a test of generalization in scale, not
only in family.
"""
import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

FEATURES = ["num_qubits", "num_gates", "avg_degree", "max_degree",
            "tcount_frac", "spectral_sparsifiability", "contraction_width", "log2_flops"]


def load_98():
    with open("circuit_dataset_with_tensor_network.json") as f:
        rows = json.load(f)
    X = np.array([[r[f] for f in FEATURES] for r in rows], dtype=float)
    y = np.array([1 if r["zx_tcount_reduction_pct"] > 0 else 0 for r in rows])
    groups = np.array([r["name"].split("_")[0] for r in rows])
    return X, y, groups, rows


def lofo_eval(model_ctor, X, y, groups):
    logo = LeaveOneGroupOut()
    fold_acc = []
    all_correct = 0
    for train_idx, test_idx in logo.split(X, y, groups):
        scaler = StandardScaler().fit(X[train_idx])
        Xtr, Xte = scaler.transform(X[train_idx]), scaler.transform(X[test_idx])
        model = model_ctor()
        model.fit(Xtr, y[train_idx])
        pred = model.predict(Xte)
        acc = (pred == y[test_idx]).mean()
        fold_acc.append((groups[test_idx][0], acc, len(test_idx)))
        all_correct += (pred == y[test_idx]).sum()
    pooled_acc = all_correct / len(y)
    return fold_acc, pooled_acc


def main():
    X, y, groups, rows = load_98()
    print(f"Dataset: {len(y)} instances, {len(set(groups))} families, "
          f"majority class (helps={y.mean()*100:.1f}% of the time)\n")

    print("=== Logistic regression, real LOFO (LeaveOneGroupOut by family) ===")
    fold_acc, pooled = lofo_eval(lambda: LogisticRegression(max_iter=2000), X, y, groups)
    for fam, acc, n in fold_acc:
        print(f"  test family = {fam:14s} n={n:3d}  precision={acc*100:5.1f}%")
    print(f"  -> pooled LOFO accuracy: {pooled*100:.1f}%\n")

    print("=== Decision tree (depth<=3), real LOFO ===")
    fold_acc_tree, pooled_tree = lofo_eval(
        lambda: DecisionTreeClassifier(max_depth=3, random_state=0), X, y, groups)
    for fam, acc, n in fold_acc_tree:
        print(f"  test family = {fam:14s} n={n:3d}  precision={acc*100:5.1f}%")
    print(f"  -> pooled LOFO accuracy: {pooled_tree*100:.1f}%\n")

    majority_baseline = max(y.mean(), 1 - y.mean())
    print(f"Trivial baseline (majority class, without LOFO -- optimistic upper bound): {majority_baseline*100:.1f}%")
    print(f"Single-feature rule already deployed (spectral_sparsifiability, real LOFO, earlier session): 70.4%")

    # --- second test: generalization to the 18 LARGE, never-seen circuits ---
    print("\n=== Generalization in scale: models trained on the 98 instances, "
          "evaluated on the 18 large, never-seen circuits ===")
    try:
        with open("circuit_dataset_large_scale_heldout.json") as f:
            large_rows = json.load(f)
        with open("large_scale_deployed_rule_results.json") as f:
            large_results = json.load(f)
    except FileNotFoundError:
        print("  (the files of the large-scale sweep are missing -- first run "
              "large_scale_generalization_test.py y large_scale_deployed_rule_check.py)")
        return

    # only the features that WERE also computed for the large set can be used
    # (the tensor-network contraction cost was not run there -- declared as a
    # limit: cotengra is expensive at this scale and the cost was not
    # justified for this additional test alone)
    reduced_features = ["num_qubits", "num_gates", "avg_degree", "max_degree", "tcount_frac"]
    Xr = np.array([[r[f] for f in FEATURES if f in reduced_features] for r in rows], dtype=float)
    idx = [FEATURES.index(f) for f in reduced_features]
    Xr = X[:, idx]
    scaler = StandardScaler().fit(Xr)
    logreg = LogisticRegression(max_iter=2000).fit(scaler.transform(Xr), y)
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(scaler.transform(Xr), y)

    large_by_name = {r["name"]: r for r in large_rows}
    correct_log, correct_tree, n_eval = 0, 0, 0
    for row in large_results["rows"]:
        name = row["name"]
        lr = large_by_name.get(name)
        if lr is None:
            continue
        feats = np.array([[lr[f] for f in reduced_features]], dtype=float)
        actual = 1 if row["actual_helps"] else 0
        pred_log = int(logreg.predict(scaler.transform(feats))[0])
        pred_tree = int(tree.predict(scaler.transform(feats))[0])
        correct_log += (pred_log == actual)
        correct_tree += (pred_tree == actual)
        n_eval += 1
        print(f"  {name:20s}  logreg={pred_log}  arbol={pred_tree}  real={actual}")
    print(f"\n  Logistic regression on large, never-seen circuits: {correct_log}/{n_eval} = {correct_log/n_eval*100:.1f}%")
    print(f"  Decision tree on large, never-seen circuits:    {correct_tree}/{n_eval} = {correct_tree/n_eval*100:.1f}%")
    print(f"  (for comparison: the ALREADY DEPLOYED rule got {large_results['accuracy']*100:.1f}% "
          f"on the same set, see large_scale_deployed_rule_check.py)")

    with open("ml_lofo_results.json", "w") as f:
        json.dump({
            "logreg_lofo_pooled": pooled, "tree_lofo_pooled": pooled_tree,
            "majority_baseline": majority_baseline,
            "logreg_large_scale_acc": correct_log / n_eval,
            "tree_large_scale_acc": correct_tree / n_eval,
            "deployed_rule_large_scale_acc": large_results["accuracy"],
            "n_98": len(y), "n_large": n_eval,
        }, f, indent=2)


if __name__ == "__main__":
    main()
