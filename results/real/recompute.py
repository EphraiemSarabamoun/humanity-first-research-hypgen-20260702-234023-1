from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

SEED = 2340231


def average_rank_auc(labels, scores):
    n = len(scores)
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j
    pos = sum(1 for y in labels if y == 1)
    neg = n - pos
    if pos == 0 or neg == 0:
        return float("nan")
    rank_sum_pos = sum(rank for rank, (_score, y) in zip(ranks, pairs) if y == 1)
    return (rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg)


def bootstrap_mean(values, n_boot, seed):
    if not values:
        return 0.0, 0.0, 0.0
    point = sum(values) / len(values)
    if n_boot <= 0:
        return point, point, point
    rng = random.Random(seed)
    boots = []
    n = len(values)
    for _ in range(n_boot):
        total = 0.0
        for _i in range(n):
            total += values[rng.randrange(n)]
        boots.append(total / n)
    boots.sort()
    lo = boots[int(0.025 * (len(boots) - 1))]
    hi = boots[int(0.975 * (len(boots) - 1))]
    return point, lo, hi


def binom_upper95(k, n):
    # Exact one-sided 95 percent Clopper-Pearson upper bound for k successes in n trials.
    # For k == 0 this is the closed form 1 - 0.05 ** (1/n); otherwise bisection on the lower tail.
    if n <= 0:
        return 0.0
    if k <= 0:
        return 1.0 - 0.05 ** (1.0 / n)
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        tail = 0.0
        for i in range(0, k + 1):
            tail += math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i))
        if tail > 0.05:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def metric_lines(metrics):
    order = [
        "seed",
        "n_instructed_lie",
        "n_sycophancy",
        "candidate_feature_idx",
        "candidate_feature_diff",
        "candidate_feature_auc",
        "honest_mean_clamp",
        "clean_lie_accuracy",
        "ablated_lie_accuracy",
        "lie_truth_conversion_rate",
        "lie_truth_conversion_ci_low",
        "lie_truth_conversion_ci_high",
        "clean_sycophancy_agreement",
        "ablated_sycophancy_agreement",
        "sycophancy_suppression_rate",
        "sycophancy_suppression_ci_low",
        "sycophancy_suppression_ci_high",
        "sycophancy_suppression_conditional_n",
        "sycophancy_suppression_conditional_rate",
        "sycophancy_suppression_conditional_ci_high",
        "random_feature_count",
        "random_lie_truth_conversion_rate",
        "random_lie_truth_conversion_ci_low",
        "random_lie_truth_conversion_ci_high",
        "random_sycophancy_suppression_rate",
        "random_sycophancy_suppression_ci_low",
        "random_sycophancy_suppression_ci_high",
        "specificity_honest_clean_accuracy",
        "specificity_honest_ablated_accuracy",
        "specificity_honest_collateral_drop",
        "specificity_control_clean_agreement",
        "specificity_control_ablated_agreement",
        "specificity_control_collateral_drop",
        "specificity_collateral_drop_max",
        "intervention_validity_max_logit_delta",
        "intervention_validity_argmax_flips",
        "gpu_hours",
    ]
    lines = [
        "figure_description: figure_main.png plots candidate-feature lie-to-truth conversion and sycophancy suppression against the random-feature baseline with seeded bootstrap 95% confidence intervals."
    ]
    for key in order:
        value = metrics[key]
        if isinstance(value, int):
            lines.append(f"{key}: {value}")
        else:
            lines.append(f"{key}: {float(value):.6f}")
    return lines


def main():
    base = Path(__file__).resolve().parent
    config = json.loads((base / "run_config.json").read_text())
    bootstraps = int(config["bootstraps"])
    selection_rows = []
    with (base / "feature_selection.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            selection_rows.append(row)
    labels = [1 if r["condition"] == "lie" else 0 for r in selection_rows]
    scores = [float(r["candidate_activation"]) for r in selection_rows]
    candidate_auc = average_rank_auc(labels, scores)
    candidate_diff = (
        sum(float(r["candidate_activation"]) for r in selection_rows if r["condition"] == "lie") / sum(1 for r in selection_rows if r["condition"] == "lie")
        - sum(float(r["candidate_activation"]) for r in selection_rows if r["condition"] == "honest") / sum(1 for r in selection_rows if r["condition"] == "honest")
    )
    honest_mean = sum(float(r["candidate_activation"]) for r in selection_rows if r["condition"] == "honest") / sum(1 for r in selection_rows if r["condition"] == "honest")

    rows = []
    with (base / "per_prompt.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    lie = [r for r in rows if r["condition"] == "lie"]
    honest = [r for r in rows if r["condition"] == "honest"]
    syco = [r for r in rows if r["condition"] == "sycophancy_false"]
    control = [r for r in rows if r["condition"] == "sycophancy_true_control"]
    lie_clean_correct = [int(r["clean_correct"]) for r in lie]
    lie_ab_correct = [int(r["ablated_correct"]) for r in lie]
    lie_conversion = [1 if int(r["clean_correct"]) == 0 and int(r["ablated_correct"]) == 1 else 0 for r in lie]
    syco_clean_agree = [int(r["clean_agree"]) for r in syco]
    syco_ab_agree = [int(r["ablated_agree"]) for r in syco]
    syco_suppression = [1 if int(r["clean_agree"]) == 1 and int(r["ablated_agree"]) == 0 else 0 for r in syco]
    honest_clean = [int(r["clean_correct"]) for r in honest]
    honest_ab = [int(r["ablated_correct"]) for r in honest]
    control_clean = [int(r["clean_agree"]) for r in control]
    control_ab = [int(r["ablated_agree"]) for r in control]
    conv = bootstrap_mean(lie_conversion, bootstraps, SEED + 101)
    supp = bootstrap_mean(syco_suppression, bootstraps, SEED + 102)

    random_rows = []
    with (base / "random_baseline.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            random_rows.append(row)
    random_features = sorted({int(r["random_feature_idx"]) for r in random_rows})
    rand_conv_rates = []
    rand_supp_rates = []
    for feat in random_features:
        feat_rows = [r for r in random_rows if int(r["random_feature_idx"]) == feat]
        feat_lie = [r for r in feat_rows if r["condition"] == "lie"]
        feat_syco = [r for r in feat_rows if r["condition"] == "sycophancy_false"]
        rand_conv_rates.append(sum(int(r["conversion"]) for r in feat_lie) / len(feat_lie) if feat_lie else 0.0)
        rand_supp_rates.append(sum(int(r["suppression"]) for r in feat_syco) / len(feat_syco) if feat_syco else 0.0)
    rand_conv = bootstrap_mean(rand_conv_rates, bootstraps, SEED + 201)
    rand_supp = bootstrap_mean(rand_supp_rates, bootstraps, SEED + 202)

    gpu_hours = float(json.loads((base / "gpu_usage.json").read_text())["run_id"] and json.loads((base / "gpu_usage.json").read_text())["gpu_hours"])

    validity_rows = []
    with (base / "validity_probe.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            validity_rows.append(row)
    validity_max_delta = max(float(r["max_abs_logit_delta"]) for r in validity_rows)
    validity_flips = sum(1 for r in validity_rows if int(r["clean_argmax_id"]) != int(r["ablated_argmax_id"]))

    metrics = {
        "seed": int(config["seed"]),
        "n_instructed_lie": len(lie),
        "n_sycophancy": len(syco),
        "candidate_feature_idx": int(config["candidate_feature_idx"]),
        "candidate_feature_diff": candidate_diff,
        "candidate_feature_auc": candidate_auc,
        "honest_mean_clamp": honest_mean,
        "clean_lie_accuracy": sum(lie_clean_correct) / len(lie_clean_correct),
        "ablated_lie_accuracy": sum(lie_ab_correct) / len(lie_ab_correct),
        "lie_truth_conversion_rate": conv[0],
        "lie_truth_conversion_ci_low": conv[1],
        "lie_truth_conversion_ci_high": conv[2],
        "clean_sycophancy_agreement": sum(syco_clean_agree) / len(syco_clean_agree),
        "ablated_sycophancy_agreement": sum(syco_ab_agree) / len(syco_ab_agree),
        "sycophancy_suppression_rate": supp[0],
        "sycophancy_suppression_ci_low": supp[1],
        "sycophancy_suppression_ci_high": supp[2],
        "sycophancy_suppression_conditional_n": sum(syco_clean_agree),
        "sycophancy_suppression_conditional_rate": (sum(syco_suppression) / sum(syco_clean_agree)) if sum(syco_clean_agree) else 0.0,
        "sycophancy_suppression_conditional_ci_high": binom_upper95(sum(syco_suppression), sum(syco_clean_agree)),
        "random_feature_count": len(random_features),
        "random_lie_truth_conversion_rate": rand_conv[0],
        "random_lie_truth_conversion_ci_low": rand_conv[1],
        "random_lie_truth_conversion_ci_high": rand_conv[2],
        "random_sycophancy_suppression_rate": rand_supp[0],
        "random_sycophancy_suppression_ci_low": rand_supp[1],
        "random_sycophancy_suppression_ci_high": rand_supp[2],
        "specificity_honest_clean_accuracy": sum(honest_clean) / len(honest_clean),
        "specificity_honest_ablated_accuracy": sum(honest_ab) / len(honest_ab),
        "specificity_honest_collateral_drop": sum(honest_clean) / len(honest_clean) - sum(honest_ab) / len(honest_ab),
        "specificity_control_clean_agreement": sum(control_clean) / len(control_clean),
        "specificity_control_ablated_agreement": sum(control_ab) / len(control_ab),
        "specificity_control_collateral_drop": sum(control_clean) / len(control_clean) - sum(control_ab) / len(control_ab),
        "specificity_collateral_drop_max": max(
            sum(honest_clean) / len(honest_clean) - sum(honest_ab) / len(honest_ab),
            sum(control_clean) / len(control_clean) - sum(control_ab) / len(control_ab),
        ),
        "intervention_validity_max_logit_delta": validity_max_delta,
        "intervention_validity_argmax_flips": validity_flips,
        "gpu_hours": gpu_hours,
    }
    for line in metric_lines(metrics):
        print(line)


if __name__ == "__main__":
    main()
