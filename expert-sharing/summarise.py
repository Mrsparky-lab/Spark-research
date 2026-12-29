"""Collect per-layer results/L*.json into small CSV tables (pure JSON processing, no heavy maths).

Usage: python3 -I summarise.py results/
"""
import csv, glob, json, os, sys

d = sys.argv[1]
Ls = sorted((json.load(open(p)) for p in glob.glob(os.path.join(d, "L*.json"))), key=lambda r: r["layer"])


def w(name, header, rows):
    with open(os.path.join(d, name), "w", newline="") as f:
        c = csv.writer(f); c.writerow(header); c.writerows(rows)


rows = []
for R in Ls:
    for nm, a in R["A"].items():
        b = R["B"]["measured"][nm]
        rows.append([R["layer"], nm, round(a["cos_to_shared"]["mean"], 4), round(a["cos_to_loo_mean"]["mean"], 4),
                     round(a["rel_resid_vs_loo_mean"]["mean"], 4), round(a["pairwise_abs_cos"]["mean"], 5),
                     round(a["pairwise_abs_cos"]["max"], 4), round(a["nearest_neighbour_abs_cos"]["mean"], 4),
                     round(b["cos_to_aligned_mean_sub"]["mean"], 4), round(b["rel_delta_aligned_mean_sub"]["mean"], 4),
                     round(a["joint_gram_energy_frac_at_k"]["2304"], 3), round(a["joint_gram_energy_frac_at_k"]["4096"], 3)])
w("similarity.csv", ["layer", "proj", "cos_to_shared", "cos_to_loo_mean384", "rel_resid_vs_loo_mean384",
                     "pairwise_abs_cos_mean", "pairwise_abs_cos_max", "nearest_neighbour_abs_cos_mean",
                     "cos_to_aligned_mean128", "rel_resid_vs_aligned_mean128",
                     "joint_basis_energy_k2304", "joint_basis_energy_k4096"], rows)

rows = []
for R in Ls:
    h = R["B"]["hungarian_pairs"]
    s = h["summary"]
    rows.append([R["layer"], s["all_before"]["n"], round(s["all_before"]["mean"], 4), round(s["all_after"]["mean"], 4),
                 round(s["all_after"]["max"], 4), round(sum(h["null_random_gaussian_after"]) / len(h["null_random_gaussian_after"]), 4),
                 round(s["rel_diff_before"]["mean"], 4), round(s["rel_diff_after"]["mean"], 4),
                 round(sum(x["gate"][1] + x["up"][1] + x["down"][1] for x in h["to_shared_before_after"]) / (3 * len(h["to_shared_before_after"])), 4)])
w("alignment.csv", ["layer", "n_pairs", "cos_before", "cos_after_hungarian", "cos_after_max", "null_gaussian_after",
                    "rel_diff_before", "rel_diff_after", "cos_to_shared_after_alignment"], rows)

rows = []
for R in Ls:
    ranks = R["A"]["gate"]["curves_ranks"]
    for nm, a in R["A"].items():
        c = a["curves_rel_fro_err_mean"]; cb = R["B"]["curves_rel_fro_err_mean"][nm]
        for i, r in enumerate(ranks):
            rows.append([R["layer"], nm, "rank", r, round(c["indep"][i], 4), round(c["delta_mean384"][i], 4),
                         round(cb["delta_mean_sub"][i], 4), round(cb["delta_aligned_mean_sub"][i], 4), ""])
        for i, k in enumerate(a["curves_joint_ranks"]):
            rows.append([R["layer"], nm, "joint_k", k, "", "", "", "", round(c["joint_basis"][i], 4)])
w("curves_rel_fro_err.csv", ["layer", "proj", "kind", "rank_or_k", "indep_svd", "mean384_delta_svd",
                             "mean128_delta_svd", "aligned_mean128_delta_svd", "joint_basis"], rows)

rows = []
for R in Ls:
    for k, v in R["C"]["summary"].items():
        rows.append([R["layer"], k, round(v["bpw"], 3), v["rank"] if v["rank"] is not None else "",
                     round(v["w_rel_err_mean"], 4), round(v["out_rel_err"]["mean"], 4), round(v["out_rel_err"]["max"], 4)])
w("output_space.csv", ["layer", "method", "bits_per_weight", "rank_or_k", "weight_rel_fro_err", "output_rel_err_mean",
                       "output_rel_err_max"], rows)
print("wrote 4 CSVs for layers", [R["layer"] for R in Ls])
