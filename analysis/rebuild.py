# -*- coding: utf-8 -*-
"""analysis.rebuild: single-table rebuild entry (one CSV per function).

Single track (see analysis/common.py):
  PRIMARY  FSR<=50% (first 5 levels): all stats/summaries/tables except fig4, standard names.
  FULLFSR  10%-90% nine levels: only the fig4 CAC/TA trend (*_fullfsr.csv).
  DIAG     diagnostic tables, not used in paper statistics.
  PAPER    tables written to paper/, refreshed only when explicitly requested (--all excludes).

Usage (from experiment/):
  python -m analysis.rebuild --list
  python -m analysis.rebuild overview
  python -m analysis.rebuild rbp_values rbp_summary
  python -m analysis.rebuild --scope FULLFSR
  python -m analysis.rebuild --group paper
  python -m analysis.rebuild --all
"""
import argparse
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# key -> (module, function, output_relpath, scope, group)
# group="main" participates in --all; other groups need an explicit key or --group.
AGGREGATORS = {
    # ---------------- PRIMARY FSR<=50%: results/ top-level summaries ----------------
    "overview":                    ("overview", "build_overview", "results/overview.csv", "PRIMARY", "main"),
    "rbp_values":                  ("rbp", "build_rbp_values", "results/rbp_values.csv", "PRIMARY", "main"),
    "rbp_summary":                 ("rbp", "build_rbp_summary", "results/rbp_summary.csv", "PRIMARY", "main"),
    "stability_summary":           ("stability", "build_stability_summary", "results/stability_summary.csv", "PRIMARY", "main"),
    "separation_conditions":       ("separation", "build_separation_conditions", "results/separation_conditions.csv", "PRIMARY", "main"),
    "separation_summary":          ("separation", "build_separation_summary", "results/separation_summary.csv", "PRIMARY", "main"),
    "vardecomp_2way":              ("vardecomp", "build_vardecomp_2way", "results/vardecomp_2way.csv", "PRIMARY", "main"),
    "vardecomp_4way":              ("vardecomp", "build_vardecomp_4way", "results/vardecomp_4way.csv", "PRIMARY", "main"),
    "synthetic_fr":                ("synthetic", "build_synthetic_fr", "results/synthetic_fr.csv", "PRIMARY", "main"),
    "variance_units":              ("variance_units", "build_variance_units", "results/variance_units.csv", "PRIMARY", "main"),
    "vardecomp_mech_pairs":        ("vardecomp_mech", "build_vardecomp_mech_pairs", "results/vardecomp_mech_pairs.csv", "PRIMARY", "main"),
    "vardecomp_mech_pairs_full":   ("vardecomp_mech", "build_vardecomp_mech_pairs_full", "results/vardecomp_mech_pairs_full.csv", "PRIMARY", "main"),
    "vardecomp_mech_perm":         ("vardecomp_mech", "build_vardecomp_mech_perm", "results/vardecomp_mech_perm.csv", "PRIMARY", "main"),
    "vardecomp_mech_perm_dist":    ("vardecomp_mech", "build_vardecomp_mech_perm_dist", "results/vardecomp_mech_perm_dist.csv", "PRIMARY", "main"),
    "vardecomp_mech_ranked":       ("vardecomp_mech", "build_vardecomp_mech_ranked", "results/vardecomp_mech_ranked.csv", "PRIMARY", "main"),
    "vardecomp_mech_rbp4way":      ("vardecomp_mech", "build_vardecomp_mech_rbp4way", "results/vardecomp_mech_rbp4way.csv", "PRIMARY", "main"),
    "resp_surface":                ("vardecomp_mech", "build_resp_surface", "results/resp_surface.csv", "PRIMARY", "main"),
    "pool_perturb_summary":        ("pool_perturb", "build_pool_perturb_summary", "results/pool_perturb_summary.csv", "PRIMARY", "main"),
    "pool_perturb_detail":         ("pool_perturb", "build_pool_perturb_detail", "results/pool_perturb_detail.csv", "PRIMARY", "main"),
    "pool_perturb_indiv":          ("pool_perturb", "build_pool_perturb_indiv", "results/pool_perturb_indiv.csv", "PRIMARY", "main"),
    "pool_perturb_unit_dev":       ("pool_perturb", "build_pool_perturb_unit_dev", "results/pool_perturb_unit_dev.csv", "PRIMARY", "main"),

    # ---------------- FULLFSR nine levels: only fig4 CAC / TA trend ----------------
    "fsr_sensitivity_fullfsr":     ("fsr_sensitivity", "build_fsr_sensitivity_fullfsr", "results/fsr_sensitivity_fullfsr.csv", "FULLFSR", "main"),
    "fsr_acc_trend_fullfsr":       ("fsr_acc_trend", "build_fsr_acc_trend_fullfsr", "results/fsr_acc_trend_fullfsr.csv", "FULLFSR", "main"),
    "fsr_method_acc_fullfsr":      ("fsr_method_acc", "build_fsr_method_acc_fullfsr", "results/fsr_method_acc_fullfsr.csv", "FULLFSR", "main"),
    "fsr_method_acc_agg_fullfsr":  ("fsr_method_acc", "build_fsr_method_acc_agg_fullfsr", "results/fsr_method_acc_agg_fullfsr.csv", "FULLFSR", "main"),

    # ---------------- Diagnostic tables (not in paper stats, explicit refresh) ----------------
    "sanity_scan":                 ("sanity_scan", "main", "results/sanity_scan.csv", "DIAG", "diag"),
    "sanity_impact":               ("sanity_impact", "main", "results/sanity_impact.csv", "DIAG", "diag"),
    "target_diagnosability":       ("diag_target", "main", "results/target_diagnosability.csv", "DIAG", "diag"),

    # ---------------- paper/ tables (explicit refresh, --all excludes) ----------------
    "table_main_results":          ("table_main_results", "build_table_main_results", "paper/main/table_main_results.csv", "PAPER", "paper"),
    "table_synthetic_methods":     ("table_synthetic_methods", "build_table_synthetic_methods", "paper/supplementary/supplementary_table_T8_synthetic_fr_cac.csv", "PAPER", "paper"),
    "table_friedman_nemenyi":      ("table_friedman_nemenyi", "main", "paper/supplementary/supplementary_table_T7_friedman_nemenyi.csv", "PAPER", "paper"),
    "supplementary_t1":            ("supplementary_tables", "make_t1_auto", "paper/supplementary/supplementary_table_T1_datasets_overview.csv", "PAPER", "paper"),
    "supplementary_t2":            ("supplementary_tables", "make_t2", "paper/supplementary/supplementary_table_T2_methods_overview.csv", "PAPER", "paper"),
    "supplementary_t3a":           ("supplementary_tables", "make_t3_classification", "paper/supplementary/supplementary_table_T3_a_CAC_matrix_classification.csv", "PAPER", "paper"),
    "supplementary_t3b":           ("supplementary_tables", "make_t3_regression", "paper/supplementary/supplementary_table_T3_b_CAC_matrix_regression.csv", "PAPER", "paper"),
    "supplementary_t3c":           ("supplementary_tables", "make_t3_clustering", "paper/supplementary/supplementary_table_T3_c_CAC_matrix_clustering.csv", "PAPER", "paper"),
    "supplementary_t4a":           ("supplementary_tables", "make_t4_classification", "paper/supplementary/supplementary_table_T4_a_RBP_matrix_classification.csv", "PAPER", "paper"),
    "supplementary_t4b":           ("supplementary_tables", "make_t4_regression", "paper/supplementary/supplementary_table_T4_b_RBP_matrix_regression.csv", "PAPER", "paper"),
    "supplementary_t4c":           ("supplementary_tables", "make_t4_clustering", "paper/supplementary/supplementary_table_T4_c_RBP_matrix_clustering.csv", "PAPER", "paper"),
    "supplementary_t5":            ("supplementary_tables", "make_t5_auto", "paper/supplementary/supplementary_table_T5_experiment_configuration.csv", "PAPER", "paper"),
}

SCOPES = ("PRIMARY", "FULLFSR", "DIAG", "PAPER")
GROUPS = ("main", "diag", "paper")


def list_all():
    print("%-34s %-9s %-7s %-62s %s"
          % ("KEY", "SCOPE", "GROUP", "OUTPUT", "FUNCTION"))
    print("-" * 145)
    for key, spec in AGGREGATORS.items():
        mod, fn, out, scope, group = spec
        print("%-34s %-9s %-7s %-62s %s.%s"
              % (key, scope, group, out, mod, fn))
    print("\nTotal %d items: main=%d / diag=%d / paper=%d"
          % (len(AGGREGATORS),
             sum(1 for s in AGGREGATORS.values() if s[4] == "main"),
             sum(1 for s in AGGREGATORS.values() if s[4] == "diag"),
             sum(1 for s in AGGREGATORS.values() if s[4] == "paper")))


def build(key):
    """Recompute and write only the table for this key."""
    import pandas as pd
    spec = AGGREGATORS[key]
    mod_name, fn_name, out, scope, group = spec
    mod = importlib.import_module(mod_name)
    getattr(mod, fn_name)()
    path = os.path.join(ROOT, out)
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise RuntimeError("{}: output file missing or empty -> {}".format(key, path))
    df = pd.read_csv(path)
    if df.empty:
        raise RuntimeError("{}: output table is empty -> {}".format(key, path))
    print("  OK  %-34s %-9s -> %-58s rows=%d"
          % (key, scope, out, len(df)))
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description="One CSV per function: single-table rebuild entry")
    ap.add_argument("keys", nargs="*", help="table key(s) to refresh")
    ap.add_argument("--list", action="store_true", help="list all keys / scopes / target files")
    ap.add_argument("--all", action="store_true", help="refresh all group=main tables")
    ap.add_argument("--scope", choices=SCOPES, help="refresh by scope")
    ap.add_argument("--group", choices=GROUPS, help="refresh by group")
    args = ap.parse_args(argv)

    if args.list or (not args.keys and not args.all and not args.scope and not args.group):
        list_all()
        return 0

    keys = []
    if args.all:
        keys += [k for k, s in AGGREGATORS.items() if s[4] == "main"]
    if args.scope:
        keys += [k for k, s in AGGREGATORS.items() if s[3] == args.scope]
    if args.group:
        keys += [k for k, s in AGGREGATORS.items() if s[4] == args.group]
    keys += list(args.keys)
    # preserve order, dedup
    keys = list(dict.fromkeys(keys))
    unknown = [k for k in keys if k not in AGGREGATORS]
    if unknown:
        print("Unknown key: {}".format(unknown), file=sys.stderr)
        return 2

    print("rebuild: {} tables".format(len(keys)))
    for i, key in enumerate(keys, start=1):
        print("[{}/{}] {}".format(i, len(keys), key), flush=True)
        try:
            build(key)
        except Exception:
            import traceback
            traceback.print_exc()
            print("FAILED at {}".format(key), file=sys.stderr)
            return 1
    print("rebuild: all done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
