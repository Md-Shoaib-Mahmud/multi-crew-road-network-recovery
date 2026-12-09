"""Experiment plans (which methods, instances, crews, seeds and budgets) for each profile.

Profiles
  smoke  minutes; checks that every component runs (used by tests and by a fresh HPC/Colab run)
  core   the evidence generated for this repository on a 6-core laptop (about a day): Sioux Falls 10 seeds (E1, E2),
         5 (E3), 10 (E4); Anaheim 3 seeds; Chicago-Sketch 3 seeds, n = 20, K = 2. Unchanged, so that the core run can
         be reproduced exactly.
  full   the publication-scale design of the idea document (1-4 crews, 20-30 seeds on Sioux Falls and Anaheim,
         10 seeds and both damage sizes on Chicago-Sketch, long reference runs everywhere); needs a cluster.
         HPC completion of the design (documented in Research_Audit.md and docs/METHODOLOGY.md, section 10):
           * the fixed-surrogate GA uses its default 150 generations on every network (the 50-generation cap on
             Anaheim was a compute limit of the laptop run);
           * E4 (equal wall-clock) also covers Chicago-Sketch, the network with the most expensive equilibrium
             solves (idea section I: fixed vs adaptive control at equal wall-clock across the network scale).

Exact-solve budgets B (distinct equilibrium states a run may solve) per (network, n). With pop_size = 20 the exact
GA spends about 20 * n states on its initial population; B is set so that this is at most ~20 % of B (for n = 10
on Sioux Falls the whole state space has only 1023 states). Anytime curves are recorded, so the quality at smaller
budgets is read off the same runs (no budget-limited method uses B to steer its search).

E4 compares fixed and adaptive control at equal *wall-clock* (overhead + charged solve seconds) instead of equal
exact solves, as required by the idea document (section I).
"""
from __future__ import annotations

from .experiments import METHODS

BUDGET = {("SiouxFalls", 10): 400, ("SiouxFalls", 14): 2000, ("Anaheim", 20): 2000, ("Anaheim", 40): 4000,
          ("ChicagoSketch", 20): 1600, ("ChicagoSketch", 40): 3200}
# seconds (E4). Chicago-Sketch (full profile only): 4800 s is the measured median total time of the exact GA at its
# budget B = 1600 on n = 20 (4720 s, core run); n = 40 scales it with the budget ratio B(40) / B(20) = 2.
TIME_LIMIT = {("SiouxFalls", 14): 60.0, ("Anaheim", 40): 600.0, ("Anaheim", 20): 300.0,
              ("ChicagoSketch", 20): 4800.0, ("ChicagoSketch", 40): 9600.0}

MAIN = ["rule_flow_ratio", "rule_flow", "rule_spt", "rule_betweenness", "rule_closed_first_spt", "greedy_dtstt",
        "greedy_ratio", "sa_exact", "ga_exact", "ga_gnn_surrogate_only", "ga_tree_fixed", "ga_gnn_fixed_noft",
        "ga_gnn_adaptive"]
ABLATION = ["ga_exact", "ga_exact_nols", "ga_gnn_adaptive", "ga_gnn_fixed", "ga_gnn_adaptive_noft",
            "ga_gnn_adaptive_nounc", "ga_gnn_adaptive_nols", "ga_random_prescreen", "ga_tree_adaptive"]
DETERMINISTIC = {m for m, s in METHODS.items() if s["kind"] in ("rule", "greedy", "additive")}

# one-factor-at-a-time parameter study around the default configuration of the proposed method
PARAM_STUDY = [
    ("pop_size=10", dict(ga_over=dict(pop_size=10))), ("pop_size=30", dict(ga_over=dict(pop_size=30))),
    ("n_candidates=20", dict(ga_over=dict(n_candidates=20))), ("n_candidates=80", dict(ga_over=dict(n_candidates=80))),
    ("p_mutation=0.2", dict(ga_over=dict(p_mutation=0.2))), ("p_mutation=0.7", dict(ga_over=dict(p_mutation=0.7))),
    ("p_crossover=0.7", dict(ga_over=dict(p_crossover=0.7))),
    ("rho_bounds=[0.05,0.3]", dict(ctrl_over=dict(rho_min=0.05, rho_max=0.3, rho_init=0.15))),
    ("rho_bounds=[0.2,0.9]", dict(ctrl_over=dict(rho_min=0.2, rho_max=0.9, rho_init=0.5))),
    ("tau_weight=0", dict(ctrl_over=dict(tau_weight=0.0))), ("tau_weight=1", dict(ctrl_over=dict(tau_weight=1.0))),
    ("lcb_beta=0", dict(ctrl_over=dict(lcb_beta=0.0))), ("lcb_beta=2", dict(ctrl_over=dict(lcb_beta=2.0))),
    ("ensemble=3", dict(ensemble_size=3)),
    ("ft_min_new=10", dict(ctrl_over=dict(ft_min_new=10))), ("ft_min_new=50", dict(ctrl_over=dict(ft_min_new=50))),
]
EXACT_PARAM_STUDY = [("pop_size=10", dict(ga_over=dict(pop_size=10))),
                     ("pop_size=30", dict(ga_over=dict(pop_size=30)))]
RHO_SWEEP = [0.1, 0.2, 0.45, 0.6]     # fixed-rho sweep (fixed vs adaptive at equal budgets)


def _jobs(experiment, network, scen_ids, Ks, methods, seeds, n_by_scen, budget_mult=1.0, extra=None,
          budget=False):
    out = []
    for sid in scen_ids:
        B = int(BUDGET[(network, n_by_scen[sid])] * budget_mult) if budget is False else budget
        for K in Ks:
            for m in methods:
                for s in ([0] if m in DETERMINISTIC else seeds):
                    j = dict(experiment=experiment, network=network, scenario_id=sid, method=m, K=K, seed=s, budget=B)
                    if extra:
                        j.update(extra)
                    out.append(j)
    return out


# =====================================================================================================================
# v2: the revision design (docs/PREREGISTRATION_v2.md). The 14,184 runs of the v1 `full` profile are NOT repeated:
# they are valid under the unchanged objective and are merged into the analysis. The revision adds only what the v1
# assessment and the professor's feedback require.
# =====================================================================================================================
R1_STOCHASTIC = ["ga_exact_p10", "ga_exact_p10_gs", "ga_gnn_adaptive_gs", "greedy_ratio_sa"]
R1_DETERMINISTIC = ["rule_wspt_ue", "mip_wct_ue"]
R2_STOCHASTIC = ["ga_gnn_adaptive", "ga_gnn_adaptive_gs", "ga_exact_p10", "greedy_ratio_sa", "sa_exact"]
R2_DETERMINISTIC = ["greedy_ratio", "rule_closed_first_spt", "rule_flow_ratio", "rule_wspt_ue", "mip_wct_ue"]
# Test scenarios whose fully damaged state disconnects OD pairs (unmet demand > 0). Connectivity only improves with
# repairs, so in every other scenario no state has unmet demand and the penalty factor cannot change any objective
# value: lambda is provably irrelevant there. Verified by tests/test_v2.py (connectivity check, no equilibrium solve).
DISCONNECTING_SCENARIOS = {
    "SiouxFalls": ["TE_SiouxFalls_R14_s900006"],
    "Anaheim": ["TE_Anaheim_C20_s900003", "TE_Anaheim_R20_s900002", "TE_Anaheim_R40_s900004",
                "TE_Anaheim_R40_s900006"],
    "ChicagoSketch": ["TE_ChicagoSketch_R20_s900000"],
}
SA_TUNING = [("T0=0.01", dict(T0=0.01)), ("T0=0.2", dict(T0=0.2)), ("cycle_moves=500", dict(cycle_moves=500)),
             ("cycle_moves=8000", dict(cycle_moves=8000))]
R5_METHODS = ["ga_gnn_adaptive", "ga_gnn_adaptive_gs", "ga_gnn_fixed", "ga_tree_fixed", "ga_exact_p10", "sa_exact",
              "greedy_ratio_sa"]
# Regression anchors: v1 E1 configurations re-run with the v2 code. They must reproduce the v1 schedule, number of
# exact states and generations exactly (and the loss to the solver precision): evidence that merging the v1 runs
# with the v2 runs is valid. (network, scenario, K, method, seed)
R0_ANCHORS = [
    ("SiouxFalls", "TE_SiouxFalls_R10_s900000", 2, "ga_exact", 0),
    ("SiouxFalls", "TE_SiouxFalls_R10_s900000", 2, "ga_gnn_adaptive", 0),
    ("SiouxFalls", "TE_SiouxFalls_R10_s900000", 2, "sa_exact", 0),
    ("SiouxFalls", "TE_SiouxFalls_R10_s900000", 2, "greedy_ratio", 0),
    ("SiouxFalls", "TE_SiouxFalls_R10_s900000", 3, "ga_gnn_adaptive", 5),
    ("SiouxFalls", "TE_SiouxFalls_R10_s900000", 4, "ga_tree_fixed", 2),
    ("SiouxFalls", "TE_SiouxFalls_R14_s900006", 2, "ga_gnn_adaptive", 1),
    ("Anaheim", "TE_Anaheim_R40_s900004", 2, "ga_exact", 0),
    ("Anaheim", "TE_Anaheim_R40_s900004", 2, "ga_gnn_adaptive", 0),
    ("Anaheim", "TE_Anaheim_C20_s900001", 4, "ga_gnn_fixed_noft", 1),
    ("Anaheim", "TE_Anaheim_C20_s900001", 4, "greedy_ratio", 0),
    ("Anaheim", "TE_Anaheim_R20_s900002", 1, "sa_exact", 3),
    ("ChicagoSketch", "TE_ChicagoSketch_R20_s900000", 2, "ga_exact", 0),
    ("ChicagoSketch", "TE_ChicagoSketch_R20_s900000", 2, "ga_gnn_adaptive", 0),
]
REVISION_EXPERIMENTS = ["R0_regression", "R1_baselines", "R2_lambda", "R3_sa_tuning", "R3_control_signal",
                        "R5_wallclock_exclusive"]
EXCLUSIVE_EXPERIMENTS = {"R5_wallclock_exclusive", "E4_wallclock"}   # timed runs: own empty cache, exclusive nodes


def build_revision_plan(profile: str, scenarios_by_net: dict, lambda_search=None) -> list:
    """The v2 runs. profile: "revision" (full design) or "revision_smoke" (a few runs of every new component)."""
    from .config import LAMBDA_SEARCH
    lam = tuple(lambda_search or LAMBDA_SEARCH)
    jobs = []
    n_by = {s.scenario_id: s.n for scs in scenarios_by_net.values() for s in scs}
    ids = {net: [s.scenario_id for s in scs] for net, scs in scenarios_by_net.items()}
    by_n = {net: {} for net in scenarios_by_net}
    for net, scs in scenarios_by_net.items():
        for s in scs:
            by_n[net].setdefault(s.n, []).append(s.scenario_id)
    nets = [n for n in ("SiouxFalls", "Anaheim", "ChicagoSketch") if n in ids]
    if profile == "revision_smoke":
        if "SiouxFalls" not in ids:
            return jobs
        sid = by_n["SiouxFalls"][10][0]
        jobs += _jobs("R1_baselines", "SiouxFalls", [sid], [2], R1_STOCHASTIC + R1_DETERMINISTIC, [0], n_by)
        jobs += _jobs("R3_control_signal", "SiouxFalls", [sid], [2], ["ga_gnn_adaptive_novel"], [0], n_by)
        jobs += _jobs("R3_sa_tuning", "SiouxFalls", [sid], [2], ["sa_exact"], [0], n_by,
                      extra=dict(variant="T0=0.01", sa_over=dict(T0=0.01)))
        dis = DISCONNECTING_SCENARIOS["SiouxFalls"][0]
        if dis in n_by:
            jobs += _jobs("R2_lambda", "SiouxFalls", [dis], [2], ["ga_gnn_adaptive", "greedy_ratio", "mip_wct_ue"],
                          [0], n_by, extra=dict(variant=f"kappa={lam[0]:g}", penalty_factor=float(lam[0])))
        jobs += _jobs("R5_wallclock_exclusive", "SiouxFalls", [by_n["SiouxFalls"][14][0]], [2],
                      ["ga_gnn_adaptive", "ga_exact_p10"], [0], n_by, budget=None, extra=dict(max_seconds=20.0))
        net, sid0, K, m, s = R0_ANCHORS[0]
        jobs.append(dict(experiment="R0_regression", network=net, scenario_id=sid0, method=m, K=K, seed=s,
                         budget=BUDGET[(net, n_by[sid0])]))
        return jobs
    if profile != "revision":
        raise ValueError(profile)
    seeds = {"SiouxFalls": list(range(30)), "Anaheim": list(range(20)), "ChicagoSketch": list(range(10))}
    Ks = {"SiouxFalls": [1, 2, 3, 4], "Anaheim": [1, 2, 3, 4], "ChicagoSketch": [2, 4]}
    # R0: regression anchors (v2 code must reproduce v1 runs)
    for net, sid, K, m, s in R0_ANCHORS:
        if sid in n_by:
            jobs.append(dict(experiment="R0_regression", network=net, scenario_id=sid, method=m, K=K, seed=s,
                             budget=BUDGET[(net, n_by[sid])]))
    # R1: stronger / fairer baselines and the alternative modelling approaches on every E1 instance, with the E1
    # seeds (common random numbers with the v1 methods) and budgets
    for net in nets:
        jobs += _jobs("R1_baselines", net, ids[net], Ks[net], R1_STOCHASTIC + R1_DETERMINISTIC, seeds[net], n_by)
    # R2: lambda sensitivity of the search, on the scenarios where lambda matters (the default 50 comes from E1/R1)
    r2_seeds = {"SiouxFalls": list(range(20)), "Anaheim": list(range(10)), "ChicagoSketch": list(range(10))}
    for net in nets:
        for sid in DISCONNECTING_SCENARIOS[net]:
            if sid not in n_by:
                continue
            for pf in lam:
                jobs += _jobs("R2_lambda", net, [sid], [2], R2_STOCHASTIC + R2_DETERMINISTIC, r2_seeds[net], n_by,
                              extra=dict(variant=f"kappa={pf:g}", penalty_factor=float(pf)))
    # R3a: SA tuning (one factor at a time; the default is the v1 E1 run on the same instances and seeds)
    for net, n_ in (("SiouxFalls", 14), ("Anaheim", 40)):
        if net in by_n and n_ in by_n[net]:
            for label, over in SA_TUNING:
                jobs += _jobs("R3_sa_tuning", net, by_n[net][n_][:2], [2], ["sa_exact"], list(range(10)), n_by,
                              extra=dict(variant=label, sa_over=over))
    # R3b: control signal on non-archived candidates, on the E2 instances and seeds
    for net, n_, sd in (("SiouxFalls", 14, list(range(30))), ("Anaheim", 40, list(range(20)))):
        if net in by_n and n_ in by_n[net]:
            jobs += _jobs("R3_control_signal", net, by_n[net][n_], [2], ["ga_gnn_adaptive_novel"], sd, n_by)
    # R5: equal wall-clock replication on exclusive nodes, all three networks, with the XGBoost GA, the tuned exact GA,
    # the greedy-seeded variant and greedy + SA (v1 E4 ran on shared nodes without them); greedy ratio once per
    # instance (its time is recorded; it is not time-limited)
    r5 = {"SiouxFalls": (by_n.get("SiouxFalls", {}).get(14, []), list(range(20))),
          "Anaheim": (by_n.get("Anaheim", {}).get(40, []), list(range(10))),
          "ChicagoSketch": (ids.get("ChicagoSketch", []), list(range(10)))}
    for net in nets:
        sids, sd = r5[net]
        for sid in sids:
            jobs += _jobs("R5_wallclock_exclusive", net, [sid], [2], R5_METHODS, sd, n_by, budget=None,
                          extra=dict(max_seconds=TIME_LIMIT[(net, n_by[sid])]))
            jobs += _jobs("R5_wallclock_exclusive", net, [sid], [2], ["greedy_ratio"], [0], n_by, budget=None)
    return jobs


def build_plan(profile: str, scenarios_by_net: dict) -> list:
    """scenarios_by_net: {network: [DamageScenario, ...]} (the test scenarios). Networks that are absent are
    skipped."""
    if profile in ("revision", "revision_smoke"):
        return build_revision_plan(profile, scenarios_by_net)
    jobs = []
    n_by = {s.scenario_id: s.n for scs in scenarios_by_net.values() for s in scs}
    ids = {net: [s.scenario_id for s in scs] for net, scs in scenarios_by_net.items()}
    by_n = {net: {} for net in scenarios_by_net}
    for net, scs in scenarios_by_net.items():
        for s in scs:
            by_n[net].setdefault(s.n, []).append(s.scenario_id)
    sf = "SiouxFalls" in ids
    an = "Anaheim" in ids
    ch = "ChicagoSketch" in ids

    if profile == "smoke":
        if not sf:
            return jobs
        sid = by_n["SiouxFalls"][10][0]
        jobs += _jobs("smoke", "SiouxFalls", [sid], [2], ["rule_flow_ratio", "greedy_dtstt", "sa_exact", "ga_exact",
                                                          "ga_gnn_surrogate_only", "ga_gnn_adaptive",
                                                          "ga_tree_fixed"], [0, 1], n_by)
        return jobs
    if profile not in ("core", "full"):
        raise ValueError(profile)

    core = profile == "core"
    # core: seed counts sized to one 6-core laptop (about a day of computing); full: the idea's 20-30 seeds
    seeds_sf = list(range(10 if core else 30))
    seeds_an = list(range(3 if core else 20))
    seeds_ch = list(range(3 if core else 10))
    K_sf = [1, 2, 4] if core else [1, 2, 3, 4]
    K_an = [2, 4] if core else [1, 2, 3, 4]
    # E1 main comparison at equal exact-solve budgets
    if sf:
        jobs += _jobs("E1_main", "SiouxFalls", ids["SiouxFalls"], K_sf, MAIN, seeds_sf, n_by)
    if an:
        jobs += _jobs("E1_main", "Anaheim", ids["Anaheim"], K_an, MAIN, seeds_an, n_by)
        if core:
            # compute limit of the laptop run: on Anaheim the fixed-surrogate GA ran 50 generations (150 elsewhere).
            # The full (HPC) profile uses the default 150 generations on every network.
            for j in jobs:
                if j["network"] == "Anaheim" and j["method"] == "ga_gnn_surrogate_only":
                    j["ctrl_over"] = dict(surrogate_generations=50)
    if ch:
        ch_ids = by_n["ChicagoSketch"].get(20, []) if core else ids["ChicagoSketch"]
        ch_methods = (["rule_flow_ratio", "rule_betweenness", "ga_exact", "ga_gnn_surrogate_only", "ga_gnn_adaptive"]
                      if core else MAIN)
        jobs += _jobs("E1_main", "ChicagoSketch", ch_ids, [2] if core else [2, 4], ch_methods, seeds_ch, n_by)
    # E2 ablations
    if sf:
        jobs += _jobs("E2_ablation", "SiouxFalls", by_n["SiouxFalls"][14], [2], ABLATION, seeds_sf, n_by)
    if an:
        jobs += _jobs("E2_ablation", "Anaheim", by_n["Anaheim"][40][:2] if core else by_n["Anaheim"][40], [2],
                      ABLATION, seeds_an, n_by)
    # E3 parameter study and fixed-rho sweep (Sioux Falls, n = 14, two scenarios)
    if sf:
        p_ids = by_n["SiouxFalls"][14][:2]
        p_seeds = list(range(5 if core else 20))
        for label, over in PARAM_STUDY:
            jobs += _jobs("E3_params", "SiouxFalls", p_ids, [2], ["ga_gnn_adaptive"], p_seeds, n_by,
                          extra=dict(variant=label, **over))
        for label, over in EXACT_PARAM_STUDY:
            jobs += _jobs("E3_params", "SiouxFalls", p_ids, [2], ["ga_exact"], p_seeds, n_by,
                          extra=dict(variant=label, **over))
        for r in RHO_SWEEP:
            jobs += _jobs("E3_params", "SiouxFalls", p_ids, [2], ["ga_gnn_fixed"], p_seeds, n_by,
                          extra=dict(variant=f"rho_fixed={r}", ctrl_over=dict(rho_fixed=r)))
        jobs += _jobs("E3_params", "SiouxFalls", p_ids, [2], ["ga_gnn_adaptive", "ga_gnn_fixed", "ga_exact"], p_seeds,
                      n_by, extra=dict(variant="default"))
    # E4 equal wall-clock: exact GA vs fixed vs adaptive control under the same time limit (no solve budget)
    e4_methods = ["ga_exact", "sa_exact", "ga_gnn_fixed", "ga_gnn_adaptive"]
    if sf:
        for sid in by_n["SiouxFalls"][14]:
            jobs += _jobs("E4_wallclock", "SiouxFalls", [sid], [2], e4_methods, list(range(10 if core else 20)), n_by,
                          budget=None, extra=dict(max_seconds=TIME_LIMIT[("SiouxFalls", 14)]))
    if an:
        for sid in by_n["Anaheim"][40][:2] if core else by_n["Anaheim"][40]:
            jobs += _jobs("E4_wallclock", "Anaheim", [sid], [2], e4_methods, list(range(3 if core else 10)), n_by,
                          budget=None, extra=dict(max_seconds=TIME_LIMIT[("Anaheim", 40)]))
    if ch and not core:
        for sid in ids["ChicagoSketch"]:
            jobs += _jobs("E4_wallclock", "ChicagoSketch", [sid], [2], e4_methods, seeds_ch, n_by, budget=None,
                          extra=dict(max_seconds=TIME_LIMIT[("ChicagoSketch", n_by[sid])]))
    # E5 long exact-evaluation reference runs (best-known schedules where no certified optimum exists)
    ref_seeds = [100, 101, 102]
    if sf:
        jobs += _jobs("E5_reference", "SiouxFalls", by_n["SiouxFalls"][14], K_sf, ["ga_exact"], ref_seeds, n_by,
                      budget_mult=4.0)
    if an:
        jobs += _jobs("E5_reference", "Anaheim", ids["Anaheim"], K_an, ["ga_exact"], ref_seeds[:1] if core
                      else ref_seeds, n_by, budget_mult=3.0)
    if ch and not core:
        jobs += _jobs("E5_reference", "ChicagoSketch", ids["ChicagoSketch"], [2, 4], ["ga_exact"], ref_seeds[:2], n_by,
                      budget_mult=2.0)
    return jobs
