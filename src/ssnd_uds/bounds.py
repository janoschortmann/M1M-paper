from gurobipy import GRB, GurobiError

from .model import BuildModel, extract_first_stage_solution
from .recourse import CalcS2CostOptForS1_MKP, MKP_FAST_MIP_GAP, MKP_FAST_TIME_LIMIT


def Medoid_LB(data, clusters, threads=6):
    """
    Compute the Medoid lower bound using scenario decomposition. The first stage
    is solved on the medoid scenarios. Then, for each original scenario, the
    second-stage problem is solved as an independent multi-dimensional knapsack
    (MKP) with the first-stage decisions fixed. The final bound is the
    probability-weighted sum of these per-scenario objectives.
    """
    print("Starting Mediod Bound Calculation (decomposed)")
    from gurobipy import GRB

    original_S = [s for s in data.Scenarios]
    total_p= sum([data.Scenarios[s].p for s in original_S])
    original_p = {s: data.Scenarios[s].p / total_p for s in original_S}

    medoid_scenarios = [cluster.center for cluster in clusters.values()]
    print("Using medoid scenarios:", medoid_scenarios)

    # ---- Stage 1: solve on medoid scenarios ----
    data.updateToScenario(medoid_scenarios)
    model_medoid = BuildModel(data)
    model_medoid.setParam("Threads", threads)
    model_medoid.optimize()
    if model_medoid.Status != GRB.OPTIMAL:
        print("Warning: first-stage model did not reach optimality.")
    print("First-stage model objective (medoid scenarios):", model_medoid.ObjVal)

    # first_stage_cost is part of CalcS2CostOptForS1_MKP output.
    # it will be multiplied by scenario probability below
    lb = 0.0
    firstStageCost = 0.0
    for s in original_S:
        # ---- Stage 2: fix first-stage vars and solve MKP per scenario ----
        data.updateToScenario(s)
        # firstStageCost,scen_obj = CalcS2CostOptForS1_reopt_efficient(data, model_medoid)
        # A suboptimal MKP incumbent still yields a VALID lower bound here (this
        # is a maximization model), so the fast settings are safe. They only make
        # the bound weaker, never wrong.
        firstStageCost, scen_obj = CalcS2CostOptForS1_MKP(
            data, model_medoid,
            mip_gap=MKP_FAST_MIP_GAP, time_limit=MKP_FAST_TIME_LIMIT
        )
        # scen_obj includes first_stage_cost, so multiply entire value by p_s
        lb += original_p[s] * scen_obj

    lb += firstStageCost

    # restore original scenario set
    data.updateToScenario(original_S)

    print("Medoid LB value:", lb)
    return lb


def ClusterBounds(data, clusters, noUB=False, threads=6, return_details=False,
                  mip_gap=0.001, time_limit=800):
    """
    Cluster bounds for the (maximization) SSND-UDS model, using per-scenario MKP
    reoptimization. Valid for any genuine partition of the scenario set, so
    `clusters` may be the PAM partition or the inverse partition.

    Upper bound. Each cluster j is solved with probabilities normalized inside the
    cluster, and UB = sum_j P_j * ObjBound_j, where ObjBound_j is Gurobi's dual
    bound and P_j the cluster's probability mass. The incumbent ObjVal_j is NOT
    used for this: it lies below the cluster optimum whenever the solve stops at a
    nonzero gap or at the time limit, and a weighted sum of incumbents is then not
    guaranteed to bound the original optimum from above. Results produced before
    this change aggregated ObjVal; that number is still reported as
    `ub_incumbent` in the details for comparison.

    Lower bound. The incumbent first-stage plan of each cluster is evaluated over
    ALL scenarios (first-stage value once, plus the probability-weighted recourse
    values), and LB = max over clusters. Every evaluated plan is feasible, so each
    value is a lower bound and the maximum is the strongest of them. A cluster
    solve that ends without an incumbent still contributes its ObjBound to the UB
    but supplies no LB candidate.

    Parameters:
        noUB: historical name. When True the full-scenario evaluation (the LB) is
              skipped and lb is None; the UB is still computed.
        return_details: also return per-cluster solver certificates and candidate
              plans.

    Returns:
        (lb, ub)            if return_details is False
        (lb, ub, details)   if return_details is True
        ub is None when some cluster solve produced no finite dual bound.
    """
    print("Starting the Clustering Bounds Calculations (decomposed)")

    original_S = list(data.S)
    # original_p = data.p_s.copy()
    total_p = sum([data.Scenarios[s].p for s in original_S])
    original_p = {s: data.Scenarios[s].p / total_p for s in original_S}

    assigned = sorted(s for cluster in clusters.values() for s in cluster.scenarios)
    if assigned != sorted(original_S):
        raise ValueError("Clusters are not a partition of the scenario set; "
                         "the cluster bounds would not be valid.")

    ub = 0.0
    ub_incumbent = 0.0
    cluster_lbs = {}
    records = []

    try:
        for cluster in clusters.values():
            # Step 1: solve subproblem on cluster scenarios
            data.updateToScenario(list(cluster.scenarios))
            model_cluster = BuildModel(data)
            model_cluster.setParam("OutputFlag", 0)
            model_cluster.setParam("MIPGap", mip_gap)
            model_cluster.setParam("TimeLimit", time_limit)
            model_cluster.setParam("Threads", threads)
            model_cluster.optimize()

            status = model_cluster.Status
            if status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD, GRB.UNBOUNDED):
                raise RuntimeError(
                    f"Cluster {cluster.id} subproblem ended with status {status}; "
                    "no bound can be derived from it."
                )
            if status != GRB.OPTIMAL:
                print(f"Warning: Cluster {cluster.id} subproblem did not reach optimality.")

            cluster_prob = sum(original_p[s] for s in cluster.scenarios)
            has_incumbent = model_cluster.SolCount > 0
            cluster_obj = model_cluster.ObjVal if has_incumbent else None
            try:
                cluster_bound = model_cluster.ObjBound
            except (AttributeError, GurobiError):
                cluster_bound = None
            if cluster_bound is not None and not abs(cluster_bound) < GRB.INFINITY:
                cluster_bound = None

            if cluster_bound is None:
                print(f"Warning: Cluster {cluster.id} has no finite dual bound; "
                      "the certified UB is unavailable.")
                ub = None
            elif ub is not None:
                ub += cluster_bound * cluster_prob

            if cluster_obj is None:
                ub_incumbent = None
            elif ub_incumbent is not None:
                ub_incumbent += cluster_obj * cluster_prob

            record = {
                "cluster_id": cluster.id,
                "n_scenarios": len(cluster.scenarios),
                "probability": cluster_prob,
                "status": status,
                "sol_count": model_cluster.SolCount,
                "obj_val": cluster_obj,
                "obj_bound": cluster_bound,
                # MIPGap is inf when ObjVal == 0; keep the record JSON-safe
                "mip_gap": (model_cluster.MIPGap
                            if has_incumbent and model_cluster.MIPGap < GRB.INFINITY else None),
                "runtime_seconds": model_cluster.Runtime,
                "candidate_value": None,
                "candidate_value_upper": None,
            }
            records.append(record)

            if noUB:
                continue
            if not has_incumbent:
                print(f"Warning: Cluster {cluster.id} has no incumbent; "
                      "it supplies no lower-bound candidate.")
                continue

            if return_details:
                record["first_stage_solution"] = extract_first_stage_solution(model_cluster)

            # Step 2: fix first-stage vars and solve MKP for each scenario
            sub_lb = 0.0
            sub_lb_upper = 0.0
            firstStageCost = 0.0
            for s in original_S:
                data.updateToScenario(s)
                # As in Medoid_LB: a suboptimal incumbent weakens this lower bound
                # but keeps it valid, so the fast settings are safe.
                firstStageCost, scen_obj, scen_bound = CalcS2CostOptForS1_MKP(
                    data, model_cluster,
                    mip_gap=MKP_FAST_MIP_GAP, time_limit=MKP_FAST_TIME_LIMIT,
                    return_bound=True
                )
                sub_lb += original_p[s] * scen_obj
                sub_lb_upper += original_p[s] * scen_bound
            sub_lb += firstStageCost
            sub_lb_upper += firstStageCost
            cluster_lbs[cluster.id] = sub_lb

            # The plan's true expected value lies in [candidate_value,
            # candidate_value_upper]; the width comes from the fast MKP settings.
            record["candidate_value"] = sub_lb
            record["candidate_value_upper"] = sub_lb_upper
    finally:
        data.updateToScenario(original_S)
        # data.p_s = original_p

    best_cluster = max(cluster_lbs, key=cluster_lbs.get) if cluster_lbs else None
    lb = cluster_lbs[best_cluster] if cluster_lbs else None

    print("Cluster upper bound (UB, certified):", ub)
    print("Cluster upper bound (incumbent-based, not certified):", ub_incumbent)
    print("Cluster lower bound (LB):", lb)

    if not return_details:
        return lb, ub

    details = {
        "lb": lb,
        "ub_certified": ub,
        "ub_incumbent": ub_incumbent,
        "best_candidate_cluster": best_cluster,
        "cluster_solver_settings": {
            "MIPGap": mip_gap, "TimeLimit": time_limit, "Threads": threads},
        "mkp_settings": {
            "MIPGap": MKP_FAST_MIP_GAP, "TimeLimit": MKP_FAST_TIME_LIMIT},
        "clusters": records,
    }
    return lb, ub, details
