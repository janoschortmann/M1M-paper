from gurobipy import Model, GRB, quicksum

FIRST_STAGE_PREFIXES = ("r_o", "r_d", "y", "z", "x", "v")


def BuildModel(data):
    """
    Builds the SSND-UDS model in Gurobi
    """
    model = Model("SSND-UDS")
    model.setParam("OutputFlag", 0)
    model.setParam("TimeLimit", 3600)
    # For convenience, define these "full" sets from data
    all_shipments = data.K["C"] + data.K["N"] + data.K["I"]  # All shipments

    shipment_periods = {k: [t for t in range(data.K[k].pickup_t,
                                            data.K[k].latest_delivery_t + 1)]
                        for k in all_shipments}

    # ------------------------------------------------------------------
    # Determine feasible moving and holding arcs for each shipment based
    # on its pickup and latest delivery times.
    # Only arcs that fit entirely within the shipment time window are kept.
    # ------------------------------------------------------------------
    feasible_M = {}
    feasible_H = {}
    for k in all_shipments:
        p_t = data.K[k].pickup_t
        l_t = data.K[k].latest_delivery_t
        feasible_M[k] = [arc for arc, serv in data.A_M.items()
                         if serv.departure_t >= p_t and serv.arrival_t <= l_t]
        feasible_H[k] = [arc for arc, serv in data.A_H.items()
                         if serv.departure_t >= p_t and serv.arrival_t <= l_t]

    # save the scenario indeces in the model object
    model._S = data.S

    # Create decision variables
    # -----------------------------------------------------
    # r^o_{k,t}, r^d_{k,t} : time of pickup/delivery
    r_indeces = [(key, v) for key, val in shipment_periods.items() for v in val]
    r_o = model.addVars(r_indeces, vtype=GRB.BINARY, name="r_o")
    r_d = model.addVars(r_indeces, vtype=GRB.BINARY, name="r_d")

    # y_\sigma : whether non-contract service sigma is selected
    # (Because each service is associated with an ID in data.Sigma.)
    y = model.addVars(data.Sigma["N"], vtype=GRB.BINARY, name="y")

    # z_k : whether shipment k (in N or I) is accepted
    z = model.addVars(data.K["N"] + data.K["I"], vtype=GRB.BINARY, name="z")

    # x_{k,a,b} : shipment k uses moving arc (a,b) within its feasible window
    x = model.addVars(
        [(k, a, b) for k in all_shipments for (a, b) in feasible_M[k]],
        vtype=GRB.BINARY,
        name="x",
    )

    # v_{k,a,b} : shipment k uses holding arc (a,b) within its feasible window
    v_hold = model.addVars(
        [(k, a, b) for k in all_shipments for (a, b) in feasible_H[k]],
        vtype=GRB.BINARY,
        name="v",
    )

    # e_k^s : whether shipment k is satisfied under scenario s
    e = model.addVars(data.K["N"] + data.K["I"], data.S, vtype=GRB.BINARY, name="e")

    # h^s_{k, sigma} : ad-hoc usage for shipment k in scenario s
    h = model.addVars(all_shipments, data.S, vtype=GRB.BINARY, name="h")

    # l^s_k : whether the "tactical itinerary" is used for shipment k in scenario s
    l = model.addVars(all_shipments, data.S, vtype=GRB.BINARY, name="l")

    # Objective Function (Equation (1))
    # -----------------------------------------------------
    model.setObjective(
        # First-stage: quicksum of revenues for contract shipments minus
        # fixed cost of non-contract services
        quicksum(data.K[k].revenue for k in data.K["C"])
        -
        quicksum(data.Sigma[sigma_id].fixed_cost * y[sigma_id]
            for sigma_id in data.Sigma["N"])
        +
        # Second-stage: scenario-based expected profit
        quicksum(
            data.p_s[s] * (
                # revenue for shipments in N or I that are "satisfied"

                # @TODO  should we include the volume in the revenue term: sum(data.K[k].volume[s] * data.K[k].revenue * e[k, s])

                    quicksum(data.K[k].revenue * e[k, s] for k in data.K["N"] + data.K["I"])
                    # minus penalties and usage costs ...
                    - quicksum(data.K[k].pickup_penalty[t] * r_o[k, t] * l[k, s]
                          for k in all_shipments for t in shipment_periods[k])
                    - quicksum(data.K[k].delivery_penalty[t] * r_d[k, t] * l[k, s]
                          for k in all_shipments for t in shipment_periods[k])
                    - quicksum(
                        data.A_M[a, b].unit_cost * data.K[k].volume[s] * x[k, a, b] * l[k, s]
                        for k in all_shipments
                        for (a, b) in feasible_M[k]
                    )
                    - quicksum(
                        data.A_H[a, b].unit_cost * data.K[k].volume[s] * v_hold[k, a, b] * l[k, s]
                        for k in all_shipments
                        for (a, b) in feasible_H[k]
                    )

                    - quicksum(data.K[k].failure_penalty * (1 - e[k, s]) * z[k]
                          for k in data.K["N"] + data.K["I"])
                    - quicksum(data.Sigma_A[k].unit_cost * data.K[k].volume[s] * h[k, s]
                          for k in all_shipments)
            )
            for s in data.S
        ),
        GRB.MAXIMIZE
    )

    # Constraints
    # (2) Pickup constraint for contract shipments
    #    sum_{t in T(o_k)} r^o_{k,t} = 1,  k in K^C
    model.addConstrs((r_o.sum(k, '*') == 1 for k in data.K["C"]), name="pickup_C")  # eq. (2)

    # (3) Delivery constraint for contract shipments
    #    sum_{t in T(d_k)} r^d_{k,t} = 1,  k in K^C
    model.addConstrs(
        (
            r_d.sum(k, '*') == 1
            for k in data.K["C"]
        ),
        name="delivery_C"  # eq. (3)
    )

    # (4) Pickup constraint for N or I shipments
    #    sum_{t in T(o_k)} r^o_{k,t} = z_k,  k in K^N union K^I
    model.addConstrs(
        (
            r_o.sum(k, '*') == z[k]
            for k in data.K["N"] + data.K["I"]
        ),
        name="pickup_NI"  # eq. (4)
    )

    # (5) Delivery constraint for N or I shipments
    #    sum_{t in T(d_k)} r^d_{k,t} = z_k,  k in K^N union K^I
    model.addConstrs(
        (
            r_d.sum(k, '*') == z[k]
            for k in data.K["N"] + data.K["I"]
        ),
        name="delivery_NI"  # eq. (5)
    )
    # (6) Flow at origin node (o_k, t):
    # r^o_{k,t} + v_{k,((o_k,t-1),(o_k,t))} =
    #    sum_{a in A^- (o_k,t)} x_{k,a} + v_{k,((o_k,t),(o_k,t+1))}
    for k in all_shipments:
        for t in shipment_periods[k]:
            origin = data.K[k].origin
            if 1 < t < data.n_periods:
                model.addLConstr(
                    (
                        r_o[k, t]
                        + v_hold.get((k, (origin, t - 1), (origin, t)), 0)
                        ==
                        quicksum(x[k, a, b] for (a, b) in feasible_M[k] if a == (origin, t))
                        + v_hold.get((k, (origin, t), (origin, t + 1)), 0)

                    ),
                    name=f"flow_origin_{k}_{t}"
                )  # eq. (6)

            elif t == 1:
                model.addLConstr(
                    (
                        r_o[k, t]
                        ==
                        quicksum(x[k, a, b] for (a, b) in feasible_M[k] if a == (origin, t))
                        + v_hold.get((k, (origin, t), (origin, t + 1)), 0)
                    ),
                    name=f"flow_origin_{k}_{t}"
                )

            elif t == data.n_periods:
                model.addLConstr(
                    (
                        r_o[k, t]
                        + v_hold.get((k, (origin, t - 1), (origin, t)), 0)
                        ==
                        quicksum(x[k, a, b] for (a, b) in feasible_M[k] if a == (origin, t))
                    ),
                    name=f"flow_origin_{k}_{t}"
                )


    # (7) Flow at destination node (d_k, t):
    # r^d_{k,t} + sum_{a in A^+ (d_k,t)} x_{k,a} + v_{k,((d_k,t),(d_k,t+1))} =
    #    v_{k,((d_k,t-1),(d_k,t))}.
    #
    # => A^+ (d_k,t) => arcs that start at (d_k,t) => a[0] == (d_k,t) # eq. (7)

    for k in all_shipments:
        for t in range(data.K[k].pickup_t, data.K[k].latest_delivery_t + 1):
            dest = data.K[k].destination
            if 1 < t < data.n_periods:
                model.addLConstr(
                    (
                        r_d[k, t]
                        + v_hold.get((k, (dest, t), (dest, t + 1)), 0)
                        ==
                        quicksum(x[k, a, b] for (a, b) in feasible_M[k] if b == (dest, t))
                        + v_hold.get((k, (dest, t - 1), (dest, t)), 0)
                    ),
                    name=f"flow_destination_{k}_{t}"
                )

            elif t == 1:
                model.addLConstr(
                    (
                        r_d[k, t]
                        + v_hold.get((k, (dest, t), (dest, t + 1)), 0)
                        ==
                        quicksum(x[k, a, b] for (a, b) in feasible_M[k] if b == (dest, t))
                    ),
                    name=f"flow_destination_{k}_{t}"
                )

            elif t == data.n_periods:
                model.addLConstr(
                    (
                        r_d[k, t]
                        ==
                        quicksum(x[k, a, b] for (a, b) in feasible_M[k] if b == (dest, t))
                        + v_hold.get((k, (dest, t - 1), (dest, t)), 0)
                    ),
                    name=f"flow_destination_{k}_{t}"
                )

    # (8) Flow conservation at intermediate nodes: (eta,t)
    #  sum_{a in A^+(\eta,t)} x_{k,a} + v_{k,((\eta,t-1),(\eta,t))} =
    #    sum_{a in A^-(\eta,t)} x_{k,a} + v_{k,((\eta,t),(\eta,t+1))}
    #
    # => A^+(\eta,t): arcs that start at (eta,t) => a[0] == (eta,t)
    # => A^-(\eta,t): arcs that end at   (eta,t) => a[1] == (eta,t)
    for k in all_shipments:
        for t in data.T:
            org = data.K[k].origin
            des = data.K[k].destination
            if 1 < t < data.n_periods:
                model.addConstrs(
                    (
                        quicksum(x[k, a, b] for (a, b) in feasible_M[k] if b == (eta, t))
                        + v_hold.get((k, (eta, t - 1), (eta, t)), 0)
                        ==
                        quicksum(x[k, a, b] for (a, b) in feasible_M[k] if a == (eta, t))
                        + v_hold.get((k, (eta, t), (eta, t + 1)), 0)
                        for eta in data.N_PH if eta != org and eta != des
                    ),
                    name=f"flow_intermediate_{k}_{t}"
                )  # eq. (8)
            elif t == 1:
                model.addConstrs(
                    (
                        quicksum(x[k, a, b] for (a, b) in feasible_M[k] if b == (eta, t))
                        ==
                        quicksum(x[k, a, b] for (a, b) in feasible_M[k] if a == (eta, t))
                        + v_hold.get((k, (eta, t), (eta, t + 1)), 0)
                        for eta in data.N_PH if eta != org and eta != des
                    ),
                    name=f"flow_intermediate_{k}_{t}"
                )
            elif t == data.n_periods:
                model.addConstrs(
                    (
                        quicksum(x[k, a, b] for (a, b) in feasible_M[k] if b == (eta, t))
                        + v_hold.get((k, (eta, t - 1), (eta, t)), 0)
                        ==
                        quicksum(x[k, a, b] for (a, b) in feasible_M[k] if a == (eta, t))
                        for eta in data.N_PH if eta != org and eta != des
                    ),
                    name=f"flow_intermediate_{k}_{t}"
                )
    # (16) For contract shipments, exactly one choice: ad-hoc or itinerary
    # h_k^s + l_k^s = 1,  k in K^C
    model.addConstrs(
        (
            h[k, s] + l[k, s] == 1
            for k in data.K["C"]
            for s in data.S
        ), name="adhoc_satisfaction_C")  # eq. (16)

    # (17) For N or I shipments: h_k^s + l_k^s = e_k^s
    model.addConstrs(
        (
            h[k, s] + l[k, s] == e[k, s]
            for k in data.K["N"] + data.K["I"]
            for s in data.S
        ), name="adhoc_satisfaction_NI")  # eq. (17)

    # (18) e_k^s <= z_k,  k in K^N union K^I
    model.addConstrs(
        (
            e[k, s] <= z[k]
            for k in data.K["N"] + data.K["I"]
            for s in data.S
        ),
        name="e_constraint"  # eq. (18)
    )

    # (19) Capacity constraints for moving arcs
    # sum_{k} w_k^s x_{k,a} l_k^s <= u_a^s * y_a

    for (a, b), serv in data.A_M.items():
        ship_on_arc = [k for k in all_shipments if (a, b) in feasible_M[k]]
        if not ship_on_arc:
            continue
        if serv.carrier_type == "non-contract":
            model.addConstrs(
                (
                    quicksum(x[k, a, b] * l[k, s] * data.K[k].volume[s] for k in ship_on_arc)
                    <= serv.capacity[s] * y[serv.id]
                    for s in data.S
                ),
                name="capacity_M"
            )
        if serv.carrier_type == "contract":
            model.addConstrs(
                (
                    quicksum(x[k, a, b] * l[k, s] * data.K[k].volume[s] for k in ship_on_arc)
                    <= serv.capacity[s]
                    for s in data.S
                ),
                name="capacity_M"
            )

    # (20) Capacity constraints for holding arcs
    # sum_{k} w_k^s v_{k,a} l_k^s <= u_a^s * y_a
    for (a, b), serv in data.A_H.items():
        ship_on_arc = [k for k in all_shipments if (a, b) in feasible_H[k]]
        if not ship_on_arc:
            continue
        if serv.carrier_type == "non-contract":
            model.addConstrs(
                (
                    quicksum(v_hold[k, a, b] * l[k, s] * data.K[k].volume[s] for k in ship_on_arc)
                    <= serv.capacity[s] * y[serv.id]
                    for s in data.S
                ),
                name="capacity_H"
            )
        if serv.carrier_type == "contract":
            model.addConstrs(
                (
                    quicksum(v_hold[k, a, b] * l[k, s] * data.K[k].volume[s] for k in ship_on_arc)
                    <= serv.capacity[s]
                    for s in data.S
                ),
                name="capacity_H"
            )
    model.update()
    # print(f"Main Model Building Done! | Time = {time.time() - st}")
    return model


def extract_first_stage_solution(model, tol=1e-6):
    """Sparse {var_name: value} of the first-stage variables of a solved model."""
    solution = {}
    for var in model.getVars():
        name = var.VarName
        if any(name.startswith(prefix + "[") for prefix in FIRST_STAGE_PREFIXES):
            if abs(var.X) > tol:
                solution[name] = var.X
    return solution


def solve_direct(data, time_limit, mip_gap, threads):
    """Solve the extensive form and report primal and dual information."""
    with BuildModel(data) as model:
        model.Params.TimeLimit = time_limit
        model.Params.MIPGap = mip_gap
        model.Params.Threads = threads
        model.optimize()
        bound = model.ObjBound if abs(model.ObjBound) < GRB.INFINITY else None
        gap = model.MIPGap if model.SolCount and model.MIPGap < GRB.INFINITY else None
        return dict(status=model.Status, objective=model.ObjVal if model.SolCount else None,
                    upper_bound=bound, relative_gap=gap, runtime_seconds=model.Runtime,
                    first_stage=extract_first_stage_solution(model) if model.SolCount else None)
