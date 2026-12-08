import copy
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from .model import BuildModel
from .recourse import CalcS2CostOptForS1_MKP, MKP_FAST_MIP_GAP, MKP_FAST_TIME_LIMIT


def CalcOppCost(data, threads, time_limit, mip_gap):
    logging.info("Starting the opportunity cost calculations")
    solvedModelScenario = {}
    logging.info("Solving single-scenario models")
    # Step 1: First solve the optimization problem for each single scenario and store in solvedModelScenario

    def solve_single_scenario(sid):
        dcopy = copy.deepcopy(data)
        print(f" Solving scenario {sid}")
        dcopy.updateToScenario(sid)
        model = BuildModel(dcopy)
        model.setParam("TimeLimit", time_limit)
        model.setParam("MIPGap", mip_gap)
        model.setParam("Threads", 1)
        model.optimize()
        if not model.SolCount:
            raise RuntimeError(f"No feasible tactical plan for scenario {sid}")
        return sid, model

    futures = []
    with ThreadPoolExecutor(max_workers=threads) as ex:
        for s in data.Scenarios:
            futures.append(ex.submit(solve_single_scenario, s))
        for fut in as_completed(futures):
            sid, model = fut.result()
            solvedModelScenario[sid] = model

    # Step 2: Calculate the S1, S2 opportunity cost
    mainSolveT = 0
    MKPSolveT = 0
    HSolveT, HSolveGap = 0, 0
    counter = 0
    delta = {}
    for s in data.Scenarios:
        delta[(s, s)] = 0

    logging.info(f"Computing opportunity costs using {threads} threads")

    def worker(s1, s2):
        dcopy = copy.deepcopy(data)
        dcopy.updateToScenario(s2)
        s2CostOptForS2 = round(solvedModelScenario[s2].ObjVal)
        startT = time.time()
        # Distance matrix: n^2 MKP solves feeding a clustering heuristic, not a
        # reported recourse value. Keep the fast settings.
        s2S1FirstStage, s2S1SecondStage = CalcS2CostOptForS1_MKP(
            dcopy, solvedModelScenario[s1], singleThread=True,
            mip_gap=MKP_FAST_MIP_GAP, time_limit=MKP_FAST_TIME_LIMIT
        )
        s2CostOptForS1 = s2S1FirstStage + s2S1SecondStage
        dt = time.time() - startT
        if s2CostOptForS2 < s2CostOptForS1 - 1e-3:
            logging.warning(
                f"Error in objective calculation: Model from s={s1}, Data from s={s2}"
            )
            val = 0
        else:
            val = s2CostOptForS2 - s2CostOptForS1
        return s1, s2, val, dt

    futures = []
    with ThreadPoolExecutor(max_workers=threads) as ex:
        for s1 in data.Scenarios:
            for s2 in data.Scenarios:
                if s1 == s2:
                    continue
                futures.append(ex.submit(worker, s1, s2))
        for fut in as_completed(futures):
            s1, s2, val, dt = fut.result()
            MKPSolveT += dt
            delta[(s1, s2)] = val

    # Make distances symmetry
    dis = np.zeros((data.n_scenarios, data.n_scenarios))
    for s1, s2 in delta:
        dis[s1-1, s2-1] = delta[s1, s2] + delta[s2, s1]
        dis[s2-1, s1-1] = dis[s1-1, s2-1]

    dis = np.array(dis)
    return dis


def distance_matrix(data, instance_path, settings, cache_path=None):
    """Reuse a matrix only for the same input, algorithm version, and settings."""
    import hashlib
    import json
    import tempfile
    from pathlib import Path

    if cache_path is not None:
        cache_path = Path(cache_path)
        digest = hashlib.sha256()
        with open(instance_path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        key = json.dumps([1, digest.hexdigest(), list(data.S), settings], sort_keys=True)
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as saved:
                if saved["key"].item() != key:
                    raise ValueError("Cached distances belong to another instance or configuration")
                matrix = saved["distances"]
            if matrix.shape != (len(data.S), len(data.S)) or not np.isfinite(matrix).all():
                raise ValueError("Invalid cached distance matrix")
            return matrix
    matrix = CalcOppCost(data, settings["workers"], settings["time_limit"], settings["mip_gap"])
    if cache_path is not None:
        with tempfile.NamedTemporaryFile(dir=cache_path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, key=key, distances=matrix)
            temporary.replace(cache_path)
        finally:
            temporary.unlink(missing_ok=True)
    return matrix
