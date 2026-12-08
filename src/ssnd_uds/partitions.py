import random
from collections import defaultdict

from pyclustering.cluster.kmedoids import kmedoids


class Cluster:

    def __init__(self, id: int):
        self.id = id
        self.scenarios = []
        self.center = 0
        self.p = 0

    def AddScenario(self, s):
        self.scenarios.append(s)

    def SetCenter(self, c):
        self.center = c

    def SetProbability(self, S):
        self.p = 0
        for s in self.scenarios:
            self.p += S[s].p


def CreateClusters(data, dis, n_clusters=None):

    if not n_clusters:
        n_clusters = int(data.n_scenarios / 10) + 1

    # initialize medoids deterministically for reproducibility
    initial_medoids = random.Random(0).sample(range(data.n_scenarios), n_clusters)

    # pyclustering expects a plain Python list as the distance matrix
    distances = dis.tolist()
    try:
        kmed = kmedoids(distances, initial_medoids, data_type="distance_matrix")
    except OSError:
        # The bundled native library is unavailable on some architectures.
        kmed = kmedoids(distances, initial_medoids, data_type="distance_matrix", ccore=False)
    print("---- Start Clustering Algorithm (pyclustering) -----")
    kmed.process()

    cluster_list = kmed.get_clusters()
    if len(cluster_list) != n_clusters:
        raise ValueError(
            f"PAM returned {len(cluster_list)} nonempty clusters for requested "
            f"kappa={n_clusters}. Check for tied scenario distances or use a smaller kappa."
        )

    clusters = defaultdict(list)

    for i, a in enumerate(kmed.get_medoids()):
        clu = Cluster(i)
        clu.SetCenter(a + 1)
        clusters[i] = clu

    for cluster_id, scen_list in enumerate(cluster_list):
        for s_idx in scen_list:
            clusters[cluster_id].AddScenario(s_idx + 1)

    for c_id, clu in clusters.items():
        clu.SetProbability(data.Scenarios)

    # Print each cluster on a separate line: "cluster_id scenarioID1 scenarioID2 ..."
    print("---- Clustering Summary (pyclustering) ----")
    for cluster_id in sorted(clusters.keys()):
        scenario_list = " ".join(str(s) for s in clusters[cluster_id].scenarios)
        print(f"Clu {cluster_id} : {scenario_list}")

    return clusters


def clusters_from_dict(data, cluster_dict, medoids=None):
    """
    Rebuild Cluster objects from {cluster_id: [scenario_id, ...]}, e.g. from a
    saved clustering_k<k>.json. `medoids` is {cluster_id: scenario_id}; bins of an
    inverse partition have no medoid and keep center = 0.
    """
    clusters = {}
    for cid in sorted(cluster_dict, key=int):
        clu = Cluster(int(cid))
        for s in cluster_dict[cid]:
            clu.AddScenario(int(s))
        if medoids is not None:
            clu.SetCenter(int(medoids[cid]))
        clu.SetProbability(data.Scenarios)
        clusters[int(cid)] = clu
    return clusters


def CreateInverseClusters(data, clusters, dis, n_clusters=None):
    """
    Build the inverse partition of a PAM partition (see src/inverse_partition.py
    for the allocation rule and what it does and does not guarantee).

    The PAM partition `clusters` is left untouched: it is still the one to use
    for Medoid_LB. The returned bins are meant for ClusterBounds. They have no
    medoid (center = 0), which ClusterBounds does not need.

    Returns:
        (inverse_clusters, coverage)
        inverse_clusters: {bin_id: Cluster}, same shape as CreateClusters output
        coverage:         source_coverage() report, the number of distinct PAM
                          clusters represented in each inverse bin
    """
    pam = {cid: list(clu.scenarios) for cid, clu in clusters.items()}
    medoids = {cid: clu.center for cid, clu in clusters.items()}
    bins = build_inverse_partition(pam, medoids, dis, n_bins=n_clusters)

    inverse_clusters = clusters_from_dict(data, bins)
    coverage = source_coverage(bins, pam)

    print("---- Inverse Partition Summary ----")
    for bin_id in sorted(inverse_clusters):
        scenario_list = " ".join(str(s) for s in inverse_clusters[bin_id].scenarios)
        print(f"Inv {bin_id} : {scenario_list}")
    print(f"PAM clusters per inverse bin: min={coverage['min']} "
          f"max={coverage['max']} of {coverage['n_sources']}")

    return inverse_clusters, coverage


def _dist(dis, s, medoid):
    """D[s, medoid] for 1-indexed scenario IDs on a 0-indexed matrix."""
    return float(dis[s - 1][medoid - 1])


def ordered_members(pam_clusters, medoids, dis):
    """
    Return the dealing order as a list of (pam_cluster_id, scenario_id).

    Parameters:
        pam_clusters: {cluster_id: [scenario_id, ...]}
        medoids:      {cluster_id: medoid_scenario_id}
        dis:          square distance matrix (numpy array or nested list)
    """
    order = []
    for cid in sorted(pam_clusters):
        medoid = medoids[cid]
        if medoid not in pam_clusters[cid]:
            raise ValueError(
                f"Medoid {medoid} is not a member of PAM cluster {cid}."
            )
        members = sorted(pam_clusters[cid], key=lambda s: (_dist(dis, s, medoid), s))
        order.extend((cid, s) for s in members)
    return order


def build_inverse_partition(pam_clusters, medoids, dis, n_bins=None):
    """
    Build the inverse partition from a PAM partition.

    Parameters:
        pam_clusters: {cluster_id: [scenario_id, ...]}, 1-indexed scenario IDs
        medoids:      {cluster_id: medoid_scenario_id}
        dis:          square distance matrix the PAM partition was computed from
        n_bins:       number of inverse bins (default: number of PAM clusters)

    Returns:
        {bin_id: [scenario_id, ...]} with bin IDs 0..n_bins-1 and each bin's
        scenarios in increasing ID order.
    """
    if n_bins is None:
        n_bins = len(pam_clusters)

    scenario_ids = [s for members in pam_clusters.values() for s in members]
    check_partition(pam_clusters, scenario_ids, len(pam_clusters))

    n = len(scenario_ids)
    if len(dis) != n:
        raise ValueError(
            f"Distance matrix has {len(dis)} rows but the PAM partition has {n} scenarios."
        )
    if set(scenario_ids) != set(range(1, n + 1)):
        raise ValueError(
            "Scenario IDs must be exactly 1..n so that they align with the rows "
            "of the distance matrix."
        )
    if not 1 <= n_bins <= n:
        raise ValueError(f"n_bins must be between 1 and {n}, got {n_bins}.")

    bins = {b: [] for b in range(n_bins)}
    for offset, (_, s) in enumerate(ordered_members(pam_clusters, medoids, dis)):
        bins[offset % n_bins].append(s)

    for b in bins:
        bins[b].sort()

    check_partition(bins, scenario_ids, n_bins)
    return bins


def check_partition(partition, scenario_ids, n_bins):
    """
    Raise ValueError unless `partition` is a genuine partition of `scenario_ids`
    into exactly `n_bins` nonempty, pairwise disjoint bins.
    """
    if len(partition) != n_bins:
        raise ValueError(f"Expected {n_bins} bins, found {len(partition)}.")

    empty = [b for b, members in partition.items() if not members]
    if empty:
        raise ValueError(f"Empty bins: {empty}.")

    assigned = [s for members in partition.values() for s in members]
    if len(assigned) != len(set(assigned)):
        dup = sorted({s for s in assigned if assigned.count(s) > 1})
        raise ValueError(f"Scenarios assigned more than once: {dup}.")

    missing = set(scenario_ids) - set(assigned)
    extra = set(assigned) - set(scenario_ids)
    if missing or extra:
        raise ValueError(
            f"Partition does not cover the scenario set: missing={sorted(missing)}, "
            f"unknown={sorted(extra)}."
        )


def source_coverage(inverse_bins, pam_clusters):
    """
    Report how well each inverse bin mixes the PAM clusters.

    Returns a dict with:
        per_bin:        {bin_id: number of distinct PAM clusters represented}
        min, max, mean: summary of per_bin
        n_sources:      number of PAM clusters
        full_coverage:  True iff every bin contains every PAM cluster
    """
    source_of = {s: cid for cid, members in pam_clusters.items() for s in members}
    per_bin = {
        b: len({source_of[s] for s in members})
        for b, members in inverse_bins.items()
    }
    counts = list(per_bin.values())
    n_sources = len(pam_clusters)
    return {
        "per_bin": per_bin,
        "min": min(counts),
        "max": max(counts),
        "mean": sum(counts) / len(counts),
        "n_sources": n_sources,
        "full_coverage": all(c == n_sources for c in counts),
    }


def mean_within_bin_distance(partition, dis):
    """
    Average pairwise distance inside each bin, averaged over bins with at least
    two members. Descriptive only: used to report that the inverse partition is
    more diverse than the PAM partition, not as an optimized objective.
    """
    per_bin = []
    for members in partition.values():
        if len(members) < 2:
            continue
        total = 0.0
        pairs = 0
        for i, s1 in enumerate(members):
            for s2 in members[i + 1:]:
                total += float(dis[s1 - 1][s2 - 1])
                pairs += 1
        per_bin.append(total / pairs)
    return sum(per_bin) / len(per_bin) if per_bin else 0.0
