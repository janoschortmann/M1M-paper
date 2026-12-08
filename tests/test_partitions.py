import random

import numpy as np

from ssnd_uds.partitions import (
    build_inverse_partition, check_partition, source_coverage,
    mean_within_bin_distance, ordered_members,
)


def make_pam(sizes, seed=0):
    """
    Synthetic PAM partition with the given cluster sizes over scenarios 1..n.
    Scenario IDs are shuffled across clusters so that ID order and cluster order
    are unrelated. Points of cluster c sit near 10*c on a line, so the matrix is
    a real metric with small within-cluster distances.
    """
    rng = random.Random(seed)
    n = sum(sizes)
    ids = list(range(1, n + 1))
    rng.shuffle(ids)

    pam, pos = {}, {}
    start = 0
    for cid, size in enumerate(sizes):
        members = ids[start:start + size]
        start += size
        pam[cid] = members
        for s in members:
            pos[s] = 10.0 * cid + rng.random()

    dis = np.zeros((n, n))
    for a in range(1, n + 1):
        for b in range(1, n + 1):
            dis[a - 1, b - 1] = abs(pos[a] - pos[b])

    # medoid = member minimizing total distance to its own cluster
    medoids = {
        cid: min(members, key=lambda s: (sum(dis[s - 1, t - 1] for t in members), s))
        for cid, members in pam.items()
    }
    return pam, medoids, dis


def all_ids(pam):
    return [s for members in pam.values() for s in members]


CASES = {
    "equal_10x10": [10] * 10,
    "unequal_small_sources": [1, 2, 50, 3, 4, 5, 6, 7, 8, 14],
    "k40_of_100": [1] * 20 + [2] * 10 + [6] * 10,
    "k20_of_100": [5] * 20,
    "k30_of_100": [1] * 10 + [2] * 10 + [7] * 10,
    "k_equals_n": [1] * 12,
    "single_cluster": [9],
}


def test_partition_invariants():
    for name, sizes in CASES.items():
        pam, medoids, dis = make_pam(sizes)
        k = len(sizes)
        inv = build_inverse_partition(pam, medoids, dis)

        assert sorted(inv) == list(range(k)), name
        check_partition(inv, all_ids(pam), k)
        assert all(len(m) > 0 for m in inv.values()), name
        assert sorted(s for m in inv.values() for s in m) == sorted(all_ids(pam)), name

        bin_sizes = [len(m) for m in inv.values()]
        assert max(bin_sizes) - min(bin_sizes) <= 1, (name, bin_sizes)


def test_total_probability_preserved():
    pam, medoids, dis = make_pam(CASES["unequal_small_sources"])
    rng = random.Random(1)
    raw = {s: rng.random() for s in all_ids(pam)}
    total = sum(raw.values())
    p = {s: v / total for s, v in raw.items()}

    inv = build_inverse_partition(pam, medoids, dis)
    masses = [sum(p[s] for s in members) for members in inv.values()]
    assert abs(sum(masses) - 1.0) < 1e-12
    assert all(m > 0 for m in masses)


def test_deterministic_and_input_order_independent():
    pam, medoids, dis = make_pam(CASES["unequal_small_sources"])
    first = build_inverse_partition(pam, medoids, dis)
    second = build_inverse_partition(pam, medoids, dis)
    assert first == second

    # Same partition presented with shuffled member lists and dict order.
    rng = random.Random(7)
    shuffled = {}
    for cid in sorted(pam, reverse=True):
        members = list(pam[cid])
        rng.shuffle(members)
        shuffled[cid] = members
    assert build_inverse_partition(shuffled, medoids, dis) == first


def test_each_source_spread_over_distinct_bins():
    for name, sizes in CASES.items():
        pam, medoids, dis = make_pam(sizes)
        k = len(sizes)
        inv = build_inverse_partition(pam, medoids, dis)
        bin_of = {s: b for b, members in inv.items() for s in members}
        for cid, members in pam.items():
            used = {bin_of[s] for s in members}
            assert len(used) == min(len(members), k), (name, cid)


def test_coverage_full_only_when_sources_are_large_enough():
    # every source has >= k members and sizes are multiples of k: full coverage
    pam, medoids, dis = make_pam([10] * 10)
    cov = source_coverage(build_inverse_partition(pam, medoids, dis), pam)
    assert cov["full_coverage"] and cov["min"] == 10

    # |S| = 100 < k^2 = 400: full coverage is impossible
    pam, medoids, dis = make_pam(CASES["k20_of_100"])
    cov = source_coverage(build_inverse_partition(pam, medoids, dis), pam)
    assert not cov["full_coverage"]
    assert cov["max"] <= 5  # bins hold 5 scenarios, so at most 5 sources each


def test_carried_offset_avoids_empty_bins():
    # All sources smaller than k. Restarting every source at bin 0 would leave
    # the high-numbered bins empty; the carried offset must not.
    pam, medoids, dis = make_pam([2] * 10)
    inv = build_inverse_partition(pam, medoids, dis)
    assert all(len(m) == 2 for m in inv.values())


def test_member_order_is_distance_to_medoid_then_id():
    # 1-indexed IDs on a 0-indexed matrix; scenario 3 is the medoid.
    pam = {0: [1, 2, 3, 4]}
    medoids = {0: 3}
    dis = np.zeros((4, 4))
    d_to_medoid = {1: 5.0, 2: 1.0, 3: 0.0, 4: 1.0}
    for s, d in d_to_medoid.items():
        dis[s - 1, 2] = dis[2, s - 1] = d
    order = [s for _, s in ordered_members(pam, medoids, dis)]
    assert order == [3, 2, 4, 1]  # tie between 2 and 4 broken by ID

    inv = build_inverse_partition(pam, medoids, dis, n_bins=2)
    assert inv == {0: [3, 4], 1: [1, 2]}


def test_inverse_is_more_diverse_than_pam():
    pam, medoids, dis = make_pam([10] * 10)
    inv = build_inverse_partition(pam, medoids, dis)
    assert mean_within_bin_distance(inv, dis) > mean_within_bin_distance(pam, dis)


def test_bad_inputs_rejected():
    pam, medoids, dis = make_pam([3, 3])

    def expect_error(*args, **kwargs):
        try:
            build_inverse_partition(*args, **kwargs)
        except ValueError:
            return
        raise AssertionError("expected ValueError")

    expect_error({0: [1, 2, 3], 1: [3, 4, 5, 6]}, medoids, dis)       # duplicate
    expect_error({0: [1, 2, 3], 1: [4, 5, 7]}, {0: 1, 1: 4}, dis)     # IDs not 1..n
    expect_error(pam, medoids, dis[:4, :4])                           # matrix size
    expect_error(pam, {0: pam[1][0], 1: pam[1][0]}, dis)              # foreign medoid
    expect_error(pam, medoids, dis, n_bins=7)                         # more bins than scenarios
    expect_error({0: [1, 2, 3], 1: []}, {0: 1, 1: 1}, dis[:3, :3])    # empty source


def test_collapsed_pam_partition_is_reported(monkeypatch):
    from functools import partial
    from types import SimpleNamespace

    import pytest
    from ssnd_uds import partitions

    # The Python backend collapses medoids on an all-zero distance matrix.
    monkeypatch.setattr(partitions, "kmedoids", partial(partitions.kmedoids, ccore=False))
    data = SimpleNamespace(n_scenarios=4)
    with pytest.raises(ValueError, match="1 nonempty clusters for requested kappa=2"):
        partitions.CreateClusters(data, np.zeros((4, 4)), n_clusters=2)
