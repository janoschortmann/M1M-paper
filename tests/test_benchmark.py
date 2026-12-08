"""Validate the benchmark index and the original files when they are present."""
import csv
import hashlib
from itertools import product
from pathlib import Path
import re

import h5py
import numpy as np
import pytest

INSTANCES = Path(__file__).resolve().parents[1] / "instances"


def manifest():
    with (INSTANCES / "manifest.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_manifest_covers_paper_design():
    rows = manifest()
    expected = {
        f"p7_t{terminals}_s1_k{shipments}_m{services}_{rep}_us_{regime}.h5"
        for terminals, shipments, services, rep, regime in
        product((10, 20, 30), (50, 80, 100), (2, 4), range(3), ("low", "medium", "high"))
    }
    assert len(rows) == len(expected) == 162
    assert {row["filename"] for row in rows} == expected
    assert len({row["sha256"] for row in rows}) == len(rows)
    for row in rows:
        assert re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
        assert row["scenarios"] == "100"
        assert row["filename"] == (
            "p{periods}_t{terminals}_s1_k{shipments}_m{services_per_terminal_pair}"
            "_{replication}_us_{uncertainty}.h5".format(**row)
        )


def test_original_benchmark_files():
    rows = manifest()
    present = {p.name for p in INSTANCES.glob("*.h5")}
    if not present:
        pytest.skip("Original benchmark HDF5 files are absent; archive integrity is unverified")
    assert present == {row["filename"] for row in rows}
    for row in rows:
        path = INSTANCES / row["filename"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        assert digest.hexdigest() == row["sha256"], path.name
        with h5py.File(path) as file:
            meta = file["metadata"]
            for field, column in (("n_periods", "periods"), ("n_terminal", "terminals"),
                                  ("n_shipment", "shipments"), ("n_scenarios", "scenarios")):
                assert meta.attrs[field] == int(row[column]), path.name
            np.testing.assert_array_equal(sorted(meta["scenario_ids"][:]), range(1, 101))
            np.testing.assert_allclose(meta["scenario_probs"][:], np.full(100, 0.01))
