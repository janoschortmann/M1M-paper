"""End-to-end checks on a small instance whose optimum can be calculated by hand."""
import json
import subprocess
import sys

import h5py
import numpy as np
import pytest

from ssnd_uds.instance import load_instance
from ssnd_uds.model import BuildModel, FIRST_STAGE_PREFIXES
from ssnd_uds.recourse import CalcS2CostOptForS1_MKP


@pytest.fixture
def instance(tmp_path):
    # Accepting the shipment earns 9 in three scenarios. In the fourth,
    # capacity is zero and the cheaper fallback is to pay a penalty of 12.
    path = tmp_path / "four_scenarios.h5"
    with h5py.File(path, "w") as file:
        meta = file.create_group("metadata")
        meta.attrs.update(n_periods=2, n_terminal=2, n_shipment=1, n_scenarios=4)
        meta["scenario_ids"] = [1, 2, 3, 4]
        meta["scenario_probs"] = [0.25] * 4
        network = file.create_group("physical_network")
        network.attrs["num_nodes"] = 2
        network["edges"] = [[0, 1]]
        groups = {
            "shipments": dict(ids=[1], origins=[0], destinations=[1], pickup_t=[1],
                              p_delivery_t=[2], latest_delivery_t=[2], revenue=[10],
                              failure_penalty=[12], shipper_types=[1], volumes=[[1, 1, 1, 4]]),
            "services": dict(ids=[1], origins=[0], destinations=[1], departure_t=[1],
                             arrival_t=[2], fixed_cost=[0], unit_cost=[1], service_types=[0],
                             carrier_types=[0], capacities=[[1, 1, 1, 0]]),
            "adhoc_services": dict(shipment_ids=[1], service_ids=[2], unit_costs=[8]),
        }
        for name, fields in groups.items():
            group = file.create_group(name)
            for field, values in fields.items():
                group[field] = values
    return path


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "ssnd_uds.cli", *map(str, args)],
                          capture_output=True, text=True, timeout=90)


def result_of(command):
    assert command.returncode == 0, command.stderr
    lines = command.stdout.splitlines()
    start = lines.index("{")
    return json.loads("\n".join(lines[start:]))


def test_missing_input(tmp_path):
    command = run_cli("direct", tmp_path / "missing.h5")
    assert command.returncode != 0
    assert "Instance file unavailable" in command.stderr


@pytest.mark.parametrize(("field", "values", "message"), [
    ("metadata/scenario_ids", [1, 2, 2, 4], "scenario IDs"),
    ("metadata/scenario_probs", [0.25] * 3 + [0.5], "probabilities"),
    ("services/capacities", [[1, 1, 1, -1]], "Invalid values"),
])
def test_invalid_input(instance, field, values, message):
    with h5py.File(instance, "r+") as file:
        file[field][:] = values
    with pytest.raises(ValueError, match=message):
        load_instance(instance)


@pytest.mark.solver
def test_commands_and_cache(instance, tmp_path):
    direct = result_of(run_cli("direct", instance))
    assert direct["objective"] == pytest.approx(3.75)
    assert direct["upper_bound"] == pytest.approx(3.75)
    assert direct["first_stage"]["z[1]"] == pytest.approx(1)

    cache = tmp_path / "distance.npz"
    command = ("bounds", instance, "--kappa", 2, "--cache", cache)
    bounds = result_of(run_cli(*command))["2"]
    assert bounds == pytest.approx(dict(medoid_lb=0, pam_lb=3.75, pam_ub=6.75,
                                        inverse_lb=3.75, inverse_ub=4.5))
    with np.load(cache) as saved:
        np.testing.assert_allclose(saved["distances"], [
            [0, 0, 0, 21], [0, 0, 0, 21], [0, 0, 0, 21], [21, 21, 21, 0]])
    assert result_of(run_cli(*command))["2"] == pytest.approx(bounds)
    with h5py.File(instance, "r+") as file:
        file["services/capacities"][0, 0] = 2
    rejected = run_cli(*command)
    assert rejected.returncode != 0
    assert "Cached distances belong to another instance" in rejected.stderr


@pytest.mark.solver
def test_fixed_plan_recourse(instance):
    data = load_instance(instance)
    plan = result_of(run_cli("direct", instance))["first_stage"]
    for scenario, expected in enumerate([9, 9, 9, -12], start=1):
        data.updateToScenario(scenario)
        first_stage, recourse = CalcS2CostOptForS1_MKP(data, plan)
        with BuildModel(data) as model:
            for var in model.getVars():
                if var.VarName.split("[")[0] in FIRST_STAGE_PREFIXES:
                    var.LB = var.UB = plan.get(var.VarName, 0)
            model.optimize()
            assert model.ObjVal == pytest.approx(expected)
            assert first_stage + recourse == pytest.approx(model.ObjVal)
