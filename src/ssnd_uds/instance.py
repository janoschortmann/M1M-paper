from pathlib import Path
import json
from typing import List, Optional

import h5py
import numpy as np

class Shipment:
    def __init__(self, id, origin, destination, pickup_t, p_delivery_t, revenue):
        self.id = id
        self.shipper_type = None  # "contract", "non-contract", or "irregular"
        self.origin = origin
        self.destination = destination
        self.pickup_t = pickup_t
        self.p_delivery_t = p_delivery_t
        self.latest_delivery_t = 0
        self.revenue = revenue
        self.failure_penalty = 1000
        self.pickup_penalty = {}
        self.delivery_penalty = {}
        self.volume = {}  # volumes by scenario (filled in scenario generation)

    def __repr__(self):
        return f"Shipment({self.id}) Time: R({self.pickup_t}) E({self.p_delivery_t}) L({self.latest_delivery_t})"

    def  SetPickUpPenalty(self, penaltyPerPeriod):
        for t in range(self.pickup_t, self.latest_delivery_t + 1):
            self.pickup_penalty[t] = (t - self.pickup_t) * penaltyPerPeriod

    def SetDeliveryPenalty(self, penaltyPerPeriod):
        for t in range(self.pickup_t, self.latest_delivery_t + 1):
            if t <= self.p_delivery_t:
                self.delivery_penalty[t] = 0
            else:
                self.delivery_penalty[t] = (t - self.p_delivery_t) * penaltyPerPeriod


class Service:
    def __init__(self, id, origin, destination, departure, arrival, fixed_cost, unit_cost):
        self.id = id
        self.type = None  # "Moving" or "Holding"
        self.carrier_type = None  # "contract", "non-contract", or "ad-hoc"
        self.origin = origin
        self.destination = destination
        self.departure_t = departure
        self.arrival_t = arrival
        self.fixed_cost = fixed_cost
        self.unit_cost = unit_cost
        self.capacity = {}  # capacities by scenario (filled in scenario generation)

    def __repr__(self):
        return f"Service({self.id}) | {self.type} | {self.carrier_type}"


class Scenario:
    def __init__(self, scenario_id):
        self.id = scenario_id
        self.shipment_volumes = {}  # key: shipment id, value: volume
        self.service_capacities = {}  # key: service id, value: capacity
        self.terminal_capacities = {}  # e.g., key: terminal id, value: capacity
        self.p = 0  # probability of the scenario

    def __repr__(self):
        return f"Scenario({self.id})"


class Data:
    def __init__(self):
        """
        Main container for network data, shipments, scenarios, etc.
        """
        self.n_periods = 0
        self.n_terminal = 0
        self.n_shipment = 0
        self.n_scenarios = 0

        self.PhysicalNet = None
        self.Shipments = None
        self.TimeSpaceNet = None
        self.Services = None

        # Scenario-related structures
        self.Scenarios = None
        self.S = {}  # later replaced by a range or list
        self.p_s = {}

        # Sets for terminals, edges, etc.
        self.N_PH = []
        self.T = []
        self.A_E = []
        self.A_H = []



    def PrepareModelData(self):
        """
        Creates or populates:
          - self.K (dictionary of shipments by ID, plus 'C','N','I' subsets)
          - self.A_M, self.A_H (moving and holding arcs)
          - self.Sigma, self.Sigma_A (all services, and ad-hoc services)
          - self.N_PH (list or dict of terminal nodes)
          - self.T (time periods)
          - self.S (scenarios)
        so they match the usage in the Gurobi model.
        """

        # 1. Create data.K so that data.K[k] is a shipment object,
        #    and also have subsets "C", "N", "I" for contract / non-contract / irregular
        self.K = {}
        self.K["C"] = []
        self.K["N"] = []
        self.K["I"] = []

        for ship in self.Shipments:
            # Key by the shipment's ID
            self.K[ship.id] = ship

            # Also fill the subsets
            if ship.shipper_type == "contract":
                self.K["C"].append(ship.id)
            elif ship.shipper_type == "non-contract":
                self.K["N"].append(ship.id)
            else:  # "irregular"
                self.K["I"].append(ship.id)

        # 2. Separate arcs into moving (A_M) and holding (A_H) using self.Services
        #    Each service is associated with a time-space arc:
        #      ((origin_node, departure_time), (destination_node, arrival_time))
        # self.A_M = {e for e, attr in self.TimeSpaceNet.edges.items() if attr.get("service_type") == "Moving"}
        # self.A_H = {e for e, attr in self.TimeSpaceNet.edges.items() if attr.get("service_type") == "Holding"}
        self.A_M = {}
        self.A_H = {}
        for serv in self.Services:
            arc = ((serv.origin, serv.departure_t), (serv.destination, serv.arrival_t))
            if serv.type == "Moving":
                self.A_M[arc] = serv
            else:
                self.A_H[arc] = serv

        # Build quick-access dictionaries for outgoing and incoming arcs
        # keyed by (node, time) to speed up flow constraint sums in the model
        from collections import defaultdict
        self.A_M_out = defaultdict(list)
        self.A_M_in = defaultdict(list)
        self.A_H_out = defaultdict(list)
        self.A_H_in = defaultdict(list)

        for arc in self.A_M:
            self.A_M_out[arc[0]].append(arc)
            self.A_M_in[arc[1]].append(arc)
        for arc in self.A_H:
            self.A_H_out[arc[0]].append(arc)
            self.A_H_in[arc[1]].append(arc)

        # 3. Create a dictionary for ALL services (Sigma) keyed by service ID
        #    and also store only ad-hoc services in Sigma_A
        self.Sigma = {}
        self.Sigma["N"] = []
        self.Sigma["C"] = []
        for serv in self.Services:
            self.Sigma[serv.id] = serv
            if serv.carrier_type == "non-contract":
                self.Sigma["N"].append(serv.id)
            if serv.carrier_type == "contract":
                self.Sigma["C"].append(serv.id)

        # 4. Define T = [1..n_periods] and S = [1..n_scenarios]
        self.T = range(1, self.n_periods + 1)
        # Only set S and p_s if they haven't been loaded from file already
        if not self.S or not self.p_s:
            self.S = range(1, self.n_scenarios + 1)
            self.p_s = {s:  1 / self.n_scenarios for s in self.S}
        self.N_PH = list(self.PhysicalNet.nodes())

    def updateToScenario(self, scenario_ids):
        """
        Update the Data instance to use only the specified scenario(s).
        For each shipment, keep only the volume corresponding to the selected scenario(s).
        For each service, keep only the capacity corresponding to the selected scenario(s).
        Also update self.S and self.p_s to include only the selected scenario(s).
        Note: self.Scenarios remains unchanged.

        Accepts:
            scenario_id: int or list of ints
        """
        # Ensure scenario_id is a list
        if not isinstance(scenario_ids, list):
            scenario_ids = [scenario_ids]

        # Validate that each provided scenario id exists in self.Scenarios.
        for sid in scenario_ids:
            if sid not in self.Scenarios:
                raise ValueError(f"Scenario id {sid} does not exist in self.Scenarios.")

        # Update each shipment's volume.
        for ship in self.Shipments:
            new_volume = {}
            for sid in scenario_ids:
                vol = self.Scenarios[sid].shipment_volumes.get(ship.id)
                new_volume[sid] = vol
            ship.volume = new_volume

        # Update each service's capacity.
        for serv in self.Services:
            new_capacity = {}
            for sid in scenario_ids:
                cap = self.Scenarios[sid].service_capacities.get(serv.id)
                new_capacity[sid] = cap
            serv.capacity = new_capacity

        # Update the scenario set and scenario probabilities.
        self.S = scenario_ids
        total_p = sum(self.Scenarios[sid].p for sid in scenario_ids)
        self.p_s = {sid: self.Scenarios[sid].p/total_p for sid in scenario_ids}


def load_data_h5(filepath: str, scenario_subset: Optional[List[int]] = None) -> Data:
    """
    Load Data instance from HDF5 file.

    Parameters
    ----------
    filepath : str
        Path to .h5 file
    scenario_subset : list of int, optional
        If provided, load only these scenario IDs (for memory efficiency)

    Returns
    -------
    Data
        Reconstructed Data instance
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"HDF5 file not found: {filepath}")

    data = Data()

    with h5py.File(filepath, 'r') as f:
        # Metadata
        meta = f['metadata']
        data.n_periods = int(meta.attrs['n_periods'])
        data.n_terminal = int(meta.attrs['n_terminal'])
        data.n_shipment = int(meta.attrs['n_shipment'])
        data.n_scenarios = int(meta.attrs['n_scenarios'])

        # Scenario IDs and probabilities
        if 'scenario_ids' in meta:
            all_scenario_ids = meta['scenario_ids'][:].tolist()
            all_scenario_probs = meta['scenario_probs'][:].tolist()

            # Apply scenario subset filter if requested
            if scenario_subset is not None:
                scenario_indices = [i for i, sid in enumerate(all_scenario_ids) if sid in scenario_subset]
                scenario_ids = [all_scenario_ids[i] for i in scenario_indices]
                scenario_probs = [all_scenario_probs[i] for i in scenario_indices]
                # Renormalize probabilities
                total_p = sum(scenario_probs)
                if total_p > 0:
                    scenario_probs = [p / total_p for p in scenario_probs]
            else:
                scenario_ids = all_scenario_ids
                scenario_probs = all_scenario_probs
                scenario_indices = list(range(len(scenario_ids)))

            data.S = scenario_ids
            data.p_s = {sid: p for sid, p in zip(scenario_ids, scenario_probs)}
        else:
            scenario_ids = []
            scenario_probs = []
            scenario_indices = []

        # Physical Network
        if 'physical_network' in f:
            net_grp = f['physical_network']
            import networkx as nx
            num_nodes = int(net_grp.attrs['num_nodes'])
            data.PhysicalNet = nx.Graph()
            if "node_attributes" not in net_grp.attrs:
                data.PhysicalNet.add_nodes_from(range(num_nodes))

            # Restore node attributes
            if 'node_attributes' in net_grp.attrs:
                node_attrs = json.loads(net_grp.attrs['node_attributes'])
                for n_str, attrs in node_attrs.items():
                    n = int(n_str)
                    # Convert pos back to tuple
                    if 'pos' in attrs and isinstance(attrs['pos'], list):
                        attrs['pos'] = tuple(attrs['pos'])
                    data.PhysicalNet.add_node(n, **attrs)

            # Restore edges
            if 'edges' in net_grp:
                edges = net_grp['edges'][:]
                edge_weights = net_grp['edge_weights'][:] if 'edge_weights' in net_grp else None

                for i, (u, v) in enumerate(edges):
                    u, v = int(u), int(v)
                    if edge_weights is not None:
                        data.PhysicalNet.add_edge(u, v, weight=float(edge_weights[i]))
                    else:
                        data.PhysicalNet.add_edge(u, v)

        # Shipments
        if 'shipments' in f:
            ship_grp = f['shipments']
            n_ships = len(ship_grp['ids'])

            # Reverse type map
            type_map = {0: "contract", 1: "non-contract", 2: "irregular"}

            data.Shipments = []
            for i in range(n_ships):
                ship = Shipment(
                    id=int(ship_grp['ids'][i]),
                    origin=int(ship_grp['origins'][i]),
                    destination=int(ship_grp['destinations'][i]),
                    pickup_t=int(ship_grp['pickup_t'][i]),
                    p_delivery_t=int(ship_grp['p_delivery_t'][i]),
                    revenue=float(ship_grp['revenue'][i])
                )
                ship.latest_delivery_t = int(ship_grp['latest_delivery_t'][i])
                ship.failure_penalty = float(ship_grp['failure_penalty'][i])
                ship.shipper_type = type_map.get(int(ship_grp['shipper_types'][i]), None)

                # Ensure penalty dictionaries are initialized (Shipment.__init__ does this, but be explicit)
                if not hasattr(ship, 'pickup_penalty') or ship.pickup_penalty is None:
                    ship.pickup_penalty = {}
                if not hasattr(ship, 'delivery_penalty') or ship.delivery_penalty is None:
                    ship.delivery_penalty = {}

                data.Shipments.append(ship)

            # Restore penalties from sparse storage
            # First, initialize all penalties to 0 for the valid time range
            for i, ship in enumerate(data.Shipments):
                for t in range(ship.pickup_t, ship.latest_delivery_t + 1):
                    ship.pickup_penalty[t] = 0.0
                    ship.delivery_penalty[t] = 0.0

            # Then, overwrite with actual non-zero values from file
            if 'pickup_penalties' in ship_grp:
                penalties_array = ship_grp['pickup_penalties'][:]
                for row in penalties_array:
                    i, t, val = int(row[0]), int(row[1]), float(row[2])
                    data.Shipments[i].pickup_penalty[t] = val

            if 'delivery_penalties' in ship_grp:
                penalties_array = ship_grp['delivery_penalties'][:]
                for row in penalties_array:
                    i, t, val = int(row[0]), int(row[1]), float(row[2])
                    data.Shipments[i].delivery_penalty[t] = val

            # Restore volumes (load only requested scenarios)
            if 'volumes' in ship_grp and scenario_ids:
                if scenario_subset is not None:
                    # Load only specific scenario columns
                    volume_matrix = ship_grp['volumes'][:, scenario_indices]
                else:
                    volume_matrix = ship_grp['volumes'][:]

                for i, ship in enumerate(data.Shipments):
                    ship.volume = {sid: float(volume_matrix[i, j])
                                  for j, sid in enumerate(scenario_ids)}

        # Services
        if 'services' in f:
            serv_grp = f['services']
            n_servs = len(serv_grp['ids'])

            type_map = {0: "Moving", 1: "Holding"}
            carrier_map = {0: "contract", 1: "non-contract", 2: "ad-hoc"}

            data.Services = []
            for i in range(n_servs):
                serv = Service(
                    id=int(serv_grp['ids'][i]),
                    origin=int(serv_grp['origins'][i]),
                    destination=int(serv_grp['destinations'][i]),
                    departure=int(serv_grp['departure_t'][i]),
                    arrival=int(serv_grp['arrival_t'][i]),
                    fixed_cost=float(serv_grp['fixed_cost'][i]),
                    unit_cost=float(serv_grp['unit_cost'][i])
                )
                serv.type = type_map.get(int(serv_grp['service_types'][i]), None)
                serv.carrier_type = carrier_map.get(int(serv_grp['carrier_types'][i]), None)

                data.Services.append(serv)

            # Restore capacities (load only requested scenarios)
            if 'capacities' in serv_grp and scenario_ids:
                if scenario_subset is not None:
                    capacity_matrix = serv_grp['capacities'][:, scenario_indices]
                else:
                    capacity_matrix = serv_grp['capacities'][:]

                for i, serv in enumerate(data.Services):
                    serv.capacity = {sid: float(capacity_matrix[i, j])
                                    for j, sid in enumerate(scenario_ids)}

        # Ad-hoc services
        if 'adhoc_services' in f:
            adhoc_grp = f['adhoc_services']
            shipment_ids = adhoc_grp['shipment_ids'][:].tolist()
            service_ids = adhoc_grp['service_ids'][:].tolist()
            unit_costs = adhoc_grp['unit_costs'][:].tolist()

            data.Sigma_A = {}
            for i, ship_id in enumerate(shipment_ids):
                # Find corresponding shipment
                matching_ships = [s for s in data.Shipments if s.id == ship_id]
                if not matching_ships:
                    continue
                ship = matching_ships[0]

                serv = Service(
                    id=int(service_ids[i]),
                    origin=ship.origin,
                    destination=ship.destination,
                    departure=ship.pickup_t,
                    arrival=ship.p_delivery_t,
                    fixed_cost=0,
                    unit_cost=float(unit_costs[i])
                )
                serv.type = "Moving"
                serv.carrier_type = "ad-hoc"
                data.Sigma_A[ship_id] = serv

        # Reconstruct Scenarios dict from shipment volumes and service capacities
        data.Scenarios = {}
        for sid in scenario_ids:
            scenario = Scenario(sid)
            scenario.p = data.p_s.get(sid, 0.0)

            # Collect volumes from shipments
            for ship in data.Shipments:
                if sid in ship.volume:
                    scenario.shipment_volumes[ship.id] = ship.volume[sid]

            # Collect capacities from services
            for serv in data.Services:
                if sid in serv.capacity:
                    scenario.service_capacities[serv.id] = serv.capacity[sid]

            data.Scenarios[sid] = scenario

    # Reconstruct TimeSpaceNet if needed (can be generated on demand)
    # data.GenerateTimeSpace() would be called by PrepareModelData()

    return data


def load_instance(path):
    """Read the stored scenarios and prepare the indices used by the model."""
    with h5py.File(path, "r") as file:
        ids = file["metadata/scenario_ids"][:]
        count = int(file["metadata"].attrs["n_scenarios"])
        probabilities = file["metadata/scenario_probs"][:]
        if count < 1 or sorted(ids.tolist()) != list(range(1, count + 1)):
            raise ValueError("Expected unique scenario IDs numbered from 1 to n_scenarios")
        if (probabilities.shape != (count,) or np.any(probabilities <= 0)
                or not np.isclose(probabilities.sum(), 1.0)):
            raise ValueError("Scenario probabilities must be positive and sum to one")
        for group, field in (("shipments", "volumes"), ("services", "capacities")):
            values = file[f"{group}/{field}"][:]
            if values.shape != (len(file[f"{group}/ids"]), count):
                raise ValueError(f"Unexpected dimensions for {group}/{field}")
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"Invalid values in {group}/{field}")
    data = load_data_h5(path)
    data.PrepareModelData()
    return data
