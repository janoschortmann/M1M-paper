# Benchmark instances

The paper uses 54 base networks under low, medium, and high uncertainty. Each of the 162 instances contains 100 equally probable scenarios. Use the release manifest to select an instance and compare its SHA-256 checksum with the downloaded file.

## Filenames

For example, `p7_t10_s1_k50_m2_0_us_low.h5` describes a seven-period network with 10 terminals, 50 shipments, and two services per terminal pair. The replication index is 0 and the uncertainty regime is low. The original filenames retain the historical token `s1`. Read the scenario identifiers and probabilities from the HDF5 metadata.

## Reading the data

| HDF5 group | Contents |
|---|---|
| `metadata` | Network dimensions, scenario IDs, and scenario probabilities. Each benchmark scenario has probability 0.01. |
| `physical_network` | Physical terminals, edges, and network attributes. |
| `shipments` | Shipment IDs, origins and destinations, time windows, revenues, penalties, and scenario volumes. |
| `services` | Service IDs, schedules, service and carrier types, costs, and scenario capacities. |
| `adhoc_services` | Shipment-to-service assignments and unit costs for ad hoc transport. |

One time period represents one day. Read each column of `shipments/volumes` and `services/capacities` using the corresponding entry in `metadata/scenario_ids`. Both matrices use the same scenario order, so a column gives demand and capacity for the same realization. Volumes and capacities are expressed in compatible quantity units.
