# Direct solve and clustering bounds on one instance

The reference instance is `p7_t10_s1_k50_m2_0_us_low.h5`. Both methods use the same 100 stored scenarios. The clustering run uses 10 clusters.

## Commands

```bash
instance=instances/p7_t10_s1_k50_m2_0_us_low.h5
ssnd-uds direct "$instance"
ssnd-uds bounds "$instance" --kappa 10
```

## Historical reference values

These values come from the research repository’s `results/cluster_bounds_rerun_results.xlsx`, on the `Data` sheet for this instance and κ = 10. Values are rounded to two decimal places.

| Method | Lower bound | Upper bound |
|---|---:|---:|
| Direct extensive form | 4,195.27 | 4,195.27 |
| PAM medoid | 4,140.23 | |
| PAM cluster | 4,151.99 | 4,279.37 |
| Inverse cluster | 4,188.83 | 4,226.53 |

The objective is expected profit, so a larger lower bound and a smaller upper bound are stronger. On this instance, the inverse partition places the optimum between 4,188.83 and 4,226.53. The direct solver closes that interval to 4,195.27 at the precision shown.
