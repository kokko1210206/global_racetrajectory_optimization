# AWSIM / Racing MPC fork notes

This branch contains the TUM optimizer changes used by
`kokko1210206/osm-to-raceline` for the 2026 AI Challenge racing-kart workflow.

Base:

- Upstream fork: `Roborovsky-Racers/global_racetrajectory_optimization`
- Base commit: `eaa1073`
- Branch: `awsim-mpc-racingkart`

Main changes:

- AWSIM skid-cancel vehicle model support.
- No Magic Formula friction circle for the AWSIM skid model.
- Periodic minimum-speed support for racing laps.
- Standing-start lap-1 mode with terminal handover to the periodic raceline.
- Wall / occupancy-grid SDF constraints.
- Vehicle footprint and closed-loop tracking backoff constraints.
- Lateral-acceleration, actual steering, reference steering-angle, and
  reference steering-rate constraints aligned with `racing_mpc_ros`.
- Arc-length-normalized regularization for non-uniform optimization grids.
- Direct NLP mesh trajectory export so the optimized and deployed trajectory
  are the same object.
- Plot / validation compatibility for unlimited top speed.

The same changes are also kept as a reproducible patch in the application repo:

```text
osm_to_raceline/osm_to_raceline/patches/tum_awsim_integrated.patch
```

Keeping this fork branch is useful for review and debugging. The application can
still work with a pristine upstream clone because it applies the same patch at
runtime when needed.
