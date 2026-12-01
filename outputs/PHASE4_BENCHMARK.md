# CivicSweep-AI — Phase 4 Routing Benchmark (Saturday Pitch)

**Generated:** 2026-12-01T22:29:08.230192+00:00  |  **Solver data source:** `cache`

## Scenario — Bengaluru municipal shift (BBMP)

- **8 zones** across KR Market, Whitefield, Indiranagar, Koramangala, Shivajinagar,
  Jayanagar, Hebbal and Silk Board.
- **Fleet:** 2 x 2500 kg BBMP compactors based at BBMP Central Yard, Majestic.
- Initial shift load: 2 critical illegal dumps + 2 medium accumulations + 3 clean zones.
- Mid-shift (t = 30 min): a **new critical dump** triggers at Silk Board — a zone
  the fixed loop would not reach until its final sweep.

## Fixed Municipal Route vs. CivicSweep Dynamic CVRP

| Metric | Fixed Municipal Route | CivicSweep Dynamic CVRP | Improvement |
|---|---|---|---|
| Total distance (km) | 100.33 | 61.15 | **39.05% reduction** |
| Fuel consumed (L, 3.5 km/L compactor) | 28.67 | 17.47 | **11.19 L saved (39.05%)** |
| Avg time to clear critical incidents (min) | 33.2 | 12.4 | **62.63% faster** |
| Unnecessary stops at clean zones | 3 | 0 | **3 stops avoided** |
| Critical incidents cleared within 60-min SLA | 66.7% | 100.0% | SLA-first dispatch |

## Why CivicSweep wins

1. **Severity-priority dispatch** — OR-Tools disjunction penalties make critical
   dumps near-impossible to skip, and soft arrival deadlines pull them to the
   front of every route instead of pure nearest-neighbour sweeps.
2. **Capacity-aware** — the CVRP capacity dimension guarantees no compactor is
   overloaded; low-priority zones are deferred automatically when the fleet is
   saturated.
3. **Dynamic rerouting** — a mid-shift critical alert re-optimizes remaining
   stops instantly; the fixed loop never adapts.
4. **Clean-zone skipping** — fixed sweeps burn fuel visiting empty zones;
   CivicSweep only routes to active incidents.
