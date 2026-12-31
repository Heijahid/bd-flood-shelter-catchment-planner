# BD Flood Shelter Catchment Planner

**A shelter on a map is not the same as a shelter people can reach.**

Bangladesh has thousands of flood and cyclone shelters, but a shelter only
helps the people who can actually get to it before the water rises — and only
up to its capacity. This tool assigns every village in a union to shelters
with an **exact capacitated optimiser**, then stress-tests the plan under
uncertainty and ranks upgrades by how many extra people each lakh taka serves.

> **All bundled villages, shelters and costs are synthetic and illustrative.**
> This is a planning screen, not an evacuation order and not a substitute for
> local administration, BWDB/FFWC flood forecasts, or route knowledge on the
> ground.

**Live demo:** https://heijahid.github.io/bd-flood-shelter-catchment-planner/

## Problem

Nearest-shelter assignment fails in a predictable way: a village with two
reachable shelters fills the one its neighbour *must* use, and the neighbour
is stranded even though a feasible plan exists. Capacity, flood-slowed travel
time, and vulnerability all interact, so the assignment has to be solved
jointly — and then questioned: what if a shelter is closed, the water is
deeper, people walk slower? And if money is limited, is it better spent
repairing a poor shelter, expanding one, or building a new one?

## Method

- **Effective travel time** for village *v* to shelter *s*:
  `minutes = distance / walking_speed × 60 × (1 + 0.35 × flood_depth_m)`,
  with pairs beyond a maximum travel time (default 75 min) treated as
  unreachable.
- **Assignment as min-cost flow.** Source → villages (capacity = population),
  villages → shelters (capacity = population, cost per person =
  `(1 + 0.6 × vulnerability) × minutes`), shelters → sink (capacity =
  shelter capacity), plus a dummy "unserved" sink at a large priority-weighted
  penalty. Solved exactly for this linear objective by successive shortest
  augmenting paths (Dijkstra with potentials), implemented from scratch in
  both Python and JavaScript with identical results.
- **Equity check.** Served % for highly vulnerable villages (vulnerability
  ≥ 0.75) is reported against the overall served % — weighting alone does not
  guarantee equity when vulnerable villages are far from capacity.
- **Monte Carlo (400 seeded trials).** Each trial a shelter may be closed
  (probability grows as its condition falls), usable capacity is 85–100% of
  nominal, flood depth scales 0.85–1.30×, and travel time varies lognormally.
  A mulberry32 RNG is implemented identically in Python and JS, so both give
  the same numbers.
- **Intervention ranking.** Expand each shelter by 800, repair each
  poor-condition shelter to 0.97 (scored by expected capacity recovered), or
  build at three candidate sites — ranked by extra people served per lakh
  taka. Costs (12 / 18 / 140 lakh) are **illustrative planning assumptions**,
  editable in `shelter.py`, not cost estimates.
- **Sensitivity.** One-at-a-time variation of walking speed, maximum travel
  time and flood-depth slowdown.

## Worked example (synthetic union)

8 villages, 29,700 people; 5 shelters, 27,000 places; defaults above.

| Result | Value |
|---|---|
| People served | 27,000 of 29,700 (**90.9%**, capacity-bound — every shelter fills) |
| Mean travel time (served) | 38.2 min |
| Vulnerable villages served | 82.6% (**equity gap −8.3 points**) |
| Worst village | Charpara, 31.0% unserved |
| Monte Carlo mean served | 79.3% (P(served ≥ 80%) = 69%, mean unserved 6,161) |
| Best upgrade per lakh | Repair Shelter E (condition 0.70 → 0.97): +567 people, 47.3/lakh — ahead of expanding any shelter (44.4/lakh) and far ahead of building new |

The headline finding is the equity gap: even with vulnerability weighting,
the most vulnerable villages are served *less* than average because they are
farther from capacity and deeper in floodwater. Capacity near vulnerable
villages matters more than the weighting.

## Run it

```bash
python3 shelter.py                      # worked example + Monte Carlo + ranking
python3 -m unittest test_shelter -v     # 13 tests
```

Or open `index.html` — scenario buttons (normal monsoon / severe flood /
shelter closed / all expanded), sliders for speed, max travel time and
flood slowdown, catchment map, shelter loads, Monte Carlo histogram,
assignment table, intervention ranking and sensitivity bars. No build step,
no dependencies.

## Files

| File | What |
|---|---|
| `index.html` | Interactive demo (warm cream/terracotta, same optimiser in JS) |
| `shelter.py` | Python model: min-cost flow, Monte Carlo, interventions, sensitivity |
| `test_shelter.py` | 13 unit tests, incl. the greedy-fails reservation case and RNG parity |
| `synthetic_union.csv` | The synthetic sample villages and shelters |
| `LICENSE` | MIT |

## Limitations

- Straight-line distance is a screen, not a route. Real planning needs road /
  boat networks, embankment breach locations, and how routes flood over time.
- One flood depth per village; no hydrograph, warning lead time, or
  staged-evacuation dynamics.
- Shelter capacity is a single number — floor level vs flood level, WASH,
  livestock space, accessibility and gender-segregated space all matter and
  are not modelled.
- Vulnerability is a single 0–1 score supplied by the user; how it is built
  (age, disability, poverty, housing) is a policy choice, not a calculation.
- People are divisible in the flow model; household integrity and social
  grouping are ignored.
- Intervention costs are illustrative. Replace them with local estimates
  before using the ranking for any real budget.

## Licence

MIT — see `LICENSE`.
