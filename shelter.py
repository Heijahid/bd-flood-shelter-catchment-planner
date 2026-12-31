"""Bangladesh flood-shelter catchment planner (screening / planning aid).

Assigns village population to flood/cyclone shelters as a capacitated
transportation problem, solved exactly (for the stated linear objective)
with a min-cost flow algorithm (successive shortest augmenting paths).

Objective: minimise sum over people of priority_weight * effective_minutes,
where priority_weight = 1 + 0.6 * vulnerability, so a vulnerable village
is served first when capacity is scarce. People who cannot be placed within
the maximum travel time go to a dummy "unserved" sink at a large penalty,
which makes the optimiser trade travel time against leaving people out.

All bundled data are SYNTHETIC and illustrative. This is a planning screen,
not an evacuation order and not a substitute for local administration,
BWDB/FFWC flood forecasts, or on-the-ground route knowledge.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

# ---------------------------------------------------------------- data model


@dataclass
class Village:
    name: str
    population: int
    x_km: float
    y_km: float
    flood_depth_m: float      # expected water depth on the way out / at home
    vulnerability: float      # 0..1 (elderly, children, disability, poverty...)


@dataclass
class Shelter:
    name: str
    capacity: int
    x_km: float
    y_km: float
    condition: float          # 0..1 reliability of being open & usable


@dataclass
class Params:
    walking_speed_kmh: float = 3.2     # wading / crowded-road pace
    max_travel_min: float = 75.0       # beyond this a shelter is not reachable
    flood_penalty_per_m: float = 0.35  # travel time multiplier per metre depth
    unserved_penalty_min: float = 160.0
    vulnerability_weight: float = 0.6


# Synthetic example: a haor-like union of 8 villages and 5 shelters.
# Total demand 29,700 people; total shelter capacity 27,000.
SAMPLE_VILLAGES = [
    Village("Charpara",     4200, 1.2, 7.8, 1.1, 0.82),
    Village("Notun Bazar",  3600, 3.0, 6.2, 0.7, 0.55),
    Village("Haorpara",     5100, 5.4, 8.6, 1.4, 0.90),
    Village("Majhighat",    2800, 7.8, 6.8, 0.9, 0.64),
    Village("Dakkhin Char", 3900, 2.2, 3.4, 1.2, 0.78),
    Village("Schoolpara",   3100, 5.0, 4.2, 0.5, 0.48),
    Village("Nodirpar",     4600, 8.6, 3.8, 1.0, 0.71),
    Village("Uttar Beel",   2400, 6.6, 1.6, 0.8, 0.60),
]

SAMPLE_SHELTERS = [
    Shelter("Shelter A (school)", 6500, 2.6, 6.8, 0.92),
    Shelter("Shelter B (college)", 5500, 5.8, 7.4, 0.85),
    Shelter("Shelter C (madrasa)", 4800, 7.4, 5.2, 0.78),
    Shelter("Shelter D (school)", 6000, 4.2, 3.0, 0.90),
    Shelter("Shelter E (union office)", 4200, 8.2, 2.2, 0.70),
]

# Candidate sites for a possible new shelter (synthetic, illustrative cost).
CANDIDATE_SITES = [
    Shelter("New site West (Charpara road)", 4000, 1.5, 5.0, 0.95),
    Shelter("New site North (Haorpara)",    4000, 6.2, 8.8, 0.95),
    Shelter("New site South (beel edge)",   4000, 4.6, 1.0, 0.95),
]


def effective_minutes(v: Village, s: Shelter, p: Params,
                      travel_multiplier: float = 1.0,
                      depth_scale: float = 1.0) -> float:
    """Straight-line distance slowed by flood depth on the route."""
    dist = math.hypot(v.x_km - s.x_km, v.y_km - s.y_km)
    base = dist / p.walking_speed_kmh * 60.0
    return base * (1.0 + p.flood_penalty_per_m * v.flood_depth_m * depth_scale) \
        * travel_multiplier


def priority_weight(v: Village, p: Params) -> float:
    return 1.0 + p.vulnerability_weight * v.vulnerability


# ------------------------------------------------------------ min-cost flow


class _Edge:
    __slots__ = ("to", "rev", "cap", "cost")

    def __init__(self, to, rev, cap, cost):
        self.to, self.rev, self.cap, self.cost = to, rev, cap, cost


def _min_cost_flow(graph, source, sink, max_flow):
    """Successive shortest paths (Dijkstra + potentials). Costs >= 0 on
    forward edges; potentials keep reduced costs non-negative."""
    n = len(graph)
    potential = [0.0] * n
    flow = 0
    cost = 0.0
    INF = float("inf")
    while flow < max_flow:
        dist = [INF] * n
        prev_node = [-1] * n
        prev_edge = [-1] * n
        dist[source] = 0.0
        used = [False] * n
        for _ in range(n):  # O(n^2) Dijkstra, n is tiny
            u, best = -1, INF
            for i in range(n):
                if not used[i] and dist[i] < best:
                    u, best = i, dist[i]
            if u < 0:
                break
            used[u] = True
            for ei, e in enumerate(graph[u]):
                if e.cap > 0:
                    nd = dist[u] + e.cost + potential[u] - potential[e.to]
                    if nd < dist[e.to] - 1e-12:
                        dist[e.to] = nd
                        prev_node[e.to] = u
                        prev_edge[e.to] = ei
        if dist[sink] == INF:
            break
        for i in range(n):
            if dist[i] < INF:
                potential[i] += dist[i]
        add = max_flow - flow
        v = sink
        while v != source:
            add = min(add, graph[prev_node[v]][prev_edge[v]].cap)
            v = prev_node[v]
        v = sink
        while v != source:
            e = graph[prev_node[v]][prev_edge[v]]
            e.cap -= add
            graph[v][e.rev].cap += add
            cost += add * e.cost
            v = prev_node[v]
        flow += add
    return flow, cost


@dataclass
class Assignment:
    village: str
    shelter: str
    people: int
    minutes: float


@dataclass
class PlanResult:
    total_population: int
    served: int
    unserved: int
    served_pct: float
    mean_minutes_served: float          # population-weighted, served only
    vulnerable_served_pct: float        # villages with vulnerability >= 0.75
    equity_gap_pct: float               # vulnerable served% - overall served%
    worst_village: str
    worst_village_unserved_pct: float
    assignments: list = field(default_factory=list)
    shelter_loads: list = field(default_factory=list)   # (name, load, capacity)
    village_unserved: list = field(default_factory=list)  # (name, unserved, pop)


def plan(villages, shelters, params: Params = Params(),
         travel_multiplier: float = 1.0, depth_scale: float = 1.0,
         capacities=None) -> PlanResult:
    """Optimal capacitated assignment for the stated linear objective."""
    if not villages:
        raise ValueError("at least one village is required")
    if params.walking_speed_kmh <= 0:
        raise ValueError("walking speed must be positive")
    caps = list(capacities) if capacities is not None else [s.capacity for s in shelters]
    nv, ns = len(villages), len(shelters)
    # nodes: 0 source, 1..nv villages, nv+1..nv+ns shelters, dummy, sink
    dummy = nv + ns + 1
    sink = dummy + 1
    graph = [[] for _ in range(sink + 1)]

    def add_edge(u, v, cap, cost):
        graph[u].append(_Edge(v, len(graph[v]), cap, cost))
        graph[v].append(_Edge(u, len(graph[u]) - 1, 0, -cost))

    total = sum(v.population for v in villages)
    for i, v in enumerate(villages):
        add_edge(0, 1 + i, v.population, 0.0)
        # unserved sink, penalised by priority so vulnerable are left last
        add_edge(1 + i, dummy, v.population,
                 params.unserved_penalty_min * priority_weight(v, params))
    for j in range(ns):
        add_edge(nv + 1 + j, sink, max(0, int(caps[j])), 0.0)
    add_edge(dummy, sink, total, 0.0)

    edge_ref = {}  # (i, j) -> (node, edge index, minutes, initial cap)
    for i, v in enumerate(villages):
        for j, s in enumerate(shelters):
            minutes = effective_minutes(v, s, params, travel_multiplier, depth_scale)
            if minutes <= params.max_travel_min:
                node = 1 + i
                edge_ref[(i, j)] = (node, len(graph[node]), minutes, v.population)
                add_edge(node, nv + 1 + j, v.population,
                         minutes * priority_weight(v, params))

    flow, _ = _min_cost_flow(graph, 0, sink, total)
    assert flow == total  # dummy sink guarantees feasibility

    assignments, loads = [], [0] * ns
    served_by_village = [0] * nv
    weighted_minutes = 0.0
    for (i, j), (node, ei, minutes, cap0) in sorted(edge_ref.items()):
        sent = cap0 - graph[node][ei].cap
        if sent > 0:
            assignments.append(Assignment(villages[i].name, shelters[j].name,
                                          sent, minutes))
            loads[j] += sent
            served_by_village[i] += sent
            weighted_minutes += sent * minutes
    served = sum(served_by_village)
    unserved = total - served
    vuln_pop = sum(v.population for v in villages if v.vulnerability >= 0.75)
    vuln_served = sum(served_by_village[i] for i, v in enumerate(villages)
                      if v.vulnerability >= 0.75)
    village_unserved = [(v.name, v.population - served_by_village[i], v.population)
                        for i, v in enumerate(villages)]
    worst = max(village_unserved, key=lambda t: t[1] / t[2] if t[2] else 0)
    served_pct = 100.0 * served / total if total else 0.0
    vuln_pct = 100.0 * vuln_served / vuln_pop if vuln_pop else served_pct
    return PlanResult(
        total_population=total, served=served, unserved=unserved,
        served_pct=served_pct,
        mean_minutes_served=weighted_minutes / served if served else 0.0,
        vulnerable_served_pct=vuln_pct,
        equity_gap_pct=vuln_pct - served_pct,
        worst_village=worst[0],
        worst_village_unserved_pct=100.0 * worst[1] / worst[2] if worst[2] else 0.0,
        assignments=assignments,
        shelter_loads=[(shelters[j].name, loads[j], int(caps[j])) for j in range(ns)],
        village_unserved=village_unserved,
    )


# ---------------------------------------------------------------- Monte Carlo


def _imul(a: int, b: int) -> int:
    """32-bit signed multiply, matching JavaScript Math.imul."""
    r = (a & 0xFFFFFFFF) * (b & 0xFFFFFFFF) & 0xFFFFFFFF
    return r - 0x100000000 if r >= 0x80000000 else r


class Mulberry32:
    """Seeded RNG identical to the JavaScript demo (Python/JS parity)."""

    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFF

    def next(self) -> float:
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.state
        t = _imul(t ^ (t >> 15), t | 1) & 0xFFFFFFFF
        t ^= (t + (_imul(t ^ (t >> 7), t | 61) & 0xFFFFFFFF)) & 0xFFFFFFFF
        t &= 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    def gaussian(self) -> float:
        u1 = max(self.next(), 1e-12)
        u2 = self.next()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


@dataclass
class MonteCarloResult:
    trials: int
    mean_served_pct: float
    p_served_at_least_80: float
    mean_unserved: float
    p10_served_pct: float
    p90_served_pct: float
    served_pct_samples: list = field(default_factory=list)


def monte_carlo(villages, shelters, params: Params = Params(),
                trials: int = 400, seed: int = 20261231) -> MonteCarloResult:
    """Uncertainty: a shelter may be closed (prob. grows as condition falls),
    usable capacity is 85-100% of nominal, flood depth and travel time vary."""
    rng = Mulberry32(seed)
    samples, unserved_samples = [], []
    for _ in range(trials):
        caps = []
        for s in shelters:
            closed = rng.next() < (1.0 - s.condition) * 0.35
            usable = 0.85 + 0.15 * rng.next()
            caps.append(0 if closed else int(s.capacity * usable))
        depth_scale = 0.85 + 0.45 * rng.next()
        travel_multiplier = math.exp(0.18 * rng.gaussian())
        r = plan(villages, shelters, params, travel_multiplier, depth_scale, caps)
        samples.append(r.served_pct)
        unserved_samples.append(r.unserved)
    ordered = sorted(samples)
    def pct(q):
        return ordered[min(trials - 1, max(0, int(q * trials)))]
    return MonteCarloResult(
        trials=trials,
        mean_served_pct=sum(samples) / trials,
        p_served_at_least_80=sum(1 for x in samples if x >= 80.0) / trials,
        mean_unserved=sum(unserved_samples) / trials,
        p10_served_pct=pct(0.10), p90_served_pct=pct(0.90),
        served_pct_samples=samples,
    )


# --------------------------------------------------------------- interventions


@dataclass
class Intervention:
    name: str
    cost_lakh_taka: float       # illustrative, editable assumption
    served_gain: int
    minutes_saved: float        # mean minutes saved per served person
    gain_per_lakh: float        # people newly served per lakh taka


def rank_interventions(villages, shelters, params: Params = Params(),
                       expand_by: int = 800) -> list:
    """Compare expanding / repairing existing shelters vs building new ones.
    Costs are illustrative planning assumptions, not estimates."""
    base = plan(villages, shelters, params)
    options = []
    for j, s in enumerate(shelters):
        grown = copy.deepcopy(shelters)
        grown[j].capacity += expand_by
        r = plan(villages, grown, params)
        options.append((f"Expand {s.name} by {expand_by}", 18.0, r))
        if s.condition < 0.97:
            fixed = copy.deepcopy(shelters)
            fixed[j].condition = 0.97
            # condition only bites in Monte Carlo; deterministic gain is 0,
            # so score repair by expected capacity recovered instead
            expected_gain = int(s.capacity * (0.97 - s.condition) * 0.5)
            grown2 = copy.deepcopy(shelters)
            grown2[j].capacity += expected_gain
            r2 = plan(villages, grown2, params)
            options.append((f"Repair {s.name} (condition {s.condition:.2f} -> 0.97)",
                            12.0, r2))
    for site in CANDIDATE_SITES:
        r = plan(villages, shelters + [site], params)
        options.append((f"Build {site.name} (capacity {site.capacity})", 140.0, r))
    ranked = []
    for name, cost, r in options:
        gain = r.served - base.served
        ranked.append(Intervention(
            name=name, cost_lakh_taka=cost, served_gain=gain,
            minutes_saved=base.mean_minutes_served - r.mean_minutes_served,
            gain_per_lakh=gain / cost if cost else 0.0))
    ranked.sort(key=lambda x: (-x.gain_per_lakh, -x.minutes_saved))
    return ranked


def sensitivity(villages, shelters, params: Params = Params()) -> list:
    """One-at-a-time sensitivity of served % to the three main assumptions."""
    rows = []
    for label, kwargs in [
        ("Walking speed -20%", {"walking_speed_kmh": params.walking_speed_kmh * 0.8}),
        ("Walking speed +20%", {"walking_speed_kmh": params.walking_speed_kmh * 1.2}),
        ("Max travel 60 min", {"max_travel_min": 60.0}),
        ("Max travel 90 min", {"max_travel_min": 90.0}),
        ("Flood penalty x1.5", {"flood_penalty_per_m": params.flood_penalty_per_m * 1.5}),
        ("Flood penalty x0.5", {"flood_penalty_per_m": params.flood_penalty_per_m * 0.5}),
    ]:
        p = Params(**{**params.__dict__, **kwargs})
        rows.append((label, plan(villages, shelters, p).served_pct))
    return rows


if __name__ == "__main__":
    result = plan(SAMPLE_VILLAGES, SAMPLE_SHELTERS)
    print(f"Population {result.total_population}  served {result.served} "
          f"({result.served_pct:.1f}%)  unserved {result.unserved}")
    print(f"Mean travel (served) {result.mean_minutes_served:.1f} min; "
          f"vulnerable served {result.vulnerable_served_pct:.1f}% "
          f"(equity gap {result.equity_gap_pct:+.1f} pts)")
    print(f"Worst village: {result.worst_village} "
          f"({result.worst_village_unserved_pct:.1f}% unserved)")
    for a in result.assignments:
        print(f"  {a.village:14s} -> {a.shelter:26s} {a.people:5d} people  {a.minutes:5.1f} min")
    for name, load, cap in result.shelter_loads:
        print(f"  load {name:26s} {load:5d} / {cap}")
    mc = monte_carlo(SAMPLE_VILLAGES, SAMPLE_SHELTERS)
    print(f"Monte Carlo ({mc.trials} trials): mean served {mc.mean_served_pct:.1f}%, "
          f"P(served >= 80%) = {mc.p_served_at_least_80:.1%}, "
          f"mean unserved {mc.mean_unserved:.0f}")
    print("Interventions (illustrative costs), best people-served per lakh first:")
    for iv in rank_interventions(SAMPLE_VILLAGES, SAMPLE_SHELTERS)[:5]:
        print(f"  {iv.name:55s} +{iv.served_gain:5d} people  "
              f"{iv.gain_per_lakh:6.1f}/lakh  minutes saved {iv.minutes_saved:+.1f}")
