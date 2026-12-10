"""Team-based CSP allocation with branch and bound."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable
from itertools import combinations
from src.duty import skills, on_duty, covers_shift

DEFAULT_PRIORITY_WEIGHTS = {"Critical": 10.0, "High": 10.0, "Medium": 3.0, "Low": 1.0}
DEFAULT_MAX_NODES = 200_000
_EPS = 1e-9

# Reasons why an incident gets no responder in a round (used in statistics.txt).
NO_CAPABLE_RESPONDER = "no_capable_responder"   # nobody in the scenario has the capability
ALL_BUSY = "all_busy"                           # capable responders are busy / used elsewhere
UNREACHABLE = "unreachable"                     # no usable route to the incident
TOO_LATE = "too_late"                           # reachable, but only after the deadline


@dataclass
class Assignment:
    """One responder -> incident assignment (one entry of plan.json)."""

    responder_id: str
    incident_id: str
    path: list[str]
    start_time: float        # simulation time at which the responder departs
    arrival_time: float      # start_time + expected travel time
    response_time: float     # arrival_time - incident timestamp
    busy_until: float        # arrival_time + time_required
    cost: float = 0.0        # priority-weighted response time (objective contribution)
    threshold_used: float = 0.5  # P(Blocked) threshold with which the route was found

    def to_plan_entry(self) -> dict[str, Any]:
        return {
            "responder_id": self.responder_id,
            "incident_id": self.incident_id,
            "path": list(self.path),
            "time": self.start_time,
        }


@dataclass
class Unassigned:
    incident_id: str
    reason: str


@dataclass
class AllocationResult:
    assignments: list[Assignment] = field(default_factory=list)
    unassigned: list[Unassigned] = field(default_factory=list)
    optimal: bool = True      # False if the node limit stopped the search early
    nodes: int = 0            # search nodes visited


@dataclass
class _Option:
    responder_id: str
    route: Any                # RouteResult
    response_time: float


@dataclass
class _Team:
    ids: frozenset[str]
    members: tuple[_Option, ...]
    response_time: float


def _weight(incident: dict, weights: dict[str, float]) -> float:
    return float(weights[incident["priority"]])


def allocate(
    incidents: list[dict[str, Any]],
    responders: list[dict[str, Any]],
    planner,
    now: float,
    priority_weights: dict[str, float] | None = None,
    max_nodes: int = DEFAULT_MAX_NODES,
    *,
    priority_selector: Callable[[], dict[str, float]] | None = None,
) -> AllocationResult:
    weights = dict(DEFAULT_PRIORITY_WEIGHTS)
    if priority_weights:
        weights.update(priority_weights)

    free = [r for r in responders if r["free_at"] <= now + _EPS and on_duty(r, now)]
    roster = {r["responder_id"]: r for r in responders}
    unassigned: dict[str, str] = {}
    options: dict[str, list[_Team]] = {}

    # ---- hard unary constraints -> domains
    for incident in incidents:
        iid = incident["incident_id"]
        capability = skills(incident["required_capability"])

        if not capability <= set().union(*(skills(r["capabilities"]) for r in responders)):
            unassigned[iid] = NO_CAPABLE_RESPONDER
            continue
        capable_free = [r for r in free if capability & skills(r["capabilities"])]
        if not capability <= set().union(*(skills(r["capabilities"]) for r in capable_free)):
            unassigned[iid] = ALL_BUSY
            continue

        found: list[_Option] = []
        any_route = False
        for r in capable_free:
            route = planner.route(r["location"], incident["location"], now)
            if (route is not None and route.arrival_time > incident["deadline"] + _EPS
                    and route.arrival_time <= incident["deadline"] + 2.0
                    and hasattr(planner, "route_before_deadline")):
                route = planner.route_before_deadline(
                    r["location"], incident["location"], now, incident["deadline"])
            if route is None:
                continue
            any_route = True
            if route.arrival_time <= incident["deadline"] + _EPS:
                found.append(_Option(r["responder_id"], route,
                                     route.arrival_time - incident["timestamp"]))
        teams = []
        for size in range(1, min(len(capability), len(found)) + 1):
            for team in combinations(found, size):
                ids = frozenset(o.responder_id for o in team)
                if any(t.ids <= ids for t in teams):
                    continue
                if not capability <= set().union(*(skills(roster[r]["capabilities"]) for r in ids)):
                    continue
                arrival = max(o.route.arrival_time for o in team)
                end = arrival + incident["time_required"]
                if all(covers_shift(roster[r], now, end) for r in ids):
                    teams.append(_Team(ids, team, arrival - incident["timestamp"]))
        if teams:
            options[iid] = sorted(teams, key=lambda t: (t.response_time, len(t.ids), sorted(t.ids)))
        else:
            unassigned[iid] = ALL_BUSY if found else (TOO_LATE if any_route else UNREACHABLE)

    # Select a strategy only when at least one feasible team exists.
    # Priority weights affect the search objective, not the hard constraints.
    if options and priority_selector is not None:
        weights.update(priority_selector())

    # ---- search: variable ordering
    by_id = {i["incident_id"]: i for i in incidents}
    order = sorted(
        options,
        key=lambda iid: (-_weight(by_id[iid], weights), len(options[iid]),
                         by_id[iid]["deadline"], iid),
    )

    def cost_of(iid: str, option: _Team) -> float:
        return _weight(by_id[iid], weights) * option.response_time

    # lower bound on the cost of serving incident k..end (each at its fastest option)
    n = len(order)
    suffix_weight = [0.0] * (n + 1)
    suffix_cost = [0.0] * (n + 1)
    for k in range(n - 1, -1, -1):
        iid = order[k]
        suffix_weight[k] = suffix_weight[k + 1] + _weight(by_id[iid], weights)
        suffix_cost[k] = suffix_cost[k + 1] + cost_of(iid, options[iid][0])

    # ---- greedy baseline (also the fallback if the node limit is reached)
    best_choice: dict[str, _Team] = {}
    used: set[str] = set()
    for iid in order:
        for option in options[iid]:
            if not (option.ids & used):
                best_choice[iid] = option
                used.update(option.ids)
                break
    best_score = (
        sum(_weight(by_id[i], weights) for i in best_choice),
        -sum(cost_of(i, o) for i, o in best_choice.items()),
    )

    # ---- backtracking with branch and bound
    nodes = 0
    optimal = True
    current: dict[str, _Team] = {}
    used = set()

    def search(k: int, served: float, cost: float) -> None:
        nonlocal best_choice, best_score, nodes, optimal
        if nodes >= max_nodes:
            optimal = False
            return
        nodes += 1

        if (served + suffix_weight[k], -(cost + suffix_cost[k])) <= best_score:
            return                                   # cannot beat the best solution
        if k == n:
            best_score = (served, -cost)
            best_choice = dict(current)
            return

        iid = order[k]
        for option in options[iid]:
            if option.ids & used:
                continue
            used.update(option.ids)
            current[iid] = option
            search(k + 1, served + _weight(by_id[iid], weights),
                   cost + cost_of(iid, option))
            del current[iid]
            used.difference_update(option.ids)
        search(k + 1, served, cost)                  # leave this incident unassigned

    search(0, 0.0, 0.0)

    # ---- build the result
    assignments: list[Assignment] = []
    for iid in order:
        option = best_choice.get(iid)
        if option is None:
            unassigned[iid] = ALL_BUSY               # capable responders went to others
            continue
        incident = by_id[iid]
        for member in option.members:
            assignments.append(Assignment(
                responder_id=member.responder_id, incident_id=iid,
                path=list(member.route.path), start_time=now,
                arrival_time=member.route.arrival_time,
                response_time=member.response_time,
                busy_until=incident["timestamp"] + option.response_time + incident["time_required"],
                cost=cost_of(iid, option) / len(option.members),
                threshold_used=member.route.threshold_used,
            ))

    return AllocationResult(
        assignments=assignments,
        unassigned=[Unassigned(i, r) for i, r in sorted(unassigned.items())],
        optimal=optimal,
        nodes=nodes,
    )