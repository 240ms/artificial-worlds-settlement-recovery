"""Plan supply trips with a fixed or personally learned route forecast."""

from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache

from ..world import Position
from .recovery_world import FitPlate, Site
from .settlement import Action, Event, Intent, Observation
from .terrain_edits import neighbors

INITIAL_RELIABILITY = 0.75
UPDATE_WEIGHT = 0.45
HISTORY = 6


class Mode(StrEnum):
    FIXED = "fixed"
    LEARNED = "learned"
    FROZEN = "frozen"


class Route(StrEnum):
    LOCAL = "local food"
    DETOUR = "ford"
    BRIDGE = "plate"


@dataclass(frozen=True)
class Option:
    route: Route
    cost_per_unit: float
    steps: int
    expected_food: int


@dataclass(frozen=True)
class Decision:
    intent: Intent
    route: Route | None
    reason: str
    confidence: float
    successes: int
    failures: int
    options: tuple[Option, ...] = ()
    sample: bool | None = None


@dataclass
class Trip:
    route: Route
    open_seen: bool
    collected: bool = False
    returning: bool = False


@lru_cache(maxsize=16384)
def path(
    land: frozenset[Position], start: Position, goal: Position
) -> tuple[Position, ...] | None:
    if start == goal:
        return ()
    if goal not in land:
        return None
    queue: deque[tuple[Position, tuple[Position, ...]]] = deque([(start, ())])
    seen = {start}
    while queue:
        pos, prefix = queue.popleft()
        for other in neighbors(pos):
            if other not in land or other in seen:
                continue
            steps = (*prefix, other)
            if other == goal:
                return steps
            seen.add(other)
            queue.append((other, steps))
    return None


class Brain:
    def __init__(self) -> None:
        self.trip: Trip | None = None
        self.evidence: deque[bool] = deque(maxlen=HISTORY)
        self.land: dict[Position, bool] = {}
        self.recording = True

    def outcome(self, events: tuple[Event, ...], actor: int) -> None:
        if self.trip is not None and any(
            e.kind == "foraged" and e.person == actor for e in events
        ):
            self.trip.collected = True
            self.trip.returning = True

    def probability(self, mode: Mode) -> float:
        probability = INITIAL_RELIABILITY
        if mode is not Mode.FIXED:
            for outcome in self.evidence:
                probability += UPDATE_WEIGHT * (outcome - probability)
        return probability

    def observe_trip(
        self, obs: Observation, site: Site
    ) -> tuple[bool, bool, bool | None]:
        visible = {tile.position: tile for tile in obs.nearby}
        self.land.update((pos, tile.terrain.walkable) for pos, tile in visible.items())
        observed = visible.get(site.deck)
        opened = self.land.get(site.deck, False)
        lost = False
        sample = None
        if self.trip is not None:
            current = self.trip
            if current.route is Route.BRIDGE:
                lost = observed is not None and current.open_seen and not opened
                current.open_seen |= opened
            complete = current.returning and obs.person.position == obs.person.home
            if lost or complete:
                if current.route is Route.BRIDGE and (lost or current.collected):
                    sample = not lost
                    if self.recording:
                        self.evidence.append(sample)
                self.trip = (
                    Trip(Route.DETOUR, False, current.collected, current.returning)
                    if lost and obs.person.position[0] > site.deck[0]
                    else None
                )
        return opened, lost, sample

    def choose(self, obs: Observation, site: Site, mode: Mode) -> Decision:
        opened, lost, sample = self.observe_trip(obs, site)
        person = obs.person
        pos, home = person.position, person.home
        tiles = {tile.position: tile for tile in obs.nearby}
        probability = self.probability(mode)
        good, bad = sum(self.evidence), len(self.evidence) - sum(self.evidence)
        options: tuple[Option, ...] = ()

        def decision(intent: Intent, reason: str) -> Decision:
            return Decision(
                intent,
                self.trip.route if self.trip else None,
                reason,
                probability,
                good,
                bad,
                options,
                sample,
            )

        if pos == home and tiles[home].store and person.food <= 2:
            return decision(Intent(Action.WITHDRAW), "low rations at the reserve")
        if pos == home and person.food >= 7 and tiles[home].store < 8:
            return decision(Intent(Action.DEPOSIT), "bank carried food for later meals")
        if pos == home and person.food >= 10:
            return decision(Intent(Action.WAIT), "enough personal food to wait")

        ordinary = frozenset(p for p, walkable in self.land.items() if walkable) - {
            site.deck
        }
        hypothetical = (ordinary - {site.ford}) | {site.deck}
        if self.trip is None:
            choices = []
            detour = path(ordinary, pos, site.far_source)
            back_by_ford = path(ordinary, site.far_source, home)
            for route, goal, land in (
                (Route.LOCAL, site.local_source, ordinary),
                (Route.DETOUR, site.far_source, ordinary),
                (Route.BRIDGE, site.far_source, hypothetical),
            ):
                road = path(land, pos, goal)
                back = path(land, goal, home)
                stock = tiles[goal].food if goal in tiles else 0
                if road is None or back is None or stock == 0:
                    continue
                if route is Route.BRIDGE and (
                    detour is None
                    or back_by_ford is None
                    or (not opened and pos[0] > site.deck[0])
                ):
                    continue
                food = min(stock, 3 if route is Route.LOCAL else 8)
                steps = len(road) + len(back) + 2
                estimate = float(steps)
                if (
                    route is Route.BRIDGE
                    and detour is not None
                    and back_by_ford is not None
                ):
                    # An interrupted trip can still require the replacement
                    # round trip. This exposes the cost of committing too soon.
                    estimate += (1 - probability) * (len(detour) + len(back_by_ford))
                    estimate += 0 if opened else 3
                choices.append(Option(route, round(estimate / food, 6), steps, food))
            options = tuple(sorted(choices, key=lambda o: (o.cost_per_unit, o.route)))
            if options:
                self.trip = Trip(options[0].route, opened)

        if self.trip is None:
            return decision(Intent(Action.WAIT), "no observed reachable supply")
        route = self.trip.route
        returning = self.trip.returning
        goal = site.local_source if route is Route.LOCAL else site.far_source
        land = hypothetical if route is Route.BRIDGE else ordinary
        if route is Route.BRIDGE and not opened:
            if pos == site.bank:
                return decision(FitPlate(Action.WAIT), "fit the recovered plate")
            road = path(ordinary, pos, site.bank)
        elif (
            pos == goal
            and tiles[goal].food
            and person.food < (12 if route is not Route.LOCAL else 7)
        ):
            return decision(Intent(Action.FORAGE), "gather food at the chosen source")
        elif pos == goal and not returning:
            # There is no stock left, or the actor already has ample reserves.
            self.trip.returning = returning = True
            road = path(land, pos, home)
        else:
            road = path(land, pos, home if returning else goal)

        if road:
            note = (
                "plate lost; switch to a legal supply route"
                if lost
                else "return home with supplies"
                if returning
                else "go to the selected source"
            )
            return decision(Intent(Action.MOVE, road[0]), note)
        # Re-evaluate the blocked plan from a fresh local observation next tick.
        self.trip = None
        return decision(Intent(Action.WAIT), "no legal next step in current view")
