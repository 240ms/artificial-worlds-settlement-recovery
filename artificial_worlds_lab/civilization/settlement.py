"""Headless rules for the Civilization settlement scenario."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum

from ..world import Position
from .actions import distance, height_reachable
from .landscape import Landscape, Terrain
from .resources import CARDINAL_STEPS

VERSION = "civilization-settlement-v1"


class Action(StrEnum):
    WAIT = "wait"
    MOVE = "move"
    FORAGE = "forage"
    DEPOSIT = "deposit"
    WITHDRAW = "withdraw"
    GATHER = "gather"
    BUILD = "build"
    BIRTH = "birth"
    RELOCATE = "relocate"
    BUILD_STORE = "build_store"
    SOW = "sow"
    HARVEST = "harvest"


@dataclass(frozen=True)
class Intent:
    action: Action
    target: Position | None = None
    partner: int | None = None


@dataclass(frozen=True)
class Rules:
    ticks_per_day: int = 4
    meal_interval: int = 4
    food_capacity: int = 8
    forage_amount: int = 3
    maturity: int = 16
    birth_cost: int = 2
    birth_interval: int = 32
    lifespan: int = 124
    starvation: int = 4
    shelter_timber: int = 4
    exposed_interval: int = 5
    renewal_interval: int = 3
    lean_start: int = 37
    lean_end: int = 77
    sight: int = 8


@dataclass(frozen=True)
class Person:
    id: int
    position: Position
    home: Position
    age: int
    food: int
    parents: tuple[int, ...] = ()
    timber: int = 0
    hunger: int = 0
    exposure: int = 0
    next_birth: int = 0


@dataclass(frozen=True)
class FoodPatch:
    capacity: int
    renewal: int
    lean_renewal: int = 0


@dataclass(frozen=True)
class LocalTile:
    position: Position
    terrain: Terrain
    elevation: int
    food: int
    timber: int
    store: int
    shelter: int


@dataclass(frozen=True)
class Neighbor:
    id: int
    position: Position
    home: Position
    ready_for_birth: bool


@dataclass(frozen=True)
class Observation:
    tick: int
    person: Person
    nearby: tuple[LocalTile, ...]
    neighbors: tuple[Neighbor, ...]
    lean: bool


@dataclass(frozen=True)
class Event:
    tick: int
    kind: str
    position: Position | None = None
    person: int | None = None
    amount: int = 0
    detail: str = ""
    related: tuple[int, ...] = ()


def unrelated_for_birth(person: Person, partner: Person) -> bool:
    """Keep parents, children, and siblings out of the first birth rule."""
    return (
        person.id != partner.id
        and person.id not in partner.parents
        and partner.id not in person.parents
        and set(person.parents).isdisjoint(partner.parents)
    )


def walkable_neighbors(landscape: Landscape, origin: Position) -> tuple[Position, ...]:
    floor = landscape.tile_at(origin)
    if floor is None or not floor.walkable:
        return ()
    x, y = origin
    return tuple(
        target
        for dx, dy in CARDINAL_STEPS
        if (tile := landscape.tile_at(target := (x + dx, y + dy))) is not None
        and tile.walkable
        and height_reachable(floor.elevation, tile.elevation)
    )


class Settlement:
    """Resolve local intents and produce the events used by analysis and replay."""

    def __init__(
        self,
        landscape: Landscape,
        founders: tuple[Person, ...],
        patches: Mapping[Position, FoodPatch],
        timber: Mapping[Position, int],
        *,
        seasonal: bool = True,
        rules: Rules = Rules(),
    ) -> None:
        self.landscape = landscape
        self.rules = rules
        self.seasonal = seasonal
        self.tick = 0
        self.people = {person.id: person for person in founders}
        if len(self.people) != len(founders) or not founders:
            raise ValueError("Provide at least one founder with a unique ID.")
        if (
            min(
                rules.ticks_per_day,
                rules.meal_interval,
                rules.renewal_interval,
                rules.exposed_interval,
                rules.birth_interval,
                rules.birth_cost,
                rules.maturity,
                rules.sight,
                rules.starvation,
                rules.shelter_timber,
                rules.forage_amount,
            )
            < 1
        ):
            raise ValueError("Tick intervals must be positive.")
        if (
            rules.lifespan <= rules.maturity
            or rules.food_capacity < rules.birth_cost + 2
        ):
            raise ValueError(
                "Lifespan and food capacity must allow adulthood and birth."
            )
        if not 1 <= rules.lean_start < rules.lean_end:
            raise ValueError("The lean period must have a positive start and duration.")
        for person in founders:
            for position in (person.position, person.home):
                tile = landscape.tile_at(position)
                if tile is None or not tile.walkable:
                    raise ValueError("Founders and homes require walkable tiles.")
            if (
                not 0 <= person.food <= rules.food_capacity
                or min(person.age, person.timber) < 0
            ):
                raise ValueError("Founder age and stocks must be within legal bounds.")
        self.next_id = max(self.people) + 1
        self.patches = dict(patches)
        self.food = {position: patch.capacity for position, patch in patches.items()}
        self.timber = dict(timber)
        for position in self.food.keys() | self.timber.keys():
            tile = landscape.tile_at(position)
            if tile is None or not tile.walkable:
                raise ValueError("Surface resources require walkable tiles.")
        if any(
            min(patch.capacity, patch.renewal, patch.lean_renewal) < 0
            for patch in patches.values()
        ) or any(units < 0 for units in timber.values()):
            raise ValueError("Starting stocks and renewal must be nonnegative.")
        self.stores: dict[Position, int] = {}
        self.shelters: dict[Position, int] = {}
        self.initial_food, self.initial_timber = self.stock()

    def stock(self) -> tuple[int, int]:
        """Include every location a unit can occupy, including unfinished cover."""
        food = (
            sum(self.food.values())
            + sum(self.stores.values())
            + sum(person.food for person in self.people.values())
        )
        timber = (
            sum(self.timber.values())
            + sum(self.shelters.values())
            + sum(person.timber for person in self.people.values())
        )
        return food, timber

    def stock_delta(self, event: Event) -> tuple[int, int]:
        """External flows for the replay ledger; transfers leave totals unchanged."""
        if event.kind == "renewed":
            return event.amount, 0
        if event.kind in ("ate", "birth"):
            return -event.amount, 0
        return 0, 0

    def lean_at(self, tick: int) -> bool:
        return self.seasonal and self.rules.lean_start <= tick < self.rules.lean_end

    def covered(self, position: Position) -> bool:
        return self.shelters.get(position, 0) >= self.rules.shelter_timber

    def _ready(self, person: Person, tick: int) -> bool:
        return (
            person.age >= self.rules.maturity
            and person.food >= self.rules.birth_cost + 2
            and person.hunger == 0
            and person.next_birth <= tick
        )

    def observe(self, person_id: int) -> Observation:
        person = self.people[person_id]
        x, y = person.position
        radius = self.rules.sight
        nearby = []
        for ny in range(
            max(0, y - radius), min(y + radius + 1, self.landscape.settings.height)
        ):
            span = radius - abs(y - ny)
            for nx in range(
                max(0, x - span), min(x + span + 1, self.landscape.settings.width)
            ):
                pos = (nx, ny)
                tile = self.landscape.tiles[ny][nx]
                nearby.append(
                    LocalTile(
                        pos,
                        tile.terrain,
                        tile.elevation,
                        self.food.get(pos, 0),
                        self.timber.get(pos, 0),
                        self.stores.get(pos, 0),
                        self.shelters.get(pos, 0),
                    )
                )
        neighbors = tuple(
            Neighbor(
                other.id,
                other.position,
                other.home,
                self._ready(other, self.tick + 1)
                and unrelated_for_birth(person, other),
            )
            for other in self.people.values()
            if other.id != person_id
            and distance(person.position, other.position) <= radius
        )
        return Observation(
            self.tick + 1, person, tuple(nearby), neighbors, self.lean_at(self.tick + 1)
        )

    def step(self, intents: Mapping[int, Intent]) -> tuple[Event, ...]:
        """Resolve actions, births, meals and aging, then renew open food stocks."""
        tick = self.tick + 1
        lean = self.lean_at(tick)
        self.tick = tick
        events: list[Event] = []
        if lean != self.lean_at(tick - 1):
            events.append(Event(tick, "lean_started" if lean else "lean_ended"))
        ids = sorted(self.people)
        offset = (tick - 1) % max(len(ids), 1)
        # All choices were made before stepping. Rotation shares contention fairly.
        for person_id in ids[offset:] + ids[:offset]:
            intent = intents.get(person_id, Intent(Action.WAIT))
            if intent.action is Action.BIRTH:
                self._birth(person_id, intent, intents, events)
            else:
                self._act(person_id, intent, events)
        # Newborns use their starting rations from the following tick onward.
        for person_id in ids:
            self._live(person_id, lean, events)
        if tick % self.rules.renewal_interval == 0:
            for pos, patch in self.patches.items():
                rate = patch.lean_renewal if lean else patch.renewal
                grew = min(patch.capacity - self.food[pos], rate)
                if grew:
                    self.food[pos] += grew
                    events.append(Event(tick, "renewed", pos, amount=grew))
        return tuple(events)

    def _birth(
        self,
        person_id: int,
        intent: Intent,
        intents: Mapping[int, Intent],
        events: list[Event],
    ) -> None:
        person = self.people[person_id]
        partner_id = intent.partner
        partner = self.people.get(partner_id) if partner_id is not None else None
        response = intents.get(partner.id) if partner is not None else None
        if (
            partner is None
            or not unrelated_for_birth(person, partner)
            or response is None
            or response.action is not Action.BIRTH
            or response.partner != person_id
            or response.target is not None
            or (
                partner.position != person.position
                and partner.position
                not in walkable_neighbors(self.landscape, person.position)
            )
            or not self._ready(person, self.tick)
            or not self._ready(partner, self.tick)
        ):
            return
        parents = tuple(sorted((person.id, partner.id)))
        # Both adults spend reserves, and part of that food goes to the newborn.
        cost = self.rules.birth_cost
        for adult in (person, partner):
            self.people[adult.id] = replace(
                adult,
                food=adult.food - cost,
                next_birth=self.tick + self.rules.birth_interval,
            )
        child = Person(self.next_id, person.position, person.home, 0, cost, parents)
        self.people[child.id] = child
        self.next_id += 1
        events.append(
            Event(self.tick, "birth", child.position, child.id, cost, related=parents)
        )

    def _act(self, person_id: int, intent: Intent, events: list[Event]) -> None:
        person = self.people[person_id]
        pos = person.position
        action = intent.action
        if action is Action.WAIT:
            return
        if action is Action.MOVE:
            if intent.target in walkable_neighbors(self.landscape, pos):
                assert intent.target is not None
                self.people[person_id] = replace(person, position=intent.target)
                events.append(Event(self.tick, "moved", intent.target, person_id))
            return
        # Work and transfers happen at the actor's current tile.
        if intent.target is not None and intent.target != pos:
            return
        room = self.rules.food_capacity - person.food
        if action is Action.FORAGE and (
            count := min(self.food.get(pos, 0), room, self.rules.forage_amount)
        ):
            self.food[pos] -= count
            self.people[person_id] = replace(person, food=person.food + count)
            events.append(Event(self.tick, "foraged", pos, person_id, count))
        elif action is Action.WITHDRAW and (
            count := min(self.stores.get(pos, 0), room, 3)
        ):
            self.stores[pos] -= count
            self.people[person_id] = replace(person, food=person.food + count)
            events.append(Event(self.tick, "withdrew", pos, person_id, count))
        elif action is Action.DEPOSIT and self.covered(pos) and person.food > 3:
            count = min(3, person.food - 3)
            self.stores[pos] = self.stores.get(pos, 0) + count
            self.people[person_id] = replace(person, food=person.food - count)
            events.append(Event(self.tick, "deposited", pos, person_id, count))
        elif (
            action is Action.GATHER
            and person.age >= self.rules.maturity
            and not person.timber
            and self.timber.get(pos, 0)
        ):
            self.timber[pos] -= 1
            self.people[person_id] = replace(person, timber=1)
            events.append(Event(self.tick, "gathered", pos, person_id, 1))
        elif (
            action is Action.BUILD
            and person.age >= self.rules.maturity
            and person.timber
            and not self.covered(pos)
        ):
            tile = self.landscape.tile_at(pos)
            if tile is not None and tile.terrain is not Terrain.FORD:
                pieces = self.shelters.get(pos, 0) + 1
                self.shelters[pos] = pieces
                self.people[person_id] = replace(person, timber=person.timber - 1)
                events.append(Event(self.tick, "built", pos, person_id, 1))
                if self.covered(pos):
                    events.append(
                        Event(self.tick, "shelter_completed", pos, person_id, pieces)
                    )
        elif action is Action.RELOCATE and pos != person.home:
            self.people[person_id] = replace(person, home=pos)
            events.append(Event(self.tick, "relocated", pos, person_id))

    def _live(self, person_id: int, lean: bool, events: list[Event]) -> None:
        person = self.people[person_id]
        age = person.age + 1
        covered = self.covered(person.position)
        exposure = person.exposure
        ration = int(self.tick % self.rules.meal_interval == 0)
        if lean and covered:
            exposure = max(0, exposure - 1)
            events.append(Event(self.tick, "sheltered", person.position, person.id))
        elif lean:
            exposure += 1
            if exposure >= self.rules.exposed_interval:
                events.append(Event(self.tick, "exposed", person.position, person.id))
                exposure = 0
                ration += 1
        eaten = min(person.food, ration)
        hunger = (
            max(0, person.hunger - 1)
            if eaten == ration and ration
            else person.hunger + ration - eaten
        )
        updated = replace(
            person, age=age, food=person.food - eaten, hunger=hunger, exposure=exposure
        )
        if eaten:
            events.append(Event(self.tick, "ate", person.position, person.id, eaten))
        if age >= self.rules.lifespan or hunger >= self.rules.starvation:
            del self.people[person_id]
            # Food and timber stay in the world when their carrier dies.
            if updated.food:
                self.stores[person.position] = (
                    self.stores.get(person.position, 0) + updated.food
                )
            if updated.timber:
                self.timber[person.position] = (
                    self.timber.get(person.position, 0) + updated.timber
                )
            cause = "old age" if age >= self.rules.lifespan else "starvation"
            events.append(
                Event(self.tick, "death", person.position, person.id, detail=cause)
            )
            return
        self.people[person_id] = updated
        if age == self.rules.maturity:
            events.append(
                Event(
                    self.tick,
                    "adulthood",
                    person.position,
                    person.id,
                    related=person.parents,
                )
            )
