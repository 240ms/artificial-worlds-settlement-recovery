"""Opt-in settlement with an accountable crossing, food stores and founder turnover."""

from dataclasses import dataclass
from random import Random

from ..world import Position
from .coupled_substrate import CoupledSite, Face, Normal, Plate
from .excavation import Column
from .landscape import Landscape, LandscapeSettings, Terrain, Tile
from .settlement import Event, FoodPatch, Intent, Person, Rules, Settlement

MODEL = "civilization-settlement-recovery-v1"
SIDE = 12
CHANNEL = 5
PREFIX = 52
WINDOW = 68
END = PREFIX + WINDOW
RESIDENT_RULES = Rules(
    meal_interval=3,
    food_capacity=12,
    sight=16,
    lifespan=170,
    starvation=9,
    forage_amount=4,
)
LANES: dict[str, tuple[int, ...]] = {
    "short": (1, 2),
    "medium": (3, 4),
    "long": (5, 6),
}


@dataclass(frozen=True)
class Site:
    seed: int
    family: str
    home: Position
    deck: Position
    ford: Position
    local_source: Position
    far_source: Position
    near_capacity: int
    far_capacity: int
    pulses: tuple[int, ...]

    @property
    def bank(self) -> Position:
        return self.deck[0] - 1, self.deck[1]


def make_site(family: str, seed: int) -> Site:
    rng = Random(f"settlement-recovery-v1:{family}:{seed}")
    row = rng.choice((2, 3, 4))
    bypass = rng.choice(LANES[family])
    interval = rng.choice((5, 8, 14, 24))
    break_ticks = (PREFIX + 1, *range(PREFIX + 1 + interval, END, interval))
    return Site(
        seed,
        family,
        (2, row),
        (CHANNEL, row),
        (CHANNEL, row + bypass),
        (1, row + 1),
        (rng.choice((7, 8)), row),
        rng.choice((1, 2, 3)),
        rng.choice((13, 16, 19)),
        break_ticks,
    )


@dataclass(frozen=True)
class FitPlate(Intent):
    pass


class Village(Settlement):
    """The plate owns the crossing's passability; Settlement owns people and food."""

    def __init__(self, site: Site) -> None:
        self.site = site
        x, y = site.deck
        self.face = Face((x, y, 1), Normal.Z)
        self.structure = CoupledSite(
            {(x - 1, y): Column(1), (x, y): Column(-1), (x + 1, y): Column(1)},
            {},
            levels=range(-1, 2),
            plate=Plate(101),
        )
        self.pending_pulse = False
        terrain = tuple(
            tuple(
                Tile(
                    Terrain.FORD
                    if (x, y) == site.ford
                    else Terrain.WATER
                    if x == CHANNEL
                    else Terrain.LOWLAND
                )
                for x in range(SIDE)
            )
            for y in range(SIDE)
        )
        founders = (
            Person(1, site.bank, site.home, RESIDENT_RULES.lifespan - PREFIX, 10),
            Person(2, site.home, site.home, 20, 7),
            Person(3, (site.home[0] - 1, site.home[1]), site.home, 23, 8),
            Person(4, site.home, site.home, 27, 8),
        )
        super().__init__(
            Landscape(LandscapeSettings(SIDE, SIDE), terrain),
            founders,
            {
                site.local_source: FoodPatch(site.near_capacity, 1),
                site.far_source: FoodPatch(site.far_capacity, 5),
            },
            {},
            seasonal=False,
            rules=RESIDENT_RULES,
        )
        self.shelters[site.home] = self.rules.shelter_timber
        self.stores[site.home] = 4
        self.initial_food, self.initial_timber = self.stock()
        self.original_landscape = self.landscape

    @property
    def open(self) -> bool:
        return self.structure.standable(self.face.point)

    def sync_crossing(self) -> None:
        if not self.open:
            self.landscape = self.original_landscape
            return
        x, y = self.site.deck
        tiles = list(self.original_landscape.tiles)
        row = list(tiles[y])
        row[x] = Tile(Terrain.FORD)
        tiles[y] = tuple(row)
        self.landscape = Landscape(self.original_landscape.settings, tuple(tiles))

    def apply_weather(self) -> tuple[Event, ...]:
        """A prescribed disturbance can move the plate only while it is unoccupied."""
        when = self.tick + 1
        self.pending_pulse |= when in self.site.pulses and self.open
        if not self.pending_pulse or any(
            p.position == self.site.deck for p in self.people.values()
        ):
            return ()
        if not self.open:
            raise RuntimeError("Only a mounted plate can be displaced.")
        self.structure.face = None
        self.structure.verify()
        self.pending_pulse = False
        self.sync_crossing()
        return (Event(when, "plate_displaced", self.site.deck, amount=101),)

    def _act(self, person_id: int, intent: Intent, events: list[Event]) -> None:
        if not isinstance(intent, FitPlate):
            super()._act(person_id, intent, events)
            return
        person = self.people[person_id]
        if person.position != self.site.bank or person.age < self.rules.maturity:
            events.append(
                Event(
                    self.tick,
                    "mount_rejected",
                    person.position,
                    person_id,
                    detail="worker_is_out_of_reach",
                )
            )
            return
        self.structure.people[person_id] = (*person.position, 1)
        try:
            result = self.structure.attach(person_id, self.face)
        finally:
            del self.structure.people[person_id]
        self.structure.verify()
        if result.accepted:
            self.sync_crossing()
        events.append(
            Event(
                self.tick,
                "plate_mounted" if result.accepted else "mount_rejected",
                person.position,
                person_id,
                result.work,
                result.reason,
                (101,),
            )
        )
