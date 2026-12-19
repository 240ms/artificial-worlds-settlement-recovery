"""Make a repeatable landscape from separately controlled terrain and resources."""

from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from random import Random

from ..world import Position

GENERATOR_VERSION = "civilization-map-v2"
MAX_DIG_DEPTH = 3


class Terrain(StrEnum):
    WATER = "~"
    FORD = "+"
    LOWLAND = "."
    WOODLAND = "T"
    UPLAND = "^"

    @property
    def walkable(self) -> bool:
        return self is not Terrain.WATER


class FoodPattern(StrEnum):
    SPREAD = "spread"
    CLUSTERED = "clustered"


@dataclass(frozen=True)
class LandscapeSettings:
    width: int = 64
    height: int = 64
    food_pattern: FoodPattern = FoodPattern.SPREAD
    root_depth: int = 2

    def __post_init__(self) -> None:
        if min(self.width, self.height) < 12:
            raise ValueError("A landscape needs at least 12 tiles on each side.")
        if not 1 <= self.root_depth <= MAX_DIG_DEPTH:
            raise ValueError(f"Root depth must be from 1 to {MAX_DIG_DEPTH}.")


@dataclass(frozen=True)
class Tile:
    terrain: Terrain
    surface_food: int = 0
    root_depth: int | None = None
    loose_stone: int = 0
    elevation: int = 0

    @property
    def walkable(self) -> bool:
        return self.terrain.walkable

    @property
    def can_grow_crop(self) -> bool:
        return self.terrain in (Terrain.LOWLAND, Terrain.WOODLAND)


@dataclass(frozen=True)
class Landscape:
    settings: LandscapeSettings
    tiles: tuple[tuple[Tile, ...], ...]

    def tile_at(self, position: Position) -> Tile | None:
        x, y = position
        if 0 <= y < self.settings.height and 0 <= x < self.settings.width:
            return self.tiles[y][x]
        return None

    def land(self) -> Iterator[Position]:
        """Return traversable land coordinates in a stable order."""
        for y, row in enumerate(self.tiles):
            for x, tile in enumerate(row):
                if tile.walkable:
                    yield x, y


def _smooth_field(width: int, height: int, rng: Random) -> list[list[int]]:
    """Interpolate nearby samples so terrain appears in regions."""
    spacing = max(3, min(width, height) // 5)
    samples = [
        [rng.randrange(1001) for _ in range(width // spacing + 2)]
        for _ in range(height // spacing + 2)
    ]
    field: list[list[int]] = []
    for y in range(height):
        row, down = divmod(y, spacing)
        next_row = []
        for x in range(width):
            column, across = divmod(x, spacing)
            north = (
                samples[row][column] * (spacing - across)
                + samples[row][column + 1] * across
            )
            south = (
                samples[row + 1][column] * (spacing - across)
                + samples[row + 1][column + 1] * across
            )
            next_row.append((north * (spacing - down) + south * down) // spacing**2)
        field.append(next_row)
    return field


def _terrain(width: int, height: int, rng: Random) -> list[list[Terrain]]:
    elevation = _smooth_field(width, height, rng)
    moisture = _smooth_field(width, height, rng)
    river = rng.randrange(width // 3, 2 * width // 3)
    ford_y = rng.randrange(height // 3, 2 * height // 3)
    rows = []
    for y in range(height):
        row = []
        for x in range(width):
            if x == river:
                terrain = Terrain.FORD if y == ford_y else Terrain.WATER
            elif abs(x - river) <= 2 or (
                moisture[y][x] > 720 and elevation[y][x] < 500
            ):
                terrain = Terrain.LOWLAND
            elif elevation[y][x] > 550 + (moisture[y][x] - 500) // 4:
                terrain = Terrain.UPLAND
            else:
                terrain = Terrain.WOODLAND
            row.append(terrain)
        rows.append(row)
        river = min(3 * width // 4, max(width // 4, river + rng.choice((-1, 0, 0, 1))))
    return rows


def _sites(
    positions: list[Position], count: int, rng: Random, *, clustered: bool
) -> set[Position]:
    if not clustered:
        return set(rng.sample(positions, count))
    # Shuffle first so equally distant sites are selected without a map-edge bias.
    order = rng.sample(positions, len(positions))
    anchors = rng.sample(positions, min(12, max(1, count // 32)))

    def distance_to_cluster(position: Position) -> int:
        x, y = position
        return min(
            abs(x - center_x) + abs(y - center_y) for center_x, center_y in anchors
        )

    return set(sorted(order, key=distance_to_cluster)[:count])


def generate_landscape(world_seed: int, settings: LandscapeSettings) -> Landscape:
    root = Random(world_seed)
    terrain_rng, food_rng, deposit_rng, stone_rng = (
        Random(root.getrandbits(64)) for _ in range(4)
    )
    width, height = settings.width, settings.height
    terrain = _terrain(width, height, terrain_rng)
    # A ford connects the banks and stays clear of surface and buried food.
    sites = [
        (x, y)
        for y, row in enumerate(terrain)
        for x, tile in enumerate(row)
        if tile not in (Terrain.WATER, Terrain.FORD)
    ]
    surface = _sites(
        sites,
        len(sites) // 12,
        food_rng,
        clustered=settings.food_pattern is FoodPattern.CLUSTERED,
    )
    roots = _sites(sites, len(sites) // 22, deposit_rng, clustered=True)
    rocky_sites = [(x, y) for x, y in sites if terrain[y][x] is Terrain.UPLAND]
    stone = set(stone_rng.sample(rocky_sites, len(rocky_sites) // 5))
    tiles = tuple(
        tuple(
            Tile(
                terrain=tile,
                surface_food=2 if (x, y) in surface else 0,
                root_depth=settings.root_depth if (x, y) in roots else None,
                loose_stone=1 if (x, y) in stone else 0,
            )
            for x, tile in enumerate(row)
        )
        for y, row in enumerate(terrain)
    )
    return Landscape(settings, tiles)
