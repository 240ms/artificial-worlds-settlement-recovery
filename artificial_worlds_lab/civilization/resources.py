"""Layer reproducible soil and resources onto an existing Civilization landscape."""

from collections import deque
from dataclasses import dataclass, replace
from enum import StrEnum
from random import Random

from ..world import Position
from .actions import height_reachable
from .landscape import (
    MAX_DIG_DEPTH,
    FoodPattern,
    Landscape,
    Terrain,
    _sites,
    _smooth_field,
)

RESOURCE_VERSION = "civilization-resources-v1"
CARDINAL_STEPS = ((0, -1), (-1, 0), (1, 0), (0, 1))
SHORE_LIMIT = 8
WET_TERRAIN = (Terrain.WATER, Terrain.FORD)


class Substrate(StrEnum):
    ALLUVIUM = "alluvium"
    LOAM = "loam"
    GRAVEL = "gravel"
    ROCK = "rock"


SOIL_PENALTY = {
    Substrate.ALLUVIUM: 0,
    Substrate.LOAM: 10,
    Substrate.GRAVEL: 34,
    Substrate.ROCK: 60,
}


@dataclass(frozen=True)
class ResourceSettings:
    """Density is a percentage of eligible tiles for that resource."""

    food_pattern: FoodPattern = FoodPattern.SPREAD
    food_density: int = 12
    root_density: int = 8
    stone_density: int = 18
    wood_density: int = 35

    def __post_init__(self) -> None:
        for density in (
            self.food_density,
            self.root_density,
            self.stone_density,
            self.wood_density,
        ):
            if not isinstance(density, int) or not 0 <= density <= 100:
                raise ValueError(
                    "Resource densities must be whole percentages from 0 to 100."
                )


@dataclass(frozen=True)
class Soil:
    moisture: int
    substrate: Substrate
    fertility: int


@dataclass(frozen=True)
class ResourceLandscape:
    landscape: Landscape
    soil: tuple[tuple[Soil | None, ...], ...]
    wood: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class FoodAccess:
    units: int
    nearest_steps: int | None


def preview_resource_seed(family: str, seed: int) -> int:
    """Use the same resource starting state in the gallery and replay previews."""
    return Random(f"{RESOURCE_VERSION}:{family}:{seed}:preview").getrandbits(31)


def _stream(seed: int, layer: str) -> Random:
    # Adding a new resource or changing a budget does not advance another layer's RNG.
    return Random(f"{RESOURCE_VERSION}:{seed}:{layer}")


def _shore_distances(landscape: Landscape) -> list[list[int]]:
    """Measure distance to static water for soil, independently of walking rules."""
    width, height = landscape.settings.width, landscape.settings.height
    distances = [[SHORE_LIMIT] * width for _ in range(height)]
    pending: deque[Position] = deque()
    for y, row in enumerate(landscape.tiles):
        for x, tile in enumerate(row):
            if tile.terrain in WET_TERRAIN:
                distances[y][x] = 0
                pending.append((x, y))
    while pending:
        x, y = pending.popleft()
        distance = distances[y][x] + 1
        if distance >= SHORE_LIMIT:
            continue
        for dx, dy in CARDINAL_STEPS:
            nx, ny = x + dx, y + dy
            if (
                0 <= nx < width
                and 0 <= ny < height
                and distances[ny][nx] == SHORE_LIMIT
            ):
                distances[ny][nx] = distance
                pending.append((nx, ny))
    return distances


def _soil_at(
    terrain: Terrain, shore: int, moisture_noise: int, geology: int
) -> Soil | None:
    if terrain in WET_TERRAIN:
        return None
    if terrain is Terrain.UPLAND or geology >= 785:
        substrate = Substrate.ROCK
    elif shore <= 2:
        substrate = Substrate.ALLUVIUM
    elif geology >= 610:
        substrate = Substrate.GRAVEL
    else:
        substrate = Substrate.LOAM
    moisture = min(100, 8 + moisture_noise * 67 // 1000 + (SHORE_LIMIT - shore) * 4)
    fertility = max(0, 100 - abs(moisture - 58) - SOIL_PENALTY[substrate])
    return Soil(moisture, substrate, fertility)


def _place(
    eligible: list[Position],
    density: int,
    seed: int,
    layer: str,
    *,
    clustered: bool = False,
) -> set[Position]:
    count = len(eligible) * density // 100
    return (
        _sites(eligible, count, _stream(seed, layer), clustered=clustered)
        if count
        else set()
    )


def layer_resources(
    base: Landscape, seed: int, settings: ResourceSettings = ResourceSettings()
) -> ResourceLandscape:
    """Generate new resource stocks while preserving the original geography."""
    width, height = base.settings.width, base.settings.height
    shore = _shore_distances(base)
    moisture = _smooth_field(width, height, _stream(seed, "moisture"))
    geology = _smooth_field(width, height, _stream(seed, "substrate"))
    depths = _smooth_field(width, height, _stream(seed, "root_depth"))
    soils = tuple(
        tuple(
            _soil_at(tile.terrain, shore[y][x], moisture[y][x], geology[y][x])
            for x, tile in enumerate(row)
        )
        for y, row in enumerate(base.tiles)
    )
    plantable, root_ground, rock, woodland = [], [], [], []
    for y, row in enumerate(base.tiles):
        for x, tile in enumerate(row):
            local = soils[y][x]
            if local is None:
                continue
            if tile.can_grow_crop and local.fertility >= 60:
                plantable.append((x, y))
            if tile.can_grow_crop and local.substrate in (
                Substrate.ALLUVIUM,
                Substrate.LOAM,
            ):
                root_ground.append((x, y))
            if local.substrate is Substrate.ROCK:
                rock.append((x, y))
            if tile.terrain is Terrain.WOODLAND:
                woodland.append((x, y))

    food = _place(
        plantable,
        settings.food_density,
        seed,
        "food",
        clustered=settings.food_pattern is FoodPattern.CLUSTERED,
    )
    roots = _place(root_ground, settings.root_density, seed, "roots", clustered=True)
    stone = _place(rock, settings.stone_density, seed, "stone")
    wood = _place(woodland, settings.wood_density, seed, "wood")
    tiles = tuple(
        tuple(
            replace(
                tile,
                surface_food=2 if (x, y) in food else 0,
                root_depth=(1 + depths[y][x] * MAX_DIG_DEPTH // 1001)
                if (x, y) in roots
                else None,
                loose_stone=int((x, y) in stone),
            )
            for x, tile in enumerate(row)
        )
        for y, row in enumerate(base.tiles)
    )
    wood_units = tuple(
        tuple(int((x, y) in wood) for x in range(width)) for y in range(height)
    )
    return ResourceLandscape(replace(base, tiles=tiles), soils, wood_units)


def reachable_food(landscape: Landscape, start: Position, max_steps: int) -> FoodAccess:
    """Count wild food reachable within a movement budget on the starting map."""
    start_tile = landscape.tile_at(start)
    if max_steps < 0:
        raise ValueError("The walking budget cannot be negative.")
    if start_tile is None or not start_tile.walkable:
        raise ValueError("The start must be on walkable terrain.")

    reached = {start}
    pending = deque([(start, start_tile, 0)])
    units = 0
    nearest = None
    while pending:
        (x, y), tile, steps = pending.popleft()
        units += tile.surface_food
        if tile.surface_food and nearest is None:
            nearest = steps
        if steps == max_steps:
            continue
        for dx, dy in CARDINAL_STEPS:
            target = (x + dx, y + dy)
            neighbor = landscape.tile_at(target)
            if (
                target not in reached
                and neighbor is not None
                and neighbor.walkable
                and height_reachable(tile.elevation, neighbor.elevation)
            ):
                reached.add(target)
                pending.append((target, neighbor, steps + 1))
    return FoodAccess(units, nearest)
