"""The Island Evolution map, founders, and gate intervention."""

from dataclasses import replace

from .ecosystem import Ecosystem
from .food import FoodGrid
from .lifecycle import Population
from .world import Agent, Position, World, WorldMap

GATE_POSITION: Position = (10, 4)

ISLAND_ROWS = (
    "#####################",
    "#.........#.........#",
    "#...T.....#.....T...#",
    "#...T.....#...TT....#",
    "#.........+.........#",
    "#..TT.....#....T....#",
    "#.........#.........#",
    "#.........#.........#",
    "#####################",
)

WEST_PATCH = ((2, 2), (3, 2), (2, 3), (3, 3), (2, 4), (3, 4), (1, 2), (1, 3))
EAST_PATCH = ((12, 2), (14, 2), (17, 2), (12, 4), (16, 4), (18, 6), (13, 6), (17, 7))
FOUNDER_TRAITS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60)
FOOD_CAPACITY = 8
STARTING_ENERGY = 10


def initialize_islands(*, transparent_trees: bool = False) -> Ecosystem:
    """Create the Day 2 closed-gate pilot."""
    return _initialize_islands(WEST_PATCH, EAST_PATCH, transparent_trees)


def initialize_contact_islands(*, transparent_trees: bool = False) -> Ecosystem:
    """Move one food patch per island beside the gate while keeping it food-free."""
    x, y = GATE_POSITION
    west_patch = WEST_PATCH[:-1] + ((x - 1, y),)
    east_patch = EAST_PATCH[:-1] + ((x + 1, y),)
    return _initialize_islands(west_patch, east_patch, transparent_trees)


def _initialize_islands(
    west_patch: tuple[Position, ...],
    east_patch: tuple[Position, ...],
    transparent_trees: bool,
) -> Ecosystem:
    terrain = WorldMap(ISLAND_ROWS, transparent_trees=transparent_trees)
    capacities = [[0] * len(row) for row in terrain.rows]
    for x, y in west_patch + east_patch:
        capacities[y][x] = FOOD_CAPACITY

    founder_count = len(FOUNDER_TRAITS)
    positions = WEST_PATCH[:founder_count] + EAST_PATCH[:founder_count]
    agents = tuple(
        Agent(agent_id, position)
        for agent_id, position in enumerate(positions, start=1)
    )
    population = Population(
        energy=(STARTING_ENERGY,) * len(agents),
        exploration=FOUNDER_TRAITS * 2,
        founding_population=("west",) * founder_count + ("east",) * founder_count,
    )
    return Ecosystem(
        world=World(terrain, agents),
        food=FoodGrid.full(tuple(tuple(row) for row in capacities)),
        population=population,
        next_agent_id=len(agents) + 1,
    )


def open_gate(state: Ecosystem, gate: Position = GATE_POSITION) -> Ecosystem:
    """Make a closed gate transparent and walkable before agents observe."""
    terrain = state.world.terrain
    if terrain.tile_at(gate) != "+":
        raise ValueError(f"Expected a closed gate at {gate}.")

    x, y = gate
    row = terrain.rows[y]
    open_row = row[:x] + "/" + row[x + 1 :]
    rows = terrain.rows[:y] + (open_row,) + terrain.rows[y + 1 :]
    return replace(state, world=state.world.with_terrain(replace(terrain, rows=rows)))
