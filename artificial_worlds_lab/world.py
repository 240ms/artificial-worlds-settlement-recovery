"""Immutable snapshots for the fixed Island Evolution world."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property

Position = tuple[int, int]


@dataclass(frozen=True)
class WorldMap:
    """Static terrain with separate movement and visibility rules."""

    rows: tuple[str, ...]
    transparent_trees: bool = False

    def tile_at(self, position: Position) -> str | None:
        x, y = position
        if not 0 <= y < len(self.rows):
            return None
        row = self.rows[y]
        return row[x] if 0 <= x < len(row) else None

    def is_walkable(self, position: Position) -> bool:
        return self.tile_at(position) in (".", "/")

    def is_transparent(self, position: Position) -> bool:
        tile = self.tile_at(position)
        return tile in (".", "/") or (tile == "T" and self.transparent_trees)


@dataclass(frozen=True)
class Agent:
    id: int
    position: Position


@dataclass(frozen=True, init=False)
class World:
    """The tick and compact position storage shared by both simulation paths."""

    terrain: WorldMap
    tick: int
    _agent_ids: tuple[int, ...] = field(init=False, repr=False)
    _positions: tuple[Position, ...] = field(init=False, repr=False)

    def __init__(
        self, terrain: WorldMap, agents: tuple[Agent, ...], tick: int = 0
    ) -> None:
        self._initialize(
            terrain,
            tuple(agent.id for agent in agents),
            tuple(agent.position for agent in agents),
            tick,
        )

    def _initialize(
        self,
        terrain: WorldMap,
        agent_ids: tuple[int, ...],
        positions: tuple[Position, ...],
        tick: int,
    ) -> None:
        # A frozen snapshot may be initialized once. Its columns are immutable tuples.
        object.__setattr__(self, "terrain", terrain)
        object.__setattr__(self, "tick", tick)
        object.__setattr__(self, "_agent_ids", agent_ids)
        object.__setattr__(self, "_positions", positions)

    @cached_property
    def agents(self) -> tuple[Agent, ...]:
        """Expose readable agent records for callers that inspect a snapshot."""
        return tuple(
            Agent(agent_id, position) for agent_id, position in self.iter_positions()
        )

    def iter_positions(self) -> Iterator[tuple[int, Position]]:
        """Read agent IDs and positions in the order stored by the snapshot."""
        return zip(self._agent_ids, self._positions, strict=True)

    @property
    def agent_count(self) -> int:
        return len(self._agent_ids)

    def with_terrain(self, terrain: WorldMap) -> World:
        """Change the terrain between ticks while sharing the population data."""
        world = object.__new__(World)
        world._initialize(terrain, self._agent_ids, self._positions, self.tick)
        return world

    def advance_positions(self, positions: tuple[Position, ...]) -> World:
        """Advance one tick for the same ordered population."""
        return self.advance_population(self._agent_ids, positions)

    def advance_population(
        self, agent_ids: tuple[int, ...], positions: tuple[Position, ...]
    ) -> World:
        """Advance one tick after adding births and removing deaths."""
        if len(positions) != len(agent_ids):
            raise ValueError("The next tick needs one position for each agent.")

        # Build the next world directly so a tick does not construct Agent records.
        next_world = object.__new__(World)
        next_world._initialize(self.terrain, agent_ids, positions, self.tick + 1)
        return next_world


ISLAND_MAP = WorldMap(
    rows=(
        "#########",
        "#...#...#",
        "#...+...#",
        "#...#...#",
        "#########",
    )
)
