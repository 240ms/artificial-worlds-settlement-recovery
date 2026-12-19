"""Headless simulation transitions."""

from collections.abc import Mapping
from enum import Enum

from .world import Position, World


class Action(Enum):
    WAIT = (0, 0)
    NORTH = (0, -1)
    EAST = (1, 0)
    SOUTH = (0, 1)
    WEST = (-1, 0)

    def destination_from(self, position: Position) -> Position:
        x, y = position
        dx, dy = self.value
        return x + dx, y + dy


def step(world: World, actions: Mapping[int, Action]) -> World:
    """Return the next world after applying one action per agent.

    Missing actions default to WAIT. Blocked moves keep the original position.
    Plan every move from the input snapshot and advance the tick once.
    """
    return world.advance_positions(resolve_moves(world, actions))


def resolve_moves(world: World, actions: Mapping[int, Action]) -> tuple[Position, ...]:
    """Resolve movement from the starting positions before updating the world."""
    next_positions: list[Position] = []

    for agent_id, position in world.iter_positions():
        action = actions.get(agent_id, Action.WAIT)
        if action is Action.WAIT:
            next_positions.append(position)
            continue

        destination = action.destination_from(position)

        # Only terrain restricts a move. Multiple agents can share the destination.
        if world.terrain.is_walkable(destination):
            next_positions.append(destination)
        else:
            next_positions.append(position)

    # Each position stays aligned with its agent ID for feeding and other rules.
    return tuple(next_positions)
