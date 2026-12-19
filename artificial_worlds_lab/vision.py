"""Range-limited tile observations with terrain occlusion."""

from dataclasses import dataclass

from .engine import Action
from .food import FoodGrid
from .world import Position, WorldMap


@dataclass(frozen=True)
class VisibleTile:
    position: Position
    distance: int
    food: int
    terrain: str


@dataclass(frozen=True)
class Observation:
    position: Position
    visible_tiles: tuple[VisibleTile, ...]
    legal_moves: tuple[Action, ...]


def tile_distance(origin: Position, target: Position) -> int:
    """Count steps along the two grid axes before accounting for obstacles."""
    return abs(origin[0] - target[0]) + abs(origin[1] - target[1])


def has_line_of_sight(terrain: WorldMap, origin: Position, target: Position) -> bool:
    """Trace between tile centers. The first obstacle itself is visible."""
    if terrain.tile_at(origin) is None or terrain.tile_at(target) is None:
        return False

    x, y = origin
    target_x, target_y = target
    distance_x, distance_y = abs(target_x - x), abs(target_y - y)
    step_x = 1 if target_x > x else -1
    step_y = 1 if target_y > y else -1
    crossed_x = crossed_y = 0

    while (x, y) != target:
        # Compare the next vertical and horizontal boundary crossings as integers.
        next_x = (2 * crossed_x + 1) * distance_y
        next_y = (2 * crossed_y + 1) * distance_x
        if next_x == next_y and not (
            terrain.is_transparent((x + step_x, y))
            or terrain.is_transparent((x, y + step_y))
        ):
            # A ray can skim one obstacle at a corner. Two obstacles close the gap.
            return False
        if next_x <= next_y:
            x += step_x
            crossed_x += 1
        if next_y <= next_x:
            y += step_y
            crossed_y += 1
        if (x, y) != target and not terrain.is_transparent((x, y)):
            return False

    return True


def observe(
    terrain: WorldMap, food: FoodGrid, position: Position, radius: int
) -> Observation:
    """Expose visible tiles and legal next steps from a single snapshot."""
    x, y = position
    tiles: list[VisibleTile] = []
    first_row = max(0, y - radius)
    last_row = min(len(terrain.rows) - 1, y + radius)
    for row in range(first_row, last_row + 1):
        remaining_range = radius - abs(row - y)
        first_column = max(0, x - remaining_range)
        last_column = min(len(terrain.rows[row]) - 1, x + remaining_range)
        for column in range(first_column, last_column + 1):
            target = (column, row)
            if has_line_of_sight(terrain, position, target):
                tiles.append(
                    VisibleTile(
                        position=target,
                        distance=tile_distance(position, target),
                        food=food.amount_at(target),
                        terrain=terrain.rows[row][column],
                    )
                )

    legal_moves = tuple(
        action
        for action in Action
        if action is not Action.WAIT
        and terrain.is_walkable(action.destination_from(position))
    )
    return Observation(position, tuple(tiles), legal_moves)
