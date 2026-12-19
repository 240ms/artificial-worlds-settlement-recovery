"""The first agent policy reads an observation and chooses one action."""

from random import Random

from .engine import Action
from .vision import Observation, VisibleTile, tile_distance


def _food_value(tile: VisibleTile) -> tuple[float, int]:
    return tile.food / (tile.distance + 1), -tile.distance


def choose_action(observation: Observation, exploration: float, rng: Random) -> Action:
    """Explore at the inherited rate, otherwise approach promising visible food."""
    moves = observation.legal_moves
    if not moves:
        return Action.WAIT
    if rng.random() < exploration:
        return rng.choice(moves)

    target = max(
        (tile for tile in observation.visible_tiles if tile.food > 0),
        key=_food_value,
        default=None,
    )
    if target is None:
        return rng.choice(moves)
    if target.position == observation.position:
        return Action.WAIT

    # A target can be several steps away. Choose one legal step toward it.
    best_move = min(
        moves,
        key=lambda action: tile_distance(
            action.destination_from(observation.position), target.position
        ),
    )
    next_distance = tile_distance(
        best_move.destination_from(observation.position), target.position
    )
    return best_move if next_distance < target.distance else rng.choice(moves)
