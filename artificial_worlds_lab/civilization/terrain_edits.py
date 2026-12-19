"""Shared physical rules for moving on and editing supported surfaces."""

from collections.abc import Mapping, Set
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from ..world import Position

CARDINAL = ((0, -1), (-1, 0), (0, 1), (1, 0))


def neighbors(position: Position) -> tuple[Position, ...]:
    x, y = position
    return tuple((x + dx, y + dy) for dx, dy in CARDINAL)


@dataclass(frozen=True)
class Cell:
    ground: int
    waterline: int | None = None

    def standing_height(self, has_piece: bool) -> int | None:
        top = self.ground + int(has_piece)
        return top if self.waterline is None or top > self.waterline else None


class TerrainVerb(StrEnum):
    MOVE = "move"
    PICK_UP = "pick_up"
    PLACE = "place"


@dataclass(frozen=True)
class TerrainIntent:
    verb: TerrainVerb
    target: Position
    piece_id: int | None = None


@dataclass(frozen=True)
class MotionState:
    position: Position
    ground_pieces: tuple[tuple[Position, int], ...]
    carried: int | None


@dataclass(frozen=True)
class TerrainOutcome:
    state: MotionState
    accepted: bool
    reason: str
    piece_id: int | None = None


@dataclass(frozen=True)
class TerrainView:
    position: Position
    cells: dict[Position, Cell]
    ground_pieces: dict[Position, int]
    carried: int | None
    occupied: frozenset[Position]
    closed: frozenset[Position]


def transition(
    cells: Mapping[Position, Cell],
    state: MotionState,
    intent: TerrainIntent,
    occupied: Set[Position],
) -> TerrainOutcome:
    """Apply one rule to either observed state or the authoritative state."""
    target = intent.target
    if target not in neighbors(state.position):
        return TerrainOutcome(state, False, "not_adjacent")
    destination = cells.get(target)
    if destination is None:
        return TerrainOutcome(state, False, "closed_or_unknown")
    if target in occupied:
        return TerrainOutcome(state, False, "occupied")

    pieces = dict(state.ground_pieces)
    origin = cells.get(state.position)
    standing = (
        origin.standing_height(state.position in pieces) if origin is not None else None
    )
    if standing is None:
        return TerrainOutcome(state, False, "no_standing_surface")
    ground_piece = pieces.get(target)
    if intent.verb is TerrainVerb.MOVE:
        top = destination.standing_height(ground_piece is not None)
        if top is None:
            return TerrainOutcome(state, False, "submerged")
        if abs(standing - top) > 1:
            return TerrainOutcome(state, False, "height_difference")
        return TerrainOutcome(
            MotionState(target, state.ground_pieces, state.carried), True, "moved"
        )

    # Grasp reach is measured against support, separately from walkable height.
    if abs(standing - destination.ground) > 1:
        return TerrainOutcome(state, False, "out_of_grasp_reach")
    if intent.verb is TerrainVerb.PICK_UP:
        if state.carried is not None:
            return TerrainOutcome(state, False, "hand_full")
        if ground_piece is None:
            return TerrainOutcome(state, False, "no_piece")
        if intent.piece_id is not None and ground_piece != intent.piece_id:
            return TerrainOutcome(state, False, "piece_changed")
        del pieces[target]
        return TerrainOutcome(
            MotionState(state.position, tuple(sorted(pieces.items())), ground_piece),
            True,
            "picked_up",
            ground_piece,
        )
    if state.carried is None:
        return TerrainOutcome(state, False, "hand_empty")
    if intent.piece_id is not None and state.carried != intent.piece_id:
        return TerrainOutcome(state, False, "piece_changed")
    if ground_piece is not None:
        return TerrainOutcome(state, False, "support_slot_full")

    pieces[target] = state.carried
    return TerrainOutcome(
        MotionState(state.position, tuple(sorted(pieces.items())), None),
        True,
        "placed",
        state.carried,
    )


def visible_from(
    cells: Mapping[Position, Cell], origin: Position, target: Position
) -> bool:
    """Trace cell centers, blocking corners only if both flanks are opaque."""
    x, y = origin
    dx, dy = target[0] - x, target[1] - y
    length_x, length_y = abs(dx), abs(dy)
    step_x = (dx > 0) - (dx < 0)
    step_y = (dy > 0) - (dy < 0)
    crossed_x = crossed_y = 0

    while (x, y) != target:
        boundary_x = (2 * crossed_x + 1) * length_y
        boundary_y = (2 * crossed_y + 1) * length_x
        if boundary_x == boundary_y:
            if (x + step_x, y) not in cells and (x, y + step_y) not in cells:
                return False
            x, y = x + step_x, y + step_y
            crossed_x += 1
            crossed_y += 1
        elif boundary_x < boundary_y:
            x += step_x
            crossed_x += 1
        else:
            y += step_y
            crossed_y += 1
        # The boundary can be observed. Space behind it stays hidden.
        if (x, y) != target and (x, y) not in cells:
            return False
    return True


class TerrainBoard:
    """Keep immutable base cells and the sparse ledger of all solid pieces."""

    def __init__(
        self, cells: Mapping[Position, Cell], ground_pieces: Mapping[Position, int]
    ) -> None:
        if not ground_pieces.keys() <= cells.keys():
            raise ValueError("Pieces need a known support cell.")
        self.cells: Mapping[Position, Cell] = MappingProxyType(dict(cells))
        self.ground_pieces = dict(ground_pieces)
        self.carried: dict[int, int] = {}
        self.retired: set[int] = set()
        self._initial_pieces = frozenset(ground_pieces.values())
        if len(self._initial_pieces) != len(ground_pieces):
            raise ValueError("Piece IDs must be unique.")

    def observe(
        self,
        actor: int,
        position: Position,
        occupants: Mapping[int, Position],
        *,
        radius: int = 12,
    ) -> TerrainView:
        x, y = position
        sight = {
            (x + dx, y + dy)
            for dx in range(-radius, radius + 1)
            for dy in range(-radius, radius + 1)
            if abs(dx) + abs(dy) <= radius
            and visible_from(self.cells, position, (x + dx, y + dy))
        }
        cells = {
            point: self.cells[point] for point in sorted(sight) if point in self.cells
        }
        return TerrainView(
            position,
            cells,
            {
                point: self.ground_pieces[point]
                for point in cells
                if point in self.ground_pieces
            },
            self.carried.get(actor),
            frozenset(
                point
                for other, point in occupants.items()
                if other != actor and point in cells
            ),
            frozenset(sight - cells.keys()),
        )

    def apply(
        self,
        actor: int,
        position: Position,
        intent: TerrainIntent,
        occupants: Mapping[int, Position],
    ) -> TerrainOutcome:
        state = MotionState(
            position, tuple(sorted(self.ground_pieces.items())), self.carried.get(actor)
        )
        outcome = transition(
            self.cells,
            state,
            intent,
            frozenset(point for other, point in occupants.items() if other != actor),
        )
        if outcome.accepted and intent.verb is not TerrainVerb.MOVE:
            self.ground_pieces = dict(outcome.state.ground_pieces)
            if outcome.state.carried is None:
                self.carried.pop(actor, None)
            else:
                self.carried[actor] = outcome.state.carried
            self.verify_inventory()
        return outcome

    def remove_support(
        self, position: Position, occupants: Mapping[int, Position]
    ) -> int | None:
        """A study can retire a solid, with the same occupancy constraint."""
        if position in occupants.values():
            return None
        piece = self.ground_pieces.pop(position, None)
        if piece is not None:
            self.retired.add(piece)
            self.verify_inventory()
        return piece

    def release(self, actor: int, position: Position) -> None:
        """Drop a carried solid after departure, or account for its salvage."""
        piece = self.carried.pop(actor, None)
        if piece is None:
            return
        if position in self.cells and position not in self.ground_pieces:
            self.ground_pieces[position] = piece
        else:
            self.retired.add(piece)
        self.verify_inventory()

    def verify_inventory(self) -> None:
        located = [*self.ground_pieces.values(), *self.carried.values(), *self.retired]
        if (
            len(located) != len(self._initial_pieces)
            or set(located) != self._initial_pieces
        ):
            raise ValueError("A solid has been lost, duplicated, or invented.")
