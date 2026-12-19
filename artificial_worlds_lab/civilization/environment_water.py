"""Conserve integer water stocks through local inputs, transfers and sinks."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from ..world import Position
from .resources import CARDINAL_STEPS


class WaterKind(StrEnum):
    SOIL = "soil"
    SURFACE = "surface"
    STORE = "store"
    VOXEL = "voxel"
    CARRIED = "carried"


@dataclass(frozen=True, order=True)
class Reservoir:
    kind: WaterKind
    position: Position


@dataclass(frozen=True)
class WaterChange:
    reason: str
    amount: int
    source: Reservoir | None = None
    target: Reservoir | None = None
    actor: int | None = None
    external_position: Position | None = None


class WaterLedger:
    def __init__(
        self, capacity: Mapping[Reservoir, int], initial: Mapping[Reservoir, int]
    ) -> None:
        if not initial.keys() <= capacity.keys():
            raise ValueError("Each initial water stock must have a known reservoir.")
        self.capacity = dict(capacity)
        self.stocks = {key: initial.get(key, 0) for key in sorted(capacity)}
        if any(
            not 0 <= stock <= self.capacity[key] for key, stock in self.stocks.items()
        ):
            raise ValueError("Initial water stocks must fit their reservoirs.")
        self.changes: list[WaterChange] = []

    def stock(self, key: Reservoir) -> int:
        return self.stocks.get(key, 0)

    def transfer(
        self,
        reason: str,
        demand: int,
        *,
        source: Reservoir | None = None,
        target: Reservoir | None = None,
        actor: int | None = None,
    ) -> int:
        if demand < 0 or source == target:
            raise ValueError(
                "A water transfer needs distinct ends and nonnegative demand."
            )
        available = self.stocks[source] if source is not None else demand
        room = (
            self.capacity[target] - self.stocks[target]
            if target is not None
            else demand
        )
        moved = min(demand, available, room)
        if moved:
            if source is not None:
                self.stocks[source] -= moved
            if target is not None:
                self.stocks[target] += moved
            self.changes.append(WaterChange(reason, moved, source, target, actor))
        return moved

    def settle(self, before: Mapping[Reservoir, int]) -> tuple[WaterChange, ...]:
        """Reconcile every reservoir from the listed operations."""
        expected = dict(before)
        for change in self.changes:
            if change.source is not None:
                expected[change.source] -= change.amount
            if change.target is not None:
                expected[change.target] += change.amount
        if expected != self.stocks or any(
            not 0 <= stock <= self.capacity[key] for key, stock in self.stocks.items()
        ):
            raise RuntimeError("Water balance failed.")
        result = tuple(self.changes)
        self.changes.clear()
        return result

    def flow(self, beds: Mapping[Position, int]) -> None:
        """Move at most one unit per active outlet from a common snapshot."""
        surface = {
            position: Reservoir(WaterKind.SURFACE, position) for position in beds
        }
        snapshot = {pos: self.stock(key) for pos, key in surface.items()}
        head = {pos: 2 * height + snapshot[pos] for pos, height in beds.items()}
        incoming: dict[Position, int] = {}
        # Contending inflows reserve available room before any transfer commits.
        accepted = []
        for pos, depth in sorted(snapshot.items()):
            if depth == 0:
                continue
            x, y = pos
            lower = [
                point
                for dx, dy in CARDINAL_STEPS
                if (point := (x + dx, y + dy)) in head and head[point] < head[pos]
            ]
            for target in sorted(lower, key=lambda point: (head[point], point)):
                room = self.capacity[surface[target]] - snapshot[target]
                if incoming.get(target, 0) < room:
                    accepted.append((pos, target))
                    incoming[target] = incoming.get(target, 0) + 1
                    break
        for pos, target in accepted:
            self.transfer("flow", 1, source=surface[pos], target=surface[target])


def water_soil(ledger: WaterLedger, soil: Reservoir, rain: int) -> None:
    stored = ledger.transfer("rain", rain, target=soil)
    if stored < rain:
        # Rain enters the measurable surface reservoir when soil is saturated.
        surface = Reservoir(WaterKind.SURFACE, soil.position)
        collected = (
            ledger.transfer("rain_to_surface", rain - stored, target=surface)
            if surface in ledger.capacity
            else 0
        )
        overflow = rain - stored - collected
        if overflow:
            # This input leaves the boundary immediately, without entering storage.
            ledger.changes.append(
                WaterChange("rain_overflow", overflow, external_position=soil.position)
            )


def grow(ledger: WaterLedger, soil: Reservoir, progress: int, *, mature_at: int) -> int:
    if progress < mature_at:
        return progress + ledger.transfer("uptake", 1, source=soil)
    return progress
