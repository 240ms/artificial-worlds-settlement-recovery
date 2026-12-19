"""Food storage, feeding order, and regrowth on the island grid."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from .world import Position

FoodRows = tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class FoodGrid:
    capacity: FoodRows
    amounts: FoodRows

    @classmethod
    def full(cls, capacity: FoodRows) -> FoodGrid:
        return cls(capacity, capacity)

    def amount_at(self, position: Position) -> int:
        x, y = position
        return self.amounts[y][x]


def feed_and_spend_energy(
    food: FoodGrid,
    positions: tuple[Position, ...],
    energy: tuple[int, ...],
    rng: Random,
    *,
    upkeep: int,
    bite_size: int,
) -> tuple[tuple[int, ...], FoodGrid]:
    """Charge upkeep and let agents eat at their resolved destinations."""
    remaining = [list(row) for row in food.amounts]
    fed_energy = [amount - upkeep for amount in energy]
    feeding_order = list(range(len(positions)))

    # Reproduce competition without giving the earliest ID permanent priority.
    rng.shuffle(feeding_order)
    for index in feeding_order:
        x, y = positions[index]
        bite = min(bite_size, remaining[y][x])
        remaining[y][x] -= bite
        fed_energy[index] += bite

    fed_grid = FoodGrid(food.capacity, tuple(tuple(row) for row in remaining))
    return tuple(fed_energy), fed_grid


def regrow_food(food: FoodGrid, regrowth: int) -> FoodGrid:
    """Replenish each tile up to its own capacity."""
    amounts = tuple(
        tuple(
            min(capacity, amount + regrowth)
            for amount, capacity in zip(row, capacity_row, strict=True)
        )
        for row, capacity_row in zip(food.amounts, food.capacity, strict=True)
    )
    return FoodGrid(food.capacity, amounts)
