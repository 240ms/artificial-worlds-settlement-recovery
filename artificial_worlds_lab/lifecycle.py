"""Survival, energy transfer at birth, and trait inheritance."""

from dataclasses import dataclass
from random import Random

from .world import Position, World


@dataclass(frozen=True)
class Population:
    """Agent attributes stored in the same order as the world's positions."""

    energy: tuple[int, ...]
    exploration: tuple[float, ...]
    founding_population: tuple[str, ...]


@dataclass(frozen=True)
class Birth:
    parent_id: int
    child_id: int


@dataclass(frozen=True)
class Death:
    agent_id: int


def inherit_exploration(parent_trait: float, mutation: float, rng: Random) -> float:
    """Apply a small seeded change to a probability and keep it in range."""
    return min(1.0, max(0.0, parent_trait + rng.uniform(-mutation, mutation)))


def resolve_lifecycle(
    world: World,
    positions: tuple[Position, ...],
    population: Population,
    next_agent_id: int,
    rng: Random,
    *,
    reproduction_energy: int,
    mutation: float,
    events: list[Birth | Death] | None = None,
) -> tuple[World, Population, int]:
    """Publish survivors and newborns together in the next world snapshot."""
    ids: list[int] = []
    next_positions: list[Position] = []
    next_energy: list[int] = []
    next_exploration: list[float] = []
    next_founders: list[str] = []

    # Iterate over the starting population so newborns act on the following tick.
    for (agent_id, _), position, energy, trait, founder in zip(
        world.iter_positions(),
        positions,
        population.energy,
        population.exploration,
        population.founding_population,
        strict=True,
    ):
        if energy <= 0:
            if events is not None:
                events.append(Death(agent_id))
            continue

        child_energy = energy // 2 if energy >= reproduction_energy else 0
        ids.append(agent_id)
        next_positions.append(position)
        next_energy.append(energy - child_energy)
        next_exploration.append(trait)
        next_founders.append(founder)

        if child_energy:
            # Split the parent's energy. Give the child a fresh ID and a founding label.
            if events is not None:
                events.append(Birth(agent_id, next_agent_id))
            ids.append(next_agent_id)
            next_positions.append(position)
            next_energy.append(child_energy)
            next_exploration.append(inherit_exploration(trait, mutation, rng))
            next_founders.append(founder)
            next_agent_id += 1

    next_world = world.advance_population(tuple(ids), tuple(next_positions))
    return (
        next_world,
        Population(tuple(next_energy), tuple(next_exploration), tuple(next_founders)),
        next_agent_id,
    )
