"""Advance one ecosystem tick with explicit phases and run-local randomness."""

from collections.abc import Mapping
from dataclasses import dataclass
from random import Random

from .engine import Action, resolve_moves
from .food import FoodGrid, feed_and_spend_energy, regrow_food
from .foraging import choose_action
from .lifecycle import Birth, Death, Population, resolve_lifecycle
from .vision import observe
from .world import Position, World


@dataclass(frozen=True)
class EcosystemRules:
    """The run's shared settings for vision, feeding, and reproduction."""

    vision_radius: int = 4
    upkeep: int = 2
    bite_size: int = 4
    regrowth: int = 2
    reproduction_energy: int = 14
    mutation: float = 0.08

    def __post_init__(self) -> None:
        if min(self.vision_radius, self.upkeep, self.bite_size, self.regrowth) < 0:
            raise ValueError(
                "Vision, upkeep, bite size, and regrowth must be non-negative."
            )
        if self.reproduction_energy < 2:
            raise ValueError("Birth requires enough energy for the parent and child.")
        if not 0.0 <= self.mutation <= 1.0:
            raise ValueError("Mutation must be between zero and one.")


@dataclass(frozen=True)
class Ecosystem:
    """A snapshot of positions, food, and the living agents' aligned traits."""

    world: World
    food: FoodGrid
    population: Population
    next_agent_id: int

    def __post_init__(self) -> None:
        if not (
            self.world.agent_count
            == len(self.population.energy)
            == len(self.population.exploration)
            == len(self.population.founding_population)
        ):
            raise ValueError("Agent traits must align with the world's agents.")


@dataclass(frozen=True)
class EcosystemTick:
    state: Ecosystem
    positions_after_movement: tuple[Position, ...]
    lifecycle: tuple[Birth | Death, ...] = ()


def choose_actions(
    state: Ecosystem, rng: Random, vision_radius: int
) -> dict[int, Action]:
    """Let every agent observe the same old world before any agent moves."""
    actions: dict[int, Action] = {}
    for (agent_id, position), trait in zip(
        state.world.iter_positions(), state.population.exploration, strict=True
    ):
        observation = observe(state.world.terrain, state.food, position, vision_radius)
        actions[agent_id] = choose_action(observation, trait, rng)
    return actions


def step_ecosystem(
    state: Ecosystem,
    rng: Random,
    *,
    rules: EcosystemRules = EcosystemRules(),
    actions: Mapping[int, Action] | None = None,
) -> Ecosystem:
    """Observe, move, feed, resolve births and deaths, then regrow food."""
    return step_with_movement(state, rng, rules=rules, actions=actions).state


def step_with_movement(
    state: Ecosystem,
    rng: Random,
    *,
    rules: EcosystemRules = EcosystemRules(),
    actions: Mapping[int, Action] | None = None,
    record_lifecycle: bool = False,
) -> EcosystemTick:
    """Advance one tick and retain the movement positions of the starting agents."""
    if actions is None:
        actions = choose_actions(state, rng, rules.vision_radius)
    positions = resolve_moves(state.world, actions)
    energy, food = feed_and_spend_energy(
        state.food,
        positions,
        state.population.energy,
        rng,
        upkeep=rules.upkeep,
        bite_size=rules.bite_size,
    )

    # Evaluate starvation after feeding, then use the remaining energy for birth.
    fed = Population(
        energy, state.population.exploration, state.population.founding_population
    )
    lifecycle: list[Birth | Death] | None = [] if record_lifecycle else None
    world, population, next_id = resolve_lifecycle(
        state.world,
        positions,
        fed,
        state.next_agent_id,
        rng,
        reproduction_energy=rules.reproduction_energy,
        mutation=rules.mutation,
        events=lifecycle,
    )
    next_state = Ecosystem(
        world, regrow_food(food, rules.regrowth), population, next_id
    )
    # The moves are still ordered by the starting population, including any later deaths.
    return EcosystemTick(next_state, positions, tuple(lifecycle or ()))
