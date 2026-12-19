"""Run the gate experiment and record completed movements between islands."""

from collections.abc import Iterator
from dataclasses import dataclass
from random import Random
from typing import Literal

from .ecosystem import Ecosystem, EcosystemRules, EcosystemTick, step_with_movement
from .island_evolution import GATE_POSITION, initialize_contact_islands, open_gate
from .world import Position

Island = Literal["west", "east"]


@dataclass(frozen=True)
class Crossing:
    tick: int
    agent_id: int
    founding_population: str
    origin: Island
    destination: Island


@dataclass(frozen=True)
class ContactFrame:
    state: Ecosystem
    crossings: tuple[Crossing, ...] = ()
    gate_opened_at: int | None = None


class CrossingTracker:
    """Remember the last island for agents still on the dividing column."""

    def __init__(self, gate_column: int) -> None:
        self._gate_column = gate_column
        self._corridor_origins: dict[int, Island] = {}

    def _island_at(self, position: Position) -> Island | None:
        x, _ = position
        if x == self._gate_column:
            return None
        return "west" if x < self._gate_column else "east"

    def record(self, before: Ecosystem, tick: EcosystemTick) -> tuple[Crossing, ...]:
        """Count arrivals using resolved movement, before starvation and birth."""
        crossings: list[Crossing] = []
        corridor_origins: dict[int, Island] = {}
        for (agent_id, start), end, founder in zip(
            before.world.iter_positions(),
            tick.positions_after_movement,
            before.population.founding_population,
            strict=True,
        ):
            origin = self._island_at(start) or self._corridor_origins.get(agent_id)
            destination = self._island_at(end)
            if origin is None:
                continue
            if destination is None:
                corridor_origins[agent_id] = origin
            elif destination != origin:
                crossings.append(
                    Crossing(
                        tick.state.world.tick, agent_id, founder, origin, destination
                    )
                )

        self._corridor_origins = corridor_origins
        return tuple(crossings)


def _run_contact(
    initial: Ecosystem,
    seed: int,
    ticks: int,
    rules: EcosystemRules,
    open_at: int | None,
) -> Iterator[ContactFrame]:
    state = initial
    rng = Random(seed)
    tracker = CrossingTracker(GATE_POSITION[0])
    yield ContactFrame(state)

    for _ in range(ticks):
        # The gate opens before observation for this transition.
        gate_event = open_at if state.world.tick == open_at else None
        if gate_event is not None:
            state = open_gate(state)
        tick = step_with_movement(state, rng, rules=rules)
        crossings = tracker.record(state, tick)
        state = tick.state
        yield ContactFrame(state, crossings, gate_event)


def run_contact_pair(
    seed: int,
    *,
    open_at: int,
    ticks: int,
    rules: EcosystemRules = EcosystemRules(),
    transparent_trees: bool = False,
) -> Iterator[tuple[ContactFrame, ContactFrame]]:
    """Yield a treatment and control frame together, starting with tick zero."""
    if not 0 <= open_at < ticks:
        raise ValueError(
            "The opening tick must be at least zero and below the run length."
        )

    initial = initialize_contact_islands(transparent_trees=transparent_trees)
    treatment = _run_contact(initial, seed, ticks, rules, open_at)
    control = _run_contact(initial, seed, ticks, rules, None)
    return zip(treatment, control, strict=True)
