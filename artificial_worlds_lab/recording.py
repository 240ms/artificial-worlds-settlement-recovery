"""Turn simulation frames into compact population and event rows."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

from .contact import ContactFrame
from .island_evolution import GATE_POSITION

LOCATIONS = ("west", "east", "corridor")
FOUNDERS = ("west", "east")


class PopulationRow(NamedTuple):
    run_id: str
    tick: int
    location: str
    founder: str
    living: int


class EventRow(NamedTuple):
    run_id: str
    tick: int
    kind: str
    agent_id: int
    founder: str
    origin: str | None
    destination: str


@dataclass
class RunRecorder:
    run_id: str
    last_tick: int = -1
    population: list[PopulationRow] = field(default_factory=list)
    events: list[EventRow] = field(default_factory=list)
    _previous_ids: set[int] = field(default_factory=set, repr=False)

    def record(self, frame: ContactFrame) -> None:
        """Record every population group, including groups with zero living agents."""
        world = frame.state.world
        if world.tick != self.last_tick + 1:
            raise ValueError(
                "Archived snapshots must start at zero and arrive in tick order."
            )

        gate_column = GATE_POSITION[0]
        counts: Counter[tuple[str, str]] = Counter()
        present: set[int] = set()
        for (agent_id, (x, _)), founder in zip(
            world.iter_positions(),
            frame.state.population.founding_population,
            strict=True,
        ):
            if founder not in FOUNDERS:
                raise ValueError(f"Unexpected founding population: {founder}")
            location = (
                "corridor"
                if x == gate_column
                else ("west" if x < gate_column else "east")
            )
            counts[location, founder] += 1
            present.add(agent_id)

            # A fresh ID after tick zero identifies a newborn. Its first position is its birth site.
            if self.last_tick >= 0 and agent_id not in self._previous_ids:
                if location in FOUNDERS and location != founder:
                    self.events.append(
                        EventRow(
                            self.run_id,
                            world.tick,
                            "away_birth",
                            agent_id,
                            founder,
                            None,
                            location,
                        )
                    )

        self.population.extend(
            PopulationRow(
                self.run_id, world.tick, location, founder, counts[location, founder]
            )
            for location in LOCATIONS
            for founder in FOUNDERS
        )
        self.events.extend(
            EventRow(
                self.run_id,
                crossing.tick,
                "crossing",
                crossing.agent_id,
                crossing.founding_population,
                crossing.origin,
                crossing.destination,
            )
            for crossing in frame.crossings
        )
        self._previous_ids = present
        self.last_tick = world.tick


def record_pair(
    frames: Iterator[tuple[ContactFrame, ContactFrame]],
    recorders: tuple[RunRecorder, RunRecorder],
    *,
    seed: int,
    open_at: int,
) -> Iterator[tuple[ContactFrame, ContactFrame]]:
    """Record matched frames and let callers stream the snapshots if needed."""
    opened, closed = recorders
    for treatment, control in frames:
        if treatment.state.world.tick <= open_at and treatment != control:
            raise ValueError(f"Seed {seed} disagreed before the gate opened.")
        opened.record(treatment)
        closed.record(control)
        yield treatment, control
