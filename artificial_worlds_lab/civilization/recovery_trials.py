"""Run a common settlement history and fork fixed, learning and frozen forecasts."""

from dataclasses import dataclass, replace

from ..world import Position
from .recovery_policy import Brain, Decision, Mode
from .recovery_world import END, PREFIX, FitPlate, Site, Village, make_site
from .settlement import Action, Event, Person

PILOT = (("short", 501), ("short", 502), ("long", 601), ("long", 602))
# Reserved experiments have independent site seeds and their own exogenous pulse stream.
PANEL = {
    "short": tuple(range(7101, 7109)),
    "medium": tuple(range(7201, 7209)),
    "long": tuple(range(7301, 7309)),
}
WORK = {
    "moved": 1,
    "foraged": 1,
    "deposited": 1,
    "withdrew": 1,
    "plate_mounted": 3,
    "mount_rejected": 1,
}


@dataclass(frozen=True)
class Frame:
    tick: int
    open: bool
    people: tuple[Person, ...]
    sources: tuple[tuple[Position, int], ...]
    reserve: int
    decisions: tuple[tuple[int, Decision], ...]
    events: tuple[Event, ...]


@dataclass(frozen=True)
class Summary:
    checkpoint_people: int
    meal_slots: int
    missed_meals: int
    alive: int
    work: int
    food_gathered: int
    food_deposited: int
    actual_faults: int
    repairs: int
    crossings_onto_plate: int
    first_repair_by: int | None
    private_failures: int


@dataclass(frozen=True)
class Case:
    site: Site
    mode: Mode
    summary: Summary
    frames: tuple[Frame, ...]


def record(site: Site, mode: Mode) -> Case:
    world = Village(site)
    brains = {i: Brain() for i in world.people}
    frames = []
    remaining: frozenset[int] = frozenset()
    expected_stock = world.initial_food
    for _ in range(END):
        scheduled = world.apply_weather()
        active = mode if world.tick >= PREFIX else Mode.FIXED
        choices = []
        for actor in sorted(world.people):
            brain = brains[actor]
            brain.recording = active is not Mode.FROZEN
            choice = brain.choose(world.observe(actor), site, active)
            if world.tick == 0 and actor == 1:
                choice = replace(
                    choice,
                    intent=FitPlate(Action.WAIT),
                    route=None,
                    options=(),
                    reason="common setup: the founder fits the prepared plate",
                )
                brain.trip = None
            choices.append((actor, choice))
        events = (*scheduled, *world.step({i: d.intent for i, d in choices}))
        for actor, brain in brains.items():
            brain.outcome(events, actor)
        expected_stock += sum(world.stock_delta(event)[0] for event in events)
        if world.stock() != (expected_stock, world.initial_timber):
            raise RuntimeError("The live settlement stock does not reconcile.")
        if world.tick == PREFIX:
            remaining = frozenset(world.people)
        frames.append(
            Frame(
                world.tick,
                world.open,
                tuple(world.people.values()),
                tuple(sorted(world.food.items())),
                world.stores[site.home],
                tuple(choices),
                events,
            )
        )
    later = [e for frame in frames[PREFIX:] for e in frame.events]
    slots = len(remaining) * (
        END // world.rules.meal_interval - PREFIX // world.rules.meal_interval
    )
    used = sum(e.amount for e in later if e.kind == "ate" and e.person in remaining)
    repairs = [e for e in later if e.kind == "plate_mounted"]
    return Case(
        site,
        mode,
        Summary(
            len(remaining),
            slots,
            slots - used,
            len(world.people),
            sum(WORK.get(e.kind, 0) for e in later),
            sum(e.amount for e in later if e.kind == "foraged"),
            sum(e.amount for e in later if e.kind == "deposited"),
            sum(e.kind == "plate_displaced" for e in later),
            len(repairs),
            sum(e.kind == "moved" and e.position == site.deck for e in later),
            repairs[0].person if repairs else None,
            sum(len(brain.evidence) - sum(brain.evidence) for brain in brains.values()),
        ),
        tuple(frames),
    )


def study_cases(*, pilot: bool) -> tuple[Case, ...]:
    cases = (
        PILOT
        if pilot
        else tuple((family, seed) for family, seeds in PANEL.items() for seed in seeds)
    )
    return tuple(
        record(make_site(family, seed), mode) for family, seed in cases for mode in Mode
    )
