"""Paired effects at world grain and deterministic replay selection."""

from dataclasses import dataclass
from random import Random
from statistics import mean

from .recovery_policy import Mode
from .recovery_trials import Case
from .recovery_world import PREFIX

type WorldKey = tuple[str, int]


@dataclass(frozen=True)
class Difference:
    family: str
    seed: int
    fixed: int
    learned: int
    frozen: int
    gain: int
    adaptation: int
    work_saved: int


@dataclass(frozen=True)
class Effect:
    mean: float
    low: float
    high: float
    wins: int
    ties: int
    losses: int


def paired(cases: tuple[Case, ...]) -> tuple[Difference, ...]:
    worlds: dict[WorldKey, dict[Mode, Case]] = {}
    for case in cases:
        worlds.setdefault((case.site.family, case.site.seed), {})[case.mode] = case
    records = []
    for (family, seed), variants in worlds.items():
        fixed, learned, frozen = (variants[mode] for mode in Mode)
        if fixed.frames[:PREFIX] != learned.frames[:PREFIX] or (
            fixed.frames[:PREFIX] != frozen.frames[:PREFIX]
        ):
            raise RuntimeError("The matched prefixes differ.")
        if len({c.summary.meal_slots for c in variants.values()}) != 1:
            raise RuntimeError("The matched groups have different meal denominators.")
        a, b, stop = (c.summary for c in (fixed, learned, frozen))
        records.append(
            Difference(
                family,
                seed,
                a.missed_meals,
                b.missed_meals,
                stop.missed_meals,
                a.missed_meals - b.missed_meals,
                stop.missed_meals - b.missed_meals,
                a.work - b.work,
            )
        )
    return tuple(records)


def effect(rows: tuple[Difference, ...], *, adapting: bool = False) -> Effect:
    strata: dict[str, list[int]] = {}
    for row in rows:
        strata.setdefault(row.family, []).append(
            row.adaptation if adapting else row.gain
        )
    actual = [value for stratum in strata.values() for value in stratum]
    rng = Random(20261205)
    draws = sorted(
        mean(
            sample
            for stratum in strata.values()
            for sample in rng.choices(stratum, k=len(stratum))
        )
        for _ in range(5000)
    )
    return Effect(
        mean(actual),
        draws[125],
        draws[4874],
        sum(value > 0 for value in actual),
        sum(value == 0 for value in actual),
        sum(value < 0 for value in actual),
    )


def replay_keys(rows: tuple[Difference, ...]) -> tuple[WorldKey, ...]:
    strongest = max(rows, key=lambda row: (abs(row.gain), -row.seed))
    opposite = [row for row in rows if row.gain * strongest.gain < 0]
    neutral = [row for row in rows if row.gain == 0 and row.seed != strongest.seed]
    contrasts = sorted(opposite, key=lambda row: (-abs(row.gain), row.seed))
    if neutral:
        contrasts.append(min(neutral, key=lambda row: (abs(row.work_saved), row.seed)))
    return tuple((row.family, row.seed) for row in (strongest, *contrasts[:2]))
