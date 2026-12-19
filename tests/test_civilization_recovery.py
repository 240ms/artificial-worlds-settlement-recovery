import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from artificial_worlds_lab.civilization.recovery_analysis import paired
from artificial_worlds_lab.civilization.recovery_policy import Mode, Route
from artificial_worlds_lab.civilization.recovery_study import export, verify
from artificial_worlds_lab.civilization.recovery_trials import Case, record
from artificial_worlds_lab.civilization.recovery_world import (
    PREFIX,
    FitPlate,
    Village,
    make_site,
)
from artificial_worlds_lab.civilization.settlement import Action, walkable_neighbors


class SettlementRecoveryTests(unittest.TestCase):
    cases: tuple[Case, ...]

    @classmethod
    def setUpClass(cls) -> None:
        site = make_site("medium", 7206)
        cls.cases = tuple(record(site, mode) for mode in Mode)

    def test_matched_prefix_and_checkpoint_meal_denominator(self) -> None:
        fixed, learned, frozen = self.cases
        self.assertEqual(fixed.frames[:PREFIX], learned.frames[:PREFIX])
        self.assertEqual(fixed.frames[:PREFIX], frozen.frames[:PREFIX])
        self.assertEqual([c.summary.meal_slots for c in self.cases], [69] * 3)
        self.assertEqual([c.summary.alive for c in self.cases], [3] * 3)
        self.assertEqual([p.id for p in fixed.frames[PREFIX - 1].people], [2, 3, 4])
        self.assertEqual(
            [e.person for e in fixed.frames[PREFIX - 1].events if e.kind == "death"],
            [1],
        )

    def test_observed_route_failure_changes_choice_in_the_same_state(self) -> None:
        fixed, learned, frozen = self.cases
        tick = 76
        before_a, before_b = fixed.frames[tick - 2], learned.frames[tick - 2]
        self.assertEqual(
            (before_a.people, before_a.sources, before_a.reserve, before_a.open),
            (before_b.people, before_b.sources, before_b.reserve, before_b.open),
        )
        a = dict(fixed.frames[tick - 1].decisions)[2]
        b = dict(learned.frames[tick - 1].decisions)[2]
        stopped = dict(frozen.frames[PREFIX].decisions)[2]
        self.assertEqual(a.route, Route.BRIDGE)
        self.assertEqual(b.route, Route.DETOUR)
        self.assertLess(b.confidence, a.confidence)
        self.assertGreater(stopped.confidence, a.confidence)
        self.assertIs(dict(learned.frames[PREFIX].decisions)[2].sample, False)
        self.assertEqual([c.summary.missed_meals for c in self.cases], [0, 13, 3])
        self.assertEqual(paired(self.cases)[0].adaptation, -10)

    def test_successor_restores_original_plate(self) -> None:
        fixed, learned, _ = self.cases
        restored = next(
            e
            for f in fixed.frames[PREFIX:]
            for e in f.events
            if e.kind == "plate_mounted"
        )
        self.assertEqual(
            (restored.tick, restored.person, restored.related), (78, 2, (101,))
        )
        self.assertGreater(fixed.summary.crossings_onto_plate, 0)
        self.assertEqual(learned.summary.repairs, 0)

    def test_physical_occupancy_delays_a_scheduled_loss(self) -> None:
        site = make_site("short", 501)
        world = Village(site)
        self.assertNotIn(site.deck, walkable_neighbors(world.landscape, site.bank))
        world.step({1: FitPlate(Action.WAIT)})
        self.assertIn(site.deck, walkable_neighbors(world.landscape, site.bank))
        world.tick = PREFIX
        world.people[1] = replace(world.people[1], position=site.deck)
        self.assertEqual(world.apply_weather(), ())
        self.assertTrue(world.open)
        world.people[1] = replace(world.people[1], position=site.bank)
        self.assertEqual(
            [event.kind for event in world.apply_weather()], ["plate_displaced"]
        )
        self.assertNotIn(site.deck, walkable_neighbors(world.landscape, site.bank))

    def test_pilot_archive_reproduces_and_rejects_modified_viewer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive = export(Path(tmp), pilot=True)
            rows = verify(archive)
            self.assertEqual(rows["outcomes"], 12)
            self.assertGreater(rows["decisions"], 4000)
            (archive / "index.html").write_text("wrong page", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "viewer does not match"):
                verify(archive)


if __name__ == "__main__":
    unittest.main()
