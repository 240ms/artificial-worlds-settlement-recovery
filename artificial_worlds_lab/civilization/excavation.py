"""Sparse subsoil edits, walking levels, and a conserved excavated stock."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..world import Position
from .assemblies import Point
from .manufacturing import WorkResult

LOWEST = -4
HIGHEST = 12


@dataclass(frozen=True)
class Column:
    surface: int
    cuttable: bool = True


@dataclass(frozen=True)
class SoilUnit:
    id: int
    origin: Point | None


class Excavation:
    """The base stays fixed. Only cut, filled, and recovered voxels are stored."""

    def __init__(
        self,
        columns: Mapping[Position, Column],
        people: Mapping[int, Point],
        *,
        stock: int = 0,
    ) -> None:
        if stock < 0 or any(
            not LOWEST < col.surface < HIGHEST - 1 for col in columns.values()
        ):
            raise ValueError("Supply valid column surfaces and a nonnegative stock.")
        self.base = MappingProxyType(dict(columns))
        self.people = dict(people)
        self.edits: dict[Point, SoilUnit | None] = {}
        self.cargo = [SoilUnit(i, None) for i in range(1, stock + 1)]
        self.units = set(range(1, stock + 1))
        self.initial_stock = stock
        if any(not self.standable(pos) for pos in self.people.values()):
            raise ValueError("An actor requires open space and support.")
        self.verify()

    def _base_solid(self, point: Point) -> bool:
        x, y, z = point
        column = self.base.get((x, y))
        return column is not None and z < column.surface

    def solid(self, point: Point) -> bool:
        if point in self.edits:
            return self.edits[point] is not None
        return self._base_solid(point)

    def standable(self, point: Point) -> bool:
        x, y, z = point
        return (
            (x, y) in self.base
            and LOWEST < z < HIGHEST - 1
            and self.solid((x, y, z - 1))
            and not self.solid(point)
            and not self.solid((x, y, z + 1))
        )

    @staticmethod
    def _body(point: Point) -> set[Point]:
        x, y, z = point
        return {point, (x, y, z + 1)}

    def _occupied(self) -> set[Point]:
        return {
            part for position in self.people.values() for part in self._body(position)
        }

    def walk(self, actor: int, target: Point) -> WorkResult:
        x, y, foot = self.people[actor]
        u, v, height = target
        if abs(x - u) + abs(y - v) != 1 or abs(height - foot) > 1:
            return WorkResult(False, "step_too_far")
        if not self.standable(target):
            return WorkResult(False, "no_floor_or_headroom")
        taller = max(foot, height)
        if self.solid((x, y, taller + 1)) or self.solid((u, v, taller + 1)):
            return WorkResult(False, "step_headroom")
        if self._body(target) & (self._occupied() - self._body((x, y, foot))):
            return WorkResult(False, "occupied_destination")
        self.people[actor] = target
        self.verify()
        return WorkResult(True, "walked", 1)

    def _valid_work(self, actor: int, target: Point) -> str | None:
        x, y, foot = self.people[actor]
        u, v, z = target
        if abs(x - u) + abs(y - v) > 1 or abs(foot - z) > 2:
            return "out_of_work_reach"
        if (u, v) not in self.base or not LOWEST < z < HIGHEST - 1:
            return "outside_work_area"
        if target in self._occupied():
            return "occupied_voxel"
        return None

    def cut(self, actor: int, target: Point) -> WorkResult:
        if error := self._valid_work(actor, target):
            return WorkResult(False, error)
        if not self.solid(target):
            return WorkResult(False, "empty_voxel")
        recovered = self.edits.get(target)
        if recovered is None and not self.base[target[:2]].cuttable:
            return WorkResult(False, "uncuttable_base")
        if any((x, y, z - 1) == target for x, y, z in self.people.values()):
            return WorkResult(False, "would_remove_floor")
        x, y, z = target
        if self.edits.get((x, y, z + 1)) is not None:
            return WorkResult(False, "would_undermine_fill")
        unit = recovered or SoilUnit(len(self.units) + 1, target)
        self.units.add(unit.id)
        self.cargo.append(unit)
        self.edits[target] = None
        self.verify()
        return WorkResult(True, "cut", 1, unit.id)

    def fill(self, actor: int, target: Point) -> WorkResult:
        if error := self._valid_work(actor, target):
            return WorkResult(False, error)
        x, y, z = target
        if self.solid(target):
            return WorkResult(False, "solid_voxel")
        if not self.solid((x, y, z - 1)):
            return WorkResult(False, "fill_requires_support")
        if not self.cargo:
            return WorkResult(False, "stock_empty")
        unit = self.cargo.pop()
        self.edits[target] = unit
        self.verify()
        return WorkResult(True, "filled", 1, unit.id)

    def verify(self) -> None:
        filled = [unit.id for unit in self.edits.values() if unit is not None]
        active = filled + [unit.id for unit in self.cargo]
        terrain_delta = sum(
            int(unit is not None) - int(self._base_solid(pos))
            for pos, unit in self.edits.items()
        )
        if (
            terrain_delta + len(self.cargo) != self.initial_stock
            or set(active) != self.units
            or len(active) != len(self.units)
            or any(not self.standable(pos) for pos in self.people.values())
            or len(self._occupied()) != 2 * len(self.people)
        ):
            raise RuntimeError("The terrain, material, or occupant ledger failed.")
