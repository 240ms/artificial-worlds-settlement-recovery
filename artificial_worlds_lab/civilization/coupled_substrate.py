"""One local physical state for sparse soil edits, water and walking."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum

from ..world import Position
from .assemblies import Point
from .environment_water import Reservoir, WaterKind, WaterLedger
from .excavation import HIGHEST, LOWEST, Column, Excavation
from .manufacturing import WorkResult

WATER_CAPACITY = 4
FLOODED_AT = 2


class Normal(StrEnum):
    X = "x"
    Y = "y"
    Z = "z"


VECTORS: dict[Normal, Point] = {
    Normal.X: (1, 0, 0),
    Normal.Y: (0, 1, 0),
    Normal.Z: (0, 0, 1),
}
SURFACE_NORMALS = (Normal.X, Normal.Y)


def translate(point: Point, axis: Normal, delta: int) -> Point:
    x, y, z = point
    dx, dy, dz = VECTORS[axis]
    return x + dx * delta, y + dy * delta, z + dz * delta


@dataclass(frozen=True)
class Face:
    """The boundary between point and its negative neighbor on a given axis."""

    point: Point
    normal: Normal

    @property
    def other(self) -> Point:
        return translate(self.point, self.normal, -1)

    @classmethod
    def between(cls, a: Point, b: Point, axis: Normal) -> "Face":
        return cls(max(a, b), axis)


@dataclass(frozen=True)
class Plate:
    id: int = 1
    load_limit: int = 2
    permeable: bool = False


@dataclass(frozen=True)
class Flow:
    source: Point | None
    target: Point | None
    amount: int
    reason: str


@dataclass(frozen=True)
class Outlet:
    point: Point
    maximum: int
    name: str


class CoupledSite(Excavation):
    """Reuse the F3 excavation and F2 ledger in an opt-in finite patch."""

    def __init__(
        self,
        columns: Mapping[Position, Column],
        people: Mapping[int, Point],
        *,
        levels: range,
        outlets: tuple[Outlet, ...] = (),
        plate: Plate = Plate(),
        water_domain: int | None = None,
    ) -> None:
        if plate.load_limit < 1:
            raise ValueError("A plate requires a positive load limit.")
        self.plate = plate
        self.face: Face | None = None
        super().__init__(columns, people)
        points = sorted((x, y, z) for x, y in columns for z in levels)
        # WaterLedger has 2-D keys. Give each physical voxel its own key and
        # translate back to a real 3-D address at the logging boundary.
        kind = WaterKind.SURFACE if water_domain is None else WaterKind.VOXEL
        domain = 0 if water_domain is None else water_domain
        self.keys = {
            point: Reservoir(kind, (index, domain))
            for index, point in enumerate(points)
        }
        self.points = {reservoir: point for point, reservoir in self.keys.items()}
        self.water = WaterLedger(dict.fromkeys(self.keys.values(), WATER_CAPACITY), {})
        self.outlets = outlets
        if any(
            outlet.point not in self.keys or outlet.maximum < 1 for outlet in outlets
        ):
            raise ValueError("An outlet needs a water cell and positive rate.")
        self.tick = 0

    def _supported(self, face: Face, solid: Callable[[Point], bool]) -> bool:
        # Positive and negative sides are both tested. Opposed contacts anchor
        # a plate on its tangent edges, independently of any declared task.
        axes = (
            SURFACE_NORMALS
            if face.normal is Normal.Z
            else tuple(axis for axis in SURFACE_NORMALS if axis is not face.normal)
        )
        return any(
            solid(translate(side, axis, -1)) and solid(translate(side, axis, 1))
            for side in (face.point, face.other)
            for axis in axes
        )

    def _reachable_face(self, actor: int, face: Face) -> bool:
        x, y, z = self.people[actor]
        return any(
            abs(x - u) + abs(y - v) <= 1 and abs(z - w) <= 2
            for u, v, w in (face.point, face.other)
        )

    def attach(self, actor: int, face: Face) -> WorkResult:
        if self.face is not None:
            return WorkResult(False, "plate_already_mounted")
        if not self._reachable_face(actor, face):
            return WorkResult(False, "out_of_work_reach")
        if any(
            p[:2] not in self.base or not LOWEST < p[2] < HIGHEST or self.solid(p)
            for p in (face.point, face.other)
        ):
            return WorkResult(False, "face_requires_open_cells")
        if not self._supported(face, self.solid):
            return WorkResult(False, "missing_opposed_contacts")
        self.face = face
        return WorkResult(True, "mounted", 3, self.plate.id)

    def detach(self, actor: int) -> WorkResult:
        if self.face is None:
            return WorkResult(False, "plate_is_loose")
        if not self._reachable_face(actor, self.face):
            return WorkResult(False, "out_of_work_reach")
        if self.face.normal is Normal.Z and self.face.point in self.people.values():
            return WorkResult(False, "occupied_support")
        self.face = None
        return WorkResult(True, "recovered", 1, self.plate.id)

    def standable(self, point: Point) -> bool:
        x, y, z = point
        return super().standable(point) or (
            self.face == Face(point, Normal.Z)
            and (x, y) in self.base
            and LOWEST < z < HIGHEST - 1
            and not self.solid(point)
            and not self.solid((x, y, z + 1))
        )

    def depth(self, point: Point) -> int:
        key = self.keys.get(point)
        return self.water.stock(key) if key is not None else 0

    def walk(self, actor: int, target: Point, *, load: int = 1) -> WorkResult:
        if load < 1:
            raise ValueError("Walking requires a positive load.")
        origin = self.people[actor]
        x, y, z = origin
        u, v, height = target
        if (
            abs(x - u) + abs(y - v) == 1
            and abs(z - height) <= 1
            and self.standable(target)
        ):
            if self.face == Face(target, Normal.Z) and load > self.plate.load_limit:
                return WorkResult(False, "plate_overloaded")
            axis = Normal.X if x != u else Normal.Y
            if self.face is not None and self.face.normal is axis:
                boundary = max((x, y), (u, v))
                if (
                    self.face.point[:2] == boundary
                    and min(z, height) <= self.face.point[2] <= max(z, height) + 1
                ):
                    return WorkResult(False, "plate_blocks_step")
            if self.depth(target) >= FLOODED_AT:
                return WorkResult(False, "flooded")
        # A flooded origin can still be left, provided the destination is safe.
        return super().walk(actor, target)

    def cut(self, actor: int, target: Point) -> WorkResult:
        if error := self._valid_work(actor, target):
            return WorkResult(False, error)
        if (
            self.face is not None
            and self.solid(target)
            and not self._supported(
                self.face, lambda point: point != target and self.solid(point)
            )
        ):
            return WorkResult(False, "cut_would_unseat_plate")
        return super().cut(actor, target)

    def fill(self, actor: int, target: Point) -> WorkResult:
        if error := self._valid_work(actor, target):
            return WorkResult(False, error)
        if self.depth(target):
            return WorkResult(False, "wet_voxel_conflict")
        if self.face is not None and target in (self.face.point, self.face.other):
            return WorkResult(False, "plate_contact_occupied")
        return super().fill(actor, target)

    def _water_open(self, point: Point) -> bool:
        return point in self.keys and not self.solid(point)

    def _blocked(self, source: Point, target: Point, axis: Normal) -> bool:
        return not self.plate.permeable and self.face == Face.between(
            source, target, axis
        )

    def _flows(self) -> None:
        level = {
            point: self.depth(point) for point in self.keys if self._water_open(point)
        }
        remaining = level.copy()
        incoming = dict.fromkeys(level, 0)
        claims = []
        for source, stock in sorted(level.items()):
            if not stock:
                continue
            down = translate(source, Normal.Z, -1)
            if (
                down in level
                and level[down] < WATER_CAPACITY
                and not self._blocked(source, down, Normal.Z)
            ):
                claims.append(
                    (0, source, down, min(stock, WATER_CAPACITY - level[down]))
                )
                continue
            for axis in SURFACE_NORMALS:
                for delta in (-1, 1):
                    target = translate(source, axis, delta)
                    if target in level and not self._blocked(source, target, axis):
                        difference = stock - level[target]
                        if difference >= 2:
                            claims.append((1, source, target, difference // 2))

        # Resolve one unit per claim in each round from opening stocks. The
        # stable tie order alternates, so a coordinate cannot always win a tie.
        claims.sort(key=lambda claim: (claim[1], claim[2]), reverse=self.tick % 2 == 0)
        claims.sort(key=lambda claim: claim[0])
        completed: dict[tuple[Point, Point], int] = {}
        for index in range(WATER_CAPACITY):
            for _, source, target, requested in claims:
                if (
                    index < requested
                    and remaining[source]
                    and level[target] + incoming[target] < WATER_CAPACITY
                ):
                    remaining[source] -= 1
                    incoming[target] += 1
                    edge = source, target
                    completed[edge] = completed.get(edge, 0) + 1
        for (source, target), amount in completed.items():
            moved = self.water.transfer(
                "flow", amount, source=self.keys[source], target=self.keys[target]
            )
            if moved != amount:
                raise RuntimeError("Water allocations did not survive commit.")

    def route_water(self, rain: Mapping[Point, int]) -> tuple[Flow, ...]:
        """Apply local inputs and flow inside the owner's open ledger tick."""
        if any(
            units < 0 or not self._water_open(point) for point, units in rain.items()
        ):
            raise ValueError(
                "Rain requires an open input voxel and nonnegative amount."
            )
        self.tick += 1
        bypasses = []
        for point, units in sorted(rain.items()):
            admitted = self.water.transfer("rain", units, target=self.keys[point])
            if admitted != units:
                bypasses.append(Flow(point, None, units - admitted, "rain_bypass"))
        # Outlets consume existing water. They cannot withdraw next-stage
        # inflow credited by a neighboring voxel on this same tick.
        for outlet in self.outlets:
            if self._water_open(outlet.point):
                self.water.transfer(
                    outlet.name, outlet.maximum, source=self.keys[outlet.point]
                )
        self._flows()
        if any(self.solid(point) and self.depth(point) for point in self.keys):
            raise RuntimeError("Water occupies soil.")
        return tuple(bypasses)

    def advance_water(self, rain: Mapping[Point, int]) -> tuple[Flow, ...]:
        """Advance and reconcile a stand-alone site."""
        starting = self.water.stocks.copy()
        bypasses = self.route_water(rain)
        changes = self.water.settle(starting)
        return (
            *bypasses,
            *(
                Flow(
                    self.points.get(change.source)
                    if change.source is not None
                    else None,
                    self.points.get(change.target)
                    if change.target is not None
                    else None,
                    change.amount,
                    change.reason,
                )
                for change in changes
            ),
        )
