"""Versioned stock, shape, work and provenance rules for physical parts."""

from dataclasses import dataclass, replace
from enum import StrEnum

VERSION = "civilization-manufacture-v1"


class Material(StrEnum):
    WOOD = "wood"
    STONE = "stone"


@dataclass(frozen=True)
class Properties:
    strength: int
    cut_work: int
    wear_per_use: int


PROPERTIES = {
    Material.WOOD: Properties(strength=8, cut_work=1, wear_per_use=1),
    Material.STONE: Properties(strength=15, cut_work=3, wear_per_use=0),
}


@dataclass(frozen=True)
class Shape:
    length: int
    width: int
    depth: int

    def __post_init__(self) -> None:
        if min(self.length, self.width, self.depth) < 1:
            raise ValueError("A solid must have positive dimensions.")

    @property
    def volume(self) -> int:
        return self.length * self.width * self.depth

    def fits_in(self, other: "Shape") -> bool:
        return (
            self.length <= other.length
            and self.width <= other.width
            and self.depth <= other.depth
        )


@dataclass(frozen=True)
class Solid:
    id: int
    material: Material
    shape: Shape
    label: str
    parent: int | None = None
    wear: int = 0

    def capacity(self, span: int) -> int:
        profile = self.shape.width * self.shape.depth
        return max(0, PROPERTIES[self.material].strength * profile // span - self.wear)


@dataclass(frozen=True)
class WorkResult:
    accepted: bool
    reason: str
    work: int = 0
    part: int | None = None
    input_part: int | None = None
    waste: int = 0


class Workshop:
    """Track every part before and after shaping, with a separate waste stock."""

    def __init__(self, raw: tuple[Solid, ...]) -> None:
        self.parts = {solid.id: solid for solid in raw}
        if (
            not raw
            or len(raw) != len(self.parts)
            or any(solid.parent is not None or solid.wear for solid in raw)
        ):
            raise ValueError("Initial lots need unique IDs and no prior work or wear.")
        self.available = set(self.parts)
        self.installed: set[int] = set()
        self.consumed: set[int] = set()
        self.waste = dict.fromkeys(Material, 0)
        self.initial = self.inventory()
        self.next_id = max(self.parts) + 1

    def inventory(self) -> dict[Material, int]:
        stock = {**self.waste}
        for piece in self.available | self.installed:
            part = self.parts[piece]
            stock[part.material] += part.shape.volume
        return stock

    def verify(self) -> None:
        if (
            self.inventory() != self.initial
            or self.available & self.installed
            or self.consumed & (self.available | self.installed)
            or self.available | self.installed | self.consumed != self.parts.keys()
        ):
            raise RuntimeError("The manufactured material stock does not reconcile.")

    def shape(self, input_part: int, shape: Shape, label: str) -> WorkResult:
        if input_part not in self.available:
            return WorkResult(False, "input_unavailable", input_part=input_part)
        original = self.parts[input_part]
        if not shape.fits_in(original.shape) or shape == original.shape:
            return WorkResult(False, "cannot_cut_shape", input_part=input_part)
        offcut = original.shape.volume - shape.volume
        piece = Solid(
            self.next_id,
            original.material,
            shape,
            label,
            parent=input_part,
            wear=original.wear,
        )
        self.parts[piece.id] = piece
        self.next_id += 1
        self.available.remove(input_part)
        self.consumed.add(input_part)
        self.available.add(piece.id)
        self.waste[piece.material] += offcut
        changed_dimensions = sum(
            before != after
            for before, after in zip(
                (original.shape.length, original.shape.width, original.shape.depth),
                (shape.length, shape.width, shape.depth),
                strict=True,
            )
        )
        self.verify()
        return WorkResult(
            True,
            "shaped",
            PROPERTIES[piece.material].cut_work * changed_dimensions,
            piece.id,
            input_part,
            offcut,
        )

    def lineage(self, piece_id: int) -> tuple[int, ...]:
        result = []
        current: int | None = piece_id
        while current is not None:
            result.append(current)
            current = self.parts[current].parent
        return tuple(result)

    def attach(self, piece_id: int) -> None:
        self.available.remove(piece_id)
        self.installed.add(piece_id)
        self.verify()

    def recover(self, piece_id: int) -> None:
        self.installed.remove(piece_id)
        self.available.add(piece_id)
        self.verify()

    def record_use(self, piece_id: int) -> None:
        part = self.parts[piece_id]
        self.parts[piece_id] = replace(
            part, wear=part.wear + PROPERTIES[part.material].wear_per_use
        )
        self.verify()
