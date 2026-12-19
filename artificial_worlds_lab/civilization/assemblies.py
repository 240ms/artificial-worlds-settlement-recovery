"""Seat an aligned part and derive traversal and cover from its occupied span."""

from collections.abc import Set
from dataclasses import dataclass

from ..world import Position
from .manufacturing import Shape, WorkResult, Workshop

type Point = tuple[int, int, int]


@dataclass(frozen=True)
class Seat:
    point: Point
    opening: tuple[int, int]
    limit: int


@dataclass(frozen=True)
class Span:
    left: Point
    right: Point
    piece: int

    @property
    def distance(self) -> int:
        return abs(self.right[0] - self.left[0]) + abs(self.right[1] - self.left[1])

    def points(self) -> tuple[Point, ...]:
        x, y, z = self.left
        dx = (self.right[0] > x) - (self.right[0] < x)
        dy = (self.right[1] > y) - (self.right[1] < y)
        return tuple(
            (x + offset * dx, y + offset * dy, z) for offset in range(self.distance + 1)
        )


class Assemblies:
    """Both uses share contact, alignment, support and load rules."""

    def __init__(self, workshop: Workshop, seats: tuple[Seat, ...]) -> None:
        self.workshop = workshop
        self.seats = {seat.point: seat for seat in seats}
        if any(min(*seat.opening, seat.limit) < 1 for seat in seats) or len(
            self.seats
        ) != len(seats):
            raise ValueError(
                "Provide unique seats with positive clearances and limits."
            )
        self.spans: dict[int, Span] = {}
        self.removed_seats: dict[Point, Seat] = {}

    def join(
        self,
        piece: int,
        first: Point,
        second: Point,
        occupied: Set[Point] = frozenset(),
    ) -> WorkResult:
        if piece not in self.workshop.available:
            return WorkResult(False, "part_unavailable", part=piece)
        if first not in self.seats or second not in self.seats:
            return WorkResult(False, "missing_support", part=piece)
        if first[2] != second[2] or (first[0] == second[0]) == (first[1] == second[1]):
            return WorkResult(False, "misaligned_seats", part=piece)
        span = Span(first, second, piece)
        shape: Shape = self.workshop.parts[piece].shape
        if shape.length != span.distance + 1:
            return WorkResult(False, "length_mismatch", part=piece)
        if any(
            shape.width > seat.opening[0] or shape.depth > seat.opening[1]
            for seat in (self.seats[first], self.seats[second])
        ):
            return WorkResult(False, "profile_mismatch", part=piece)
        occupied_points = {
            point for other in self.spans.values() for point in other.points()
        }
        if any(
            point in occupied_points or point in occupied for point in span.points()
        ):
            return WorkResult(False, "space_occupied", part=piece)
        if self.workshop.parts[piece].capacity(span.distance) == 0:
            return WorkResult(False, "unsound_part", part=piece)
        self.workshop.attach(piece)
        self.spans[piece] = span
        return WorkResult(True, "joined", 2, piece)

    def capacity(self, piece: int) -> int:
        span = self.spans.get(piece)
        if span is None:
            return 0
        return min(
            self.workshop.parts[piece].capacity(span.distance),
            self.seats[span.left].limit,
            self.seats[span.right].limit,
        )

    def disassemble(self, piece: int, standing: Set[Point] = frozenset()) -> WorkResult:
        if (span := self.spans.get(piece)) is None:
            return WorkResult(False, "part_not_joined", part=piece)
        if any(point in standing for point in span.points()):
            return WorkResult(False, "occupied_span", part=piece)
        del self.spans[piece]
        self.workshop.recover(piece)
        return WorkResult(True, "recovered", 1, piece)

    def remove_seat(
        self, point: Point, standing: Set[Point] = frozenset()
    ) -> WorkResult:
        if point not in self.seats:
            return WorkResult(False, "missing_support")
        if point in standing:
            return WorkResult(False, "occupied_support")
        for piece, span in self.spans.items():
            if point in (span.left, span.right):
                recovered = self.disassemble(piece, standing)
                if recovered.accepted:
                    self.removed_seats[point] = self.seats.pop(point)
                    return WorkResult(
                        True, "support_removed", recovered.work + 1, piece
                    )
                return recovered
        self.removed_seats[point] = self.seats.pop(point)
        return WorkResult(True, "support_removed", 1)

    def restore_seat(self, point: Point) -> WorkResult:
        if point not in self.removed_seats:
            return WorkResult(False, "no_recovered_support")
        self.seats[point] = self.removed_seats.pop(point)
        return WorkResult(True, "support_restored", 1)

    def crossings(self, height: int, load: int) -> frozenset[Position]:
        return frozenset(
            (x, y)
            for piece, span in self.spans.items()
            if self.capacity(piece) >= load
            for x, y, z in span.points()
            if z == height
        )

    def covered(self, point: Point, load: int) -> bool:
        x, y, z = point
        return any(
            self.capacity(part) >= load
            and any(px == x and py == y and top > z for px, py, top in span.points())
            for part, span in self.spans.items()
        )

    def use(self, piece: int, load: int) -> WorkResult:
        if load < 1:
            raise ValueError("Use requires a positive load.")
        if self.capacity(piece) < load:
            return WorkResult(False, "load_exceeds_capacity", part=piece)
        self.workshop.record_use(piece)
        return WorkResult(True, "loaded", 1, piece)
