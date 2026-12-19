"""Resolve actions according to world rules and return observations and outcomes."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum

from ..world import Position
from .landscape import MAX_DIG_DEPTH, Landscape, Terrain

HARVEST_FOOD_UNITS = 2


class Verb(StrEnum):
    WAIT = "wait"
    MOVE = "move"
    FORAGE = "forage"
    DIG = "dig"
    PLANT = "plant"
    HARVEST = "harvest"
    GATHER_STONE = "gather_stone"
    SHAPE_STONE = "shape_stone"
    DIG_WITH_TOOL = "dig_with_tool"
    PICK_UP = "pick_up"
    PLACE = "place"


@dataclass(frozen=True)
class Intent:
    verb: Verb
    target: Position | None = None


@dataclass(frozen=True)
class Rules:
    upkeep: int = 1
    energy_per_food: int = 5
    dig_effort: int = 1
    plant_effort: int = 1
    growth_ticks: int = 4
    starting_energy: int = 24
    starting_seeds: int = 2
    shape_effort: int = 1
    tool_durability: int = 3

    def __post_init__(self) -> None:
        if (
            min(
                self.upkeep,
                self.dig_effort,
                self.plant_effort,
                self.starting_seeds,
                self.shape_effort,
            )
            < 0
        ):
            raise ValueError("Effort, upkeep, and seed stock must be nonnegative.")
        if (
            min(
                self.energy_per_food,
                self.growth_ticks,
                self.starting_energy,
                self.tool_durability,
            )
            < 1
        ):
            raise ValueError(
                "Food energy, growth time, starting energy, and tool durability must be positive."
            )


@dataclass(frozen=True)
class Settler:
    id: int
    position: Position
    energy: int
    seeds: int
    stone: int = 0
    tool_uses: int = 0


@dataclass(frozen=True)
class VisibleTile:
    position: Position
    terrain: Terrain
    surface_food: int
    dug_depth: int
    crop_ready_at: int | None
    loose_stone: int = 0
    elevation: int = 0
    has_block: bool = False


@dataclass(frozen=True)
class Observation:
    tick: int
    agent: Settler
    nearby: tuple[VisibleTile, ...]
    choices: tuple[Intent, ...]
    carrying_block: bool = False


@dataclass(frozen=True)
class ActionEvent:
    tick: int
    agent_id: int
    verb: Verb
    target: Position
    outcome: str
    position_before: Position
    position_after: Position
    energy_before: int
    energy_after: int
    seeds_before: int
    seeds_after: int
    food_gained: int
    effort: int
    upkeep: int
    ready_at: int | None
    dug_depth: int | None
    survived: bool
    stone_before: int
    stone_after: int
    tool_uses_before: int
    tool_uses_after: int


@dataclass(frozen=True)
class _Effect:
    outcome: str
    effort: int = 0
    food: int = 0
    seed_change: int = 0
    position: Position | None = None
    ready_at: int | None = None
    dug_depth: int | None = None
    stone_change: int = 0
    tool_change: int = 0


def distance(left: Position, right: Position) -> int:
    return abs(left[0] - right[0]) + abs(left[1] - right[1])


def height_reachable(origin_height: int, target_height: int) -> bool:
    """A settler can climb down or up by at most one level at a time."""
    return abs(origin_height - target_height) <= 1


class Civilization:
    """Mutable local resource stocks owned by a single simulation."""

    def __init__(
        self,
        landscape: Landscape,
        agents: tuple[Settler, ...],
        rules: Rules = Rules(),
        *,
        block: Position | None = None,
    ) -> None:
        self.landscape = landscape
        self.rules = rules
        self.tick = 0
        self.agents = {agent.id: agent for agent in agents}
        if len(self.agents) != len(agents):
            raise ValueError("Agent IDs must be unique.")
        self._surface_food: dict[Position, int] = {}
        self._loose_stone: dict[Position, int] = {}
        self._roots: dict[Position, int] = {}
        self._dug: dict[Position, int] = {}
        self._crops: dict[Position, int] = {}
        self._block_position = block
        self._block_carrier: int | None = None
        if block is not None:
            floor = landscape.tile_at(block)
            if floor is None or not floor.walkable:
                raise ValueError("The block must start on walkable terrain.")
        for y, row in enumerate(landscape.tiles):
            for x, tile in enumerate(row):
                if tile.surface_food:
                    self._surface_food[x, y] = tile.surface_food
                if tile.root_depth is not None:
                    self._roots[x, y] = tile.root_depth
                if tile.loose_stone:
                    self._loose_stone[x, y] = tile.loose_stone
        for agent in agents:
            start = landscape.tile_at(agent.position)
            if start is None or not start.walkable:
                raise ValueError("Agents must start on walkable terrain.")
            if agent.energy <= 0 or min(agent.seeds, agent.stone, agent.tool_uses) < 0:
                raise ValueError(
                    "Agents must start alive with a nonnegative inventory."
                )

    @property
    def block_position(self) -> Position | None:
        return self._block_position

    @property
    def block_carrier(self) -> int | None:
        return self._block_carrier

    def _surface_height(self, position: Position) -> int:
        x, y = position
        return self.landscape.tiles[y][x].elevation + int(
            position == self._block_position
        )

    def observe(self, agent_id: int, radius: int = 3) -> Observation:
        if radius < 1:
            raise ValueError("Local sight must include adjacent tiles.")
        agent = self.agents[agent_id]
        tick = self.tick + 1
        x, y = agent.position
        origin_height = self._surface_height(agent.position)
        carrying_block = self._block_carrier == agent_id
        nearby: list[VisibleTile] = []
        choices = [Intent(Verb.WAIT)]
        for ny in range(
            max(0, y - radius), min(self.landscape.settings.height, y + radius + 1)
        ):
            for nx in range(
                max(0, x - radius), min(self.landscape.settings.width, x + radius + 1)
            ):
                position = nx, ny
                steps = distance(agent.position, position)
                if steps > radius:
                    continue
                tile = self.landscape.tiles[ny][nx]
                food = self._surface_food.get(position, 0)
                dug = self._dug.get(position, 0)
                crop = self._crops.get(position)
                stone = self._loose_stone.get(position, 0)
                has_block = position == self._block_position
                # A policy can see visible crops and past excavation. Buried locations stay hidden.
                nearby.append(
                    VisibleTile(
                        position,
                        tile.terrain,
                        food,
                        dug,
                        crop,
                        stone,
                        tile.elevation,
                        has_block,
                    )
                )
                if steps == 1 and tile.walkable:
                    if height_reachable(origin_height, tile.elevation + int(has_block)):
                        choices.append(Intent(Verb.MOVE, position))
                    if (has_block or carrying_block) and height_reachable(
                        origin_height, tile.elevation
                    ):
                        verb = Verb.PICK_UP if has_block else Verb.PLACE
                        choices.append(Intent(verb, position))
                if position == agent.position:
                    if food:
                        choices.append(Intent(Verb.FORAGE))
                    if dug < MAX_DIG_DEPTH and tile.terrain is not Terrain.FORD:
                        choices.append(Intent(Verb.DIG))
                        if agent.tool_uses:
                            choices.append(Intent(Verb.DIG_WITH_TOOL))
                    if crop is None and tile.can_grow_crop and agent.seeds:
                        choices.append(Intent(Verb.PLANT))
                    if crop is not None and crop <= tick:
                        choices.append(Intent(Verb.HARVEST))
                    if stone:
                        choices.append(Intent(Verb.GATHER_STONE))
                    if agent.stone and not agent.tool_uses:
                        choices.append(Intent(Verb.SHAPE_STONE))
        return Observation(tick, agent, tuple(nearby), tuple(choices), carrying_block)

    def step(self, decisions: Mapping[int, Intent]) -> tuple[ActionEvent, ...]:
        """Apply one decision per living agent and return its observed consequences."""
        tick = self.tick + 1
        agents = sorted(self.agents)
        # Rotate which agent goes first so a fixed ID does not always win a shared tile.
        offset = self.tick % max(1, len(agents))
        events = []
        for agent_id in agents[offset:] + agents[:offset]:
            agent = self.agents[agent_id]
            intent = decisions.get(agent_id, Intent(Verb.WAIT))
            target = intent.target if intent.target is not None else agent.position
            effect = self._apply(agent, intent.verb, target, tick)
            position = (
                effect.position if effect.position is not None else agent.position
            )
            energy = max(
                0,
                agent.energy
                - self.rules.upkeep
                - effect.effort
                + effect.food * self.rules.energy_per_food,
            )
            seeds = agent.seeds + effect.seed_change
            stone = agent.stone + effect.stone_change
            tool_uses = agent.tool_uses + effect.tool_change
            if energy:
                self.agents[agent_id] = replace(
                    agent,
                    position=position,
                    energy=energy,
                    seeds=seeds,
                    stone=stone,
                    tool_uses=tool_uses,
                )
            else:
                del self.agents[agent_id]
                # The physical block survives its carrier.
                if self._block_carrier == agent_id:
                    self._block_carrier = None
                    self._block_position = position
            events.append(
                ActionEvent(
                    tick=tick,
                    agent_id=agent_id,
                    verb=intent.verb,
                    target=target,
                    outcome=effect.outcome,
                    position_before=agent.position,
                    position_after=position,
                    energy_before=agent.energy,
                    energy_after=energy,
                    seeds_before=agent.seeds,
                    seeds_after=seeds,
                    food_gained=effect.food,
                    effort=effect.effort,
                    upkeep=self.rules.upkeep,
                    ready_at=effect.ready_at,
                    dug_depth=effect.dug_depth,
                    survived=bool(energy),
                    stone_before=agent.stone,
                    stone_after=stone,
                    tool_uses_before=agent.tool_uses,
                    tool_uses_after=tool_uses,
                )
            )
        self.tick = tick
        return tuple(events)

    def _apply(
        self, agent: Settler, verb: Verb, target: Position, tick: int
    ) -> _Effect:
        if verb is Verb.WAIT:
            return _Effect("waited")
        tile = self.landscape.tile_at(target)
        if tile is None or not tile.walkable:
            return _Effect("blocked")
        if verb in (Verb.MOVE, Verb.PICK_UP, Verb.PLACE):
            return self._apply_adjacent(agent, verb, target, tile.elevation)
        if target != agent.position:
            return _Effect("out_of_reach")

        match verb:
            case Verb.FORAGE:
                stock = self._surface_food.get(target, 0)
                if not stock:
                    return _Effect("surface_empty")
                self._surface_food[target] = stock - 1
                return _Effect("foraged", food=1)
            case Verb.DIG | Verb.DIG_WITH_TOOL:
                if tile.terrain is Terrain.FORD:
                    return _Effect("unsuitable_ground")
                using_tool = verb is Verb.DIG_WITH_TOOL
                if using_tool and not agent.tool_uses:
                    return _Effect("no_tool")
                return self._dig(target, tile.terrain, using_tool=using_tool)
            case Verb.PLANT:
                if not tile.can_grow_crop:
                    return _Effect("unsuitable_ground")
                if target in self._crops:
                    return _Effect("crop_present")
                if agent.seeds == 0:
                    return _Effect("no_seeds")
                ready = tick + self.rules.growth_ticks
                self._crops[target] = ready
                return _Effect(
                    "planted", self.rules.plant_effort, seed_change=-1, ready_at=ready
                )
            case Verb.HARVEST:
                crop = self._crops.get(target)
                if crop is None:
                    return _Effect("no_crop")
                if crop > tick:
                    return _Effect("crop_growing", ready_at=crop)
                del self._crops[target]
                return _Effect(
                    "harvested", food=HARVEST_FOOD_UNITS, seed_change=1, ready_at=crop
                )
            case Verb.GATHER_STONE:
                stock = self._loose_stone.get(target, 0)
                if not stock:
                    return _Effect("no_loose_stone")
                self._loose_stone[target] = stock - 1
                return _Effect("gathered_stone", stone_change=1)
            case Verb.SHAPE_STONE:
                if not agent.stone:
                    return _Effect("no_stone")
                if agent.tool_uses:
                    return _Effect("tool_present")
                return _Effect(
                    "shaped_tool",
                    self.rules.shape_effort,
                    stone_change=-1,
                    tool_change=self.rules.tool_durability,
                )
        raise ValueError(f"Unsupported action: {verb}")

    def _apply_adjacent(
        self, agent: Settler, verb: Verb, target: Position, floor_height: int
    ) -> _Effect:
        if distance(agent.position, target) != 1:
            return _Effect("out_of_reach")
        origin_height = self._surface_height(agent.position)
        # Movement uses the top of a placed block. Manipulation works at its base.
        height = floor_height
        if verb is Verb.MOVE:
            height += int(target == self._block_position)
        if not height_reachable(origin_height, height):
            return _Effect("blocked_height")
        if verb is Verb.MOVE:
            return _Effect("moved", position=target)
        if verb is Verb.PICK_UP:
            if target != self._block_position:
                return _Effect("no_block")
            self._block_position = None
            self._block_carrier = agent.id
            return _Effect("picked_up")
        if self._block_carrier != agent.id:
            return _Effect("not_carrying_block")
        self._block_position = target
        self._block_carrier = None
        return _Effect("placed")

    def _dig(self, target: Position, terrain: Terrain, *, using_tool: bool) -> _Effect:
        depth = self._dug.get(target, 0)
        if depth >= MAX_DIG_DEPTH:
            return _Effect("depth_limit", dug_depth=depth)
        depth += 1
        self._dug[target] = depth
        # The prototype tool saves effort in the uplands and wears down on any valid dig.
        effort = self.rules.dig_effort
        if using_tool and terrain is Terrain.UPLAND:
            effort = max(0, effort - 1)
        wear = -int(using_tool)
        if self._roots.get(target) == depth:
            del self._roots[target]
            return _Effect(
                "roots_found", effort, food=2, dug_depth=depth, tool_change=wear
            )
        result = "dug_empty" if depth == MAX_DIG_DEPTH else "dug_deeper"
        return _Effect(result, effort, dug_depth=depth, tool_change=wear)
