"""Local experiment archives with typed Parquet and one manifest per launch."""

import json
import os
import platform
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import duckdb

from .contact import ContactFrame
from .ecosystem import EcosystemRules
from .recording import RunRecorder, record_pair

ARCHIVE_ROOT = Path("artifacts/runs")
SCHEMA_VERSION = 1
MODEL_FILES = (
    "world.py",
    "engine.py",
    "vision.py",
    "foraging.py",
    "food.py",
    "lifecycle.py",
    "ecosystem.py",
    "island_evolution.py",
    "contact.py",
)
RUN_COLUMNS = (
    ("run_id", "VARCHAR"),
    ("pair_id", "VARCHAR"),
    ("attempt_id", "VARCHAR"),
    ("seed", "VARCHAR"),
    ("condition", "VARCHAR"),
    ("last_tick", "INTEGER"),
)
POPULATION_COLUMNS = (
    ("run_id", "VARCHAR"),
    ("tick", "INTEGER"),
    ("location", "VARCHAR"),
    ("founder", "VARCHAR"),
    ("living", "INTEGER"),
)
EVENT_COLUMNS = (
    ("run_id", "VARCHAR"),
    ("tick", "INTEGER"),
    ("kind", "VARCHAR"),
    ("agent_id", "BIGINT"),
    ("founder", "VARCHAR"),
    ("origin", "VARCHAR"),
    ("destination", "VARCHAR"),
)


@dataclass(frozen=True)
class RunSettings:
    scenario: str
    ticks: int
    open_at: int | None
    rules: EcosystemRules
    transparent_trees: bool = False
    colonization_ticks: int | None = None


def fingerprint(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return sha256(payload).hexdigest()


def _git_output(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def source_provenance(model_files: tuple[str, ...] = MODEL_FILES) -> dict[str, object]:
    package = Path(__file__).resolve().parent
    root = package.parent
    versions = [
        (
            name,
            sha256((package / name).read_text(encoding="utf-8").encode()).hexdigest(),
        )
        for name in model_files
    ]
    revision = _git_output(root, "rev-parse", "HEAD")
    status = _git_output(
        root, "status", "--porcelain", "--", package.name, "requirements.txt"
    )
    return {
        "revision": revision or os.environ.get("AWL_SOURCE_REVISION"),
        "model_digest": fingerprint(versions),
        "source_dirty": bool(status) if status is not None else None,
        "python": platform.python_version(),
        "duckdb": duckdb.__version__,
    }


@dataclass
class RunAttempt:
    recorder: RunRecorder
    pair_id: str
    attempt_id: str
    seed: int
    condition: str
    status: str = "planned"

    def row(self) -> tuple[object, ...]:
        return (
            self.recorder.run_id,
            self.pair_id,
            self.attempt_id,
            str(self.seed),
            self.condition,
            self.recorder.last_tick,
        )

    def manifest_entry(self) -> dict[str, object]:
        entry = dict(zip((name for name, _ in RUN_COLUMNS), self.row(), strict=True))
        return {**entry, "status": self.status}


def write_json(path: Path, data: object) -> None:
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def write_parquet_table(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    columns: tuple[tuple[str, str], ...],
    rows: Sequence[tuple[object, ...]],
) -> None:
    name = path.stem
    connection.execute(
        f"CREATE TABLE {name} ({', '.join(f'{field} {kind}' for field, kind in columns)})"
    )
    if rows:
        # Insert one aligned list per column so DuckDB can write the batch in one statement.
        vectors = [list(column) for column in zip(*rows, strict=True)]
        values = ", ".join("unnest(?)" for _ in columns)
        connection.execute(f"INSERT INTO {name} SELECT {values}", vectors)
    connection.table(name).write_parquet(str(path))


class RunArchive:
    """Write one directory per launch and preserve individual attempts across reruns."""

    def __init__(
        self,
        root: Path,
        settings: RunSettings,
        seeds: tuple[int, ...],
        *,
        purpose: str,
        workers: int = 1,
    ) -> None:
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("The run archive needs a nonempty list of unique seeds.")
        self.settings = settings
        self.seeds = seeds
        self.purpose = purpose
        self.workers = workers
        self.source = source_provenance()
        self.started_at = datetime.now(UTC)
        self.started = perf_counter()
        self.batch_id = f"{self.started_at:%Y%m%dT%H%M%SZ}-{uuid4().hex[:12]}"
        self.path = root / self.batch_id
        self.path.mkdir(parents=True)
        self._exported = False

        conditions = ("open", "closed") if settings.open_at is not None else ("closed",)
        self.attempts = {seed: self._plan_seed(seed, conditions) for seed in seeds}
        self._write_manifest("running")

    def _plan_seed(
        self, seed: int, conditions: tuple[str, ...]
    ) -> tuple[RunAttempt, ...]:
        model_settings = asdict(self.settings)
        del model_settings["colonization_ticks"]
        run_input = {
            "settings": model_settings,
            "model_digest": self.source["model_digest"],
            "python": self.source["python"],
            "seed": seed,
        }
        pair_id = fingerprint(run_input)
        return tuple(
            RunAttempt(
                RunRecorder(fingerprint({"pair_id": pair_id, "condition": condition})),
                pair_id,
                f"{self.batch_id}:{seed}:{condition}",
                seed,
                condition,
            )
            for condition in conditions
        )

    def begin(self, seed: int) -> tuple[RunAttempt, ...]:
        attempts = self.attempts[seed]
        if any(attempt.status != "planned" for attempt in attempts):
            raise ValueError(f"Seed {seed} already started.")
        for attempt in attempts:
            attempt.status = "running"
        self._write_manifest("running")
        return attempts

    def complete_seed(self, seed: int) -> None:
        attempts = self.attempts[seed]
        if any(
            attempt.status != "running"
            or attempt.recorder.last_tick != self.settings.ticks
            for attempt in attempts
        ):
            raise ValueError(f"Seed {seed} did not produce every expected tick.")
        for attempt in attempts:
            attempt.status = "complete"
        self._write_manifest("running")

    def accept_pair(
        self, seed: int, recorders: tuple[RunRecorder, RunRecorder]
    ) -> None:
        """Publish a pair calculated by a worker using the planned run IDs."""
        assignments = tuple(zip(self.attempts[seed], recorders, strict=True))
        if any(
            attempt.status != "running"
            or attempt.recorder.run_id != recorder.run_id
            or recorder.last_tick != self.settings.ticks
            for attempt, recorder in assignments
        ):
            raise ValueError(f"Seed {seed} did not return its expected pair.")
        for attempt, recorder in assignments:
            attempt.recorder = recorder
        self.complete_seed(seed)

    def run_manifest(self) -> list[dict[str, object]]:
        return [
            attempt.manifest_entry()
            for group in self.attempts.values()
            for attempt in group
        ]

    def _write_manifest(self, status: str, error: str | None = None) -> None:
        write_json(
            self.path / "manifest.json",
            {
                "schema_version": SCHEMA_VERSION,
                "batch_id": self.batch_id,
                "status": status,
                "started_at": self.started_at.isoformat(),
                "elapsed_seconds": round(perf_counter() - self.started, 3),
                "purpose": self.purpose,
                "execution": {"workers": self.workers},
                "source": self.source,
                "seeds": list(self.seeds),
                "settings": asdict(self.settings),
                "runs": self.run_manifest(),
                "error": error,
            },
        )

    def _write_tables(self, attempts: list[RunAttempt]) -> None:
        with duckdb.connect() as connection:
            write_parquet_table(
                connection,
                self.path / "runs.parquet",
                RUN_COLUMNS,
                [attempt.row() for attempt in attempts],
            )
            write_parquet_table(
                connection,
                self.path / "population.parquet",
                POPULATION_COLUMNS,
                [row for attempt in attempts for row in attempt.recorder.population],
            )
            write_parquet_table(
                connection,
                self.path / "events.parquet",
                EVENT_COLUMNS,
                [row for attempt in attempts for row in attempt.recorder.events],
            )

    def export(self) -> None:
        attempts = [attempt for group in self.attempts.values() for attempt in group]
        if any(attempt.status != "complete" for attempt in attempts):
            raise ValueError("Every scheduled run must complete before publication.")
        self._write_tables(attempts)
        self._exported = True

    def finish(self) -> None:
        if not self._exported:
            self.export()
        self._write_manifest("complete")

    def fail(self, error: BaseException) -> None:
        attempts = [attempt for group in self.attempts.values() for attempt in group]
        for attempt in attempts:
            if attempt.status == "running":
                attempt.status = "failed"
        self._write_manifest("failed", f"{type(error).__name__}: {error}")
        if not self._exported:
            complete = [attempt for attempt in attempts if attempt.status == "complete"]
            try:
                self._write_tables(complete)
            except Exception as export_error:
                self._write_manifest(
                    "failed", f"{error}; partial export: {export_error}"
                )


@contextmanager
def archive_runs(
    root: Path,
    settings: RunSettings,
    seeds: tuple[int, ...],
    *,
    purpose: str,
    workers: int = 1,
) -> Iterator[RunArchive]:
    archive = RunArchive(root, settings, seeds, purpose=purpose, workers=workers)
    try:
        yield archive
        archive.finish()
    except BaseException as error:
        archive.fail(error)
        raise


def capture_pair(
    archive: RunArchive, seed: int, frames: Iterator[tuple[ContactFrame, ContactFrame]]
) -> Iterator[tuple[ContactFrame, ContactFrame]]:
    """Record a pair as it runs and pass frames through to the caller."""
    open_at = archive.settings.open_at
    if open_at is None:
        raise ValueError("A recorded pair needs a gate opening tick.")
    open_run, closed_run = archive.begin(seed)
    yield from record_pair(
        frames, (open_run.recorder, closed_run.recorder), seed=seed, open_at=open_at
    )
    archive.complete_seed(seed)
