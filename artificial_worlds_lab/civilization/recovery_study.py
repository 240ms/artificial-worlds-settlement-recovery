"""Archive, explore and verify the paired settlement recovery study."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import duckdb

from ..archive import fingerprint, source_provenance, write_json, write_parquet_table
from .recovery_analysis import effect, paired, replay_keys
from .recovery_trials import Case, study_cases
from .recovery_world import MODEL, PREFIX, RESIDENT_RULES, FitPlate

SCHEMA = 1
MODULES = (
    "recovery_world",
    "recovery_policy",
    "recovery_trials",
    "recovery_analysis",
    "recovery_study",
    "settlement",
    "landscape",
    "coupled_substrate",
    "excavation",
    "environment_water",
    "manufacturing",
    "terrain_edits",
    "assemblies",
    "actions",
    "resources",
)
MODEL_FILES = ("world.py",) + tuple(f"civilization/{name}.py" for name in MODULES)
REPLAY = Path(__file__).with_name("recovery_evidence") / "replay.html"
COLUMNS = {
    "outcomes": (
        ("run_id", "VARCHAR"),
        ("pair_id", "VARCHAR"),
        ("family", "VARCHAR"),
        ("seed", "INTEGER"),
        ("mode", "VARCHAR"),
        ("checkpoint_people", "INTEGER"),
        ("meal_slots", "INTEGER"),
        ("missed_meals", "INTEGER"),
        ("alive", "INTEGER"),
        ("work", "INTEGER"),
        ("food_gathered", "INTEGER"),
        ("food_deposited", "INTEGER"),
        ("actual_faults", "INTEGER"),
        ("repairs", "INTEGER"),
        ("plate_entries", "INTEGER"),
        ("first_repair_by", "INTEGER"),
        ("private_failures", "INTEGER"),
    ),
    "events": (
        ("run_id", "VARCHAR"),
        ("tick", "INTEGER"),
        ("sequence", "INTEGER"),
        ("kind", "VARCHAR"),
        ("actor", "INTEGER"),
        ("x", "INTEGER"),
        ("y", "INTEGER"),
        ("amount", "INTEGER"),
        ("detail", "VARCHAR"),
        ("related", "INTEGER[]"),
    ),
    "decisions": (
        ("run_id", "VARCHAR"),
        ("tick", "INTEGER"),
        ("actor", "INTEGER"),
        ("route", "VARCHAR"),
        ("action", "VARCHAR"),
        ("reason", "VARCHAR"),
        ("reliability", "DOUBLE"),
        ("sample", "BOOLEAN"),
        ("success_memory", "INTEGER"),
        ("failure_memory", "INTEGER"),
        ("candidate_options", "VARCHAR"),
    ),
}
ORDER = {
    "outcomes": "run_id",
    "events": "run_id, tick, sequence",
    "decisions": "run_id, tick, actor",
}


@dataclass(frozen=True)
class Evidence:
    data: dict[str, object]
    source: dict[str, object]
    rows: dict[str, list[tuple[object, ...]]]

    @property
    def counts(self) -> dict[str, int]:
        return {name: len(row) for name, row in self.rows.items()}


def _replay(case: Case, run_id: str) -> dict[str, object]:
    record = asdict(case)
    for frame, captured in zip(case.frames, record["frames"], strict=True):
        for (_, decision), (_, display) in zip(
            frame.decisions, captured["decisions"], strict=True
        ):
            display["action"] = (
                "mount plate"
                if isinstance(decision.intent, FitPlate)
                else decision.intent.action
            )
    return {"id": run_id, **record}


def collect(*, pilot: bool) -> Evidence:
    source = source_provenance(MODEL_FILES)
    cases = study_cases(pilot=pilot)
    deltas = paired(cases)
    keep = replay_keys(deltas)
    replays = []
    rows: dict[str, list[tuple[object, ...]]] = {name: [] for name in COLUMNS}
    for case in cases:
        site = case.site
        pair_id = fingerprint(
            {
                "schema": SCHEMA,
                "source": source["model_digest"],
                "python": source["python"],
                "site": asdict(site),
            }
        )
        run_id = fingerprint({"pair_id": pair_id, "mode": case.mode})
        rows["outcomes"].append(
            (
                run_id,
                pair_id,
                site.family,
                site.seed,
                case.mode,
                *asdict(case.summary).values(),
            )
        )
        if (site.family, site.seed) in keep:
            replays.append(_replay(case, run_id))
        for frame in case.frames:
            for seq, event in enumerate(frame.events):
                rows["events"].append(
                    (
                        run_id,
                        frame.tick,
                        seq,
                        event.kind,
                        event.person,
                        *(event.position or (None, None)),
                        event.amount,
                        event.detail,
                        list(event.related),
                    )
                )
            for actor, decision in frame.decisions:
                rows["decisions"].append(
                    (
                        run_id,
                        frame.tick,
                        actor,
                        decision.route,
                        "mount_plate"
                        if isinstance(decision.intent, FitPlate)
                        else decision.intent.action,
                        decision.reason,
                        decision.confidence,
                        decision.sample,
                        decision.successes,
                        decision.failures,
                        json.dumps(
                            [asdict(o) for o in decision.options], separators=(",", ":")
                        ),
                    )
                )
    return Evidence(
        {
            "schema": SCHEMA,
            "model": MODEL,
            "pilot": pilot,
            "prefix": PREFIX,
            "meal_interval": RESIDENT_RULES.meal_interval,
            "effect": asdict(effect(deltas)),
            "adaptation": asdict(effect(deltas, adapting=True)),
            "worlds": [asdict(delta) for delta in deltas],
            "replay_order": keep,
            "replays": replays,
        },
        source,
        rows,
    )


def page(evidence: Evidence) -> bytes:
    payload = json.dumps(
        evidence.data, separators=(",", ":"), ensure_ascii=True
    ).replace("<", r"\u003c")
    return (
        REPLAY.read_text(encoding="utf-8")
        .replace("<!-- STUDY -->", payload, 1)
        .encode("utf-8")
    )


def export(root: Path, *, pilot: bool = False) -> Path:
    attempt = uuid4().hex
    target = root / attempt
    target.mkdir(parents=True)
    identity = {"attempt_id": attempt, "schema": SCHEMA, "model": MODEL, "pilot": pilot}
    write_json(target / "manifest.json", {**identity, "status": "running"})
    try:
        evidence = collect(pilot=pilot)
        write_json(target / "report.json", evidence.data)
        with duckdb.connect() as connection:
            for name, rows in evidence.rows.items():
                write_parquet_table(
                    connection, target / f"{name}.parquet", COLUMNS[name], rows
                )
        (target / "index.html").write_bytes(page(evidence))
        write_json(
            target / "manifest.json",
            {
                **identity,
                "status": "complete",
                "source": evidence.source,
                "row_counts": evidence.counts,
                "digest": fingerprint(evidence.data),
            },
        )
    except Exception:
        write_json(target / "manifest.json", {**identity, "status": "failed"})
        raise
    return target


def verify(target: Path) -> dict[str, int]:
    manifest = json.loads((target / "manifest.json").read_bytes())
    if (manifest["model"], manifest["schema"], manifest["status"]) != (
        MODEL,
        SCHEMA,
        "complete",
    ):
        raise ValueError("Expected a complete recovery study.")
    evidence = collect(pilot=manifest["pilot"])
    for key in ("model_digest", "python", "duckdb"):
        if evidence.source[key] != manifest["source"][key]:
            raise ValueError(f"The current {key} does not match the archive.")
    actual = json.loads((target / "report.json").read_bytes())
    if (
        fingerprint(actual) != manifest["digest"]
        or fingerprint(evidence.data) != manifest["digest"]
        or manifest["row_counts"] != evidence.counts
    ):
        raise ValueError("The recovery report does not match the model rerun.")
    with duckdb.connect() as connection:
        for name, rows in evidence.rows.items():
            result = connection.execute(
                f"SELECT * FROM read_parquet(?) ORDER BY {ORDER[name]}",
                [str(target / f"{name}.parquet")],
            )
            schema = tuple((item[0], str(item[1])) for item in result.description)
            if schema != COLUMNS[name] or result.fetchall() != sorted(rows):
                raise ValueError(f"The {name} rows or schema do not match.")
    if (target / "index.html").read_bytes() != page(evidence):
        raise ValueError("The standalone viewer does not match.")
    return evidence.counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--archive-root", type=Path, default=Path("artifacts/settlement-recovery")
    )
    source.add_argument("--verify", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.verify:
        if args.pilot:
            parser.error("--verify reads the pilot flag from the archive")
        print(f"Verified the report, replay and rows {verify(args.verify)}.")
    else:
        print(export(args.archive_root, pilot=args.pilot))


if __name__ == "__main__":
    main()
