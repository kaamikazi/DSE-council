"""Local-only entrypoint for candidate corporate-action recovery.

Reads the immutable end-of-day archive, writes a JSON report and a candidate CSV
calendar, and prints the summary. It performs no download, touches no database, and
approves nothing: every row it emits is `corporate_action_suspected` and awaits human
review.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from app.core.database_identity import REPOSITORY_ROOT
from app.services.corporate_action_recovery import (
    RECOVERY_SCHEMA,
    recover_from_archive,
    write_reports,
)

DEFAULT_ARCHIVE = (
    REPOSITORY_ROOT / "thesis data" / "Mendeley_DSE_Adjusted_and_Unadjusted_2012_to_2026.zip"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recover a candidate DSE corporate-action calendar from adjustment divergence"
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=DEFAULT_ARCHIVE,
        help="Immutable end-of-day archive holding adjusted and unadjusted company series",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for the report and candidate calendar "
            "(default: reports/corporate_actions/<schema version>)"
        ),
    )
    parser.add_argument(
        "--symbol",
        action="append",
        dest="symbols",
        default=None,
        help="Restrict recovery to this trading code; repeatable",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print the summary without writing artifacts",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = recover_from_archive(args.archive, symbols=args.symbols)
    payload: dict[str, object] = dict(report.summary())
    if not args.no_write:
        version = RECOVERY_SCHEMA.split("@", 1)[1]
        output = args.output_dir or (
            REPOSITORY_ROOT / "reports" / "corporate_actions" / f"v{version}"
        )
        written = write_reports(report, output)
        payload["artifacts"] = {key: str(value) for key, value in written.items()}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
