from __future__ import annotations

import argparse
import json
from pathlib import Path

from characterization.core import CharacterizationConfig, generate_characterization


def _parse_match_ids(value: str | None) -> tuple[int, ...] | None:
    if value is None or str(value).strip() == "":
        return None
    return tuple(int(part.strip()) for part in str(value).split(",") if part.strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate auditable sequence/entity characterization tables aligned to FC-JEPA latent stores."
    )
    parser.add_argument("--store_dir", required=True, type=str)
    parser.add_argument("--lmdb_root", required=True, type=str)
    parser.add_argument("--tracking_root", required=True, type=str)
    parser.add_argument(
        "--event_root",
        default=None,
        type=str,
        help="Optional provider event JSON root. If omitted, events are auto-discovered from tracking_root.",
    )
    parser.add_argument(
        "--season-id",
        "--season_id",
        dest="season_id",
        default=None,
        type=str,
        help=(
            "Season label for a mixed latent store, for example 23/24 or 24-25. "
            "When supplied, match ids are inferred from --event_root."
        ),
    )
    parser.add_argument("--out_dir", required=True, type=str)
    parser.add_argument(
        "--match_ids",
        default=None,
        type=str,
        help="Optional comma-separated match ids. Do not combine with --season-id.",
    )
    parser.add_argument(
        "--num_matches",
        default=None,
        type=int,
        help="Process this many not-yet-completed matches selected from the latent metadata.",
    )
    parser.add_argument("--limit", default=None, type=int, help="Optional row limit for smoke tests.")
    parser.add_argument("--force", action="store_true", help="Reprocess matches even if outputs already exist.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = CharacterizationConfig(
        store_dir=Path(args.store_dir),
        lmdb_root=Path(args.lmdb_root),
        tracking_root=Path(args.tracking_root),
        event_root=Path(args.event_root) if args.event_root else None,
        season_id=args.season_id,
        out_dir=Path(args.out_dir),
        match_ids=_parse_match_ids(args.match_ids),
        num_matches=args.num_matches,
        limit=args.limit,
        force=bool(args.force),
        verbose=bool(args.verbose),
    )
    manifest = generate_characterization(cfg)
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
