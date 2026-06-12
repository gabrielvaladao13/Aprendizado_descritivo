from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import pandas as pd

from data.starter import SoccerRawStarter


class TrackingLoader(Protocol):
    def load_match(self, match_id: int | str) -> tuple[pd.DataFrame, pd.DataFrame]:
        ...


@dataclass
class TrackingRootLoader:
    """Load provider tracking directly from a tracking root directory."""

    tracking_root: str | Path
    event_root: str | Path | None = None
    verbose: bool = False

    def __post_init__(self) -> None:
        self.tracking_root = Path(self.tracking_root)
        if not self.tracking_root.exists() or not self.tracking_root.is_dir():
            raise FileNotFoundError(f"tracking_root does not exist: {self.tracking_root}")
        if self.event_root is not None:
            self.event_root = Path(self.event_root)
            if not self.event_root.exists() or not self.event_root.is_dir():
                raise FileNotFoundError(f"event_root does not exist: {self.event_root}")

        starter = SoccerRawStarter.__new__(SoccerRawStarter)
        starter.cfg = SimpleNamespace(
            verbose=bool(self.verbose),
            use_event_data=True,
            prefer_event_sequences=False,
        )
        starter.root_dir = self.tracking_root
        starter.tracking_path = self.tracking_root
        starter.event_roots = (
            [self.event_root]
            if self.event_root is not None
            else _event_roots_for_tracking_root(self.tracking_root)
        )
        starter._match_team_shirt_to_player_id = {}
        starter._match_home_away_team_ids = {}
        starter.match_ids = []
        self._starter = starter

    def load_match(self, match_id: int | str) -> tuple[pd.DataFrame, pd.DataFrame]:
        return self._starter.load_match_direct(str(match_id))


class CachedTrackingLoader:
    def __init__(self, loader: TrackingLoader):
        self.loader = loader
        self._cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def load_match(self, match_id: int | str) -> tuple[pd.DataFrame, pd.DataFrame]:
        key = str(int(match_id))
        if key not in self._cache:
            self._cache[key] = self.loader.load_match(key)
        return self._cache[key]


def discover_event_match_ids(event_root: str | Path) -> tuple[int, ...]:
    """Infer provider match ids from a season-specific event directory."""
    root = Path(event_root)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"event_root does not exist: {root}")

    pattern = re.compile(r"^(\d+)(?:_events)?\.json$")
    match_ids: set[int] = set()
    for event_file in root.rglob("*.json"):
        match = pattern.match(event_file.name)
        if match:
            match_ids.add(int(match.group(1)))
    return tuple(sorted(match_ids))


def _event_roots_for_tracking_root(tracking_root: Path) -> list[Path]:
    parts = list(tracking_root.parts)
    roots: list[Path] = []

    if "tracking" in parts:
        idx = parts.index("tracking")
        event_parts = parts.copy()
        event_parts[idx] = "events"
        roots.append(Path(*event_parts))

        if event_parts:
            season = event_parts[-1]
            alias = _season_alias(season)
            if alias != season:
                aliased = event_parts.copy()
                aliased[-1] = alias
                roots.append(Path(*aliased))

    return [root for root in roots if root.exists() and root.is_dir()]


def _season_alias(season: str) -> str:
    text = str(season)
    if len(text) == 9 and text[4] == "-":
        return f"{text[2:4]}-{text[7:9]}"
    return text
