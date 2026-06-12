from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from latents.load import load_latent_store

from characterization.features import (
    add_match_context_features,
    build_rows_from_tracking_slice,
)
from characterization.rules import apply_label_rules
from characterization.tracking import (
    TrackingLoader,
    TrackingRootLoader,
    discover_event_match_ids,
)


@dataclass(frozen=True)
class CharacterizationConfig:
    store_dir: str | Path
    lmdb_root: str | Path
    tracking_root: str | Path
    out_dir: str | Path
    event_root: str | Path | None = None
    season_id: str | None = None
    match_ids: tuple[int, ...] | None = None
    num_matches: int | None = None
    limit: int | None = None
    force: bool = False
    verbose: bool = False


def generate_characterization(
    cfg: CharacterizationConfig,
    *,
    tracking_loader: TrackingLoader | None = None,
) -> dict[str, Any]:
    store = load_latent_store(cfg.store_dir)
    meta = store.poss_meta.copy()
    meta["poss_row"] = pd.to_numeric(meta["poss_row"], errors="coerce").astype(int)
    meta["match_id"] = pd.to_numeric(meta["match_id"], errors="coerce").astype(int)
    meta["base_idx"] = pd.to_numeric(meta["base_idx"], errors="coerce").astype(int)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inferred_match_ids: tuple[int, ...] | None = None
    if cfg.season_id is not None:
        if cfg.match_ids:
            raise ValueError("Use either season_id or match_ids, not both.")
        if cfg.event_root is None:
            raise ValueError("season_id requires event_root to infer match ids.")
        inferred_match_ids = discover_event_match_ids(cfg.event_root)
        if not inferred_match_ids:
            raise RuntimeError(
                f"No match event files found under {Path(cfg.event_root)} for season_id={cfg.season_id!r}. "
                "Expected names such as '<match_id>.json' or '<match_id>_events.json'."
            )
        keep = set(inferred_match_ids)
        meta = meta[meta["match_id"].isin(keep)].copy()
        if meta.empty:
            raise RuntimeError(
                f"None of the {len(inferred_match_ids)} matches discovered under {Path(cfg.event_root)} "
                f"are present in latent store {Path(cfg.store_dir)}."
            )

    if cfg.match_ids:
        keep = set(int(mid) for mid in cfg.match_ids)
        meta = meta[meta["match_id"].isin(keep)].copy()
    meta = meta.sort_values("poss_row").reset_index(drop=True)
    if cfg.num_matches is not None:
        selected = _select_match_ids(
            meta["match_id"].drop_duplicates().tolist(),
            out_dir=out_dir,
            num_matches=int(cfg.num_matches),
            force=bool(cfg.force),
        )
        meta = meta[meta["match_id"].isin(selected)].copy()
    if cfg.limit is not None:
        meta = meta.head(int(cfg.limit)).copy()

    loader = tracking_loader or TrackingRootLoader(
        cfg.tracking_root,
        event_root=cfg.event_root,
        verbose=cfg.verbose,
    )

    manifest_path = out_dir / "manifest.json"
    match_outputs: list[dict[str, Any]] = []
    counts = {
        "requested_sequences": int(len(meta)),
        "sequence_rows": 0,
        "entity_rows": 0,
        "label_assignments": 0,
        "errors": 0,
        "matches": [],
        "skipped_matches": [],
    }
    label_manifest: dict[str, Any] | None = None

    match_groups = list(meta.groupby("match_id", sort=True))
    for match_id, match_meta in tqdm(
        match_groups,
        total=len(match_groups),
        desc="characterization matches",
        disable=not cfg.verbose,
    ):
        if _match_is_complete(out_dir, int(match_id)) and not cfg.force:
            skipped = _existing_match_result(out_dir, int(match_id))
            match_outputs.append(skipped["outputs"])
            counts["skipped_matches"].append(int(match_id))
            counts["matches"].append(int(match_id))
            continue
        match_result = _process_match(
            match_id=int(match_id),
            match_meta=match_meta,
            loader=loader,
            out_dir=out_dir,
            verbose=cfg.verbose,
        )
        match_outputs.append(match_result["outputs"])
        label_manifest = match_result["label_rules"]
        counts["sequence_rows"] += int(match_result["counts"]["sequence_rows"])
        counts["entity_rows"] += int(match_result["counts"]["entity_rows"])
        counts["label_assignments"] += int(match_result["counts"]["label_assignments"])
        counts["errors"] += int(match_result["counts"]["errors"])
        counts["matches"].append(int(match_id))

    manifest = {
        "schema_version": 1,
        "created_at_unix": time.time(),
        "config": _config_for_manifest(cfg),
        "inputs": {
            "store_dir": str(Path(cfg.store_dir)),
            "lmdb_root": str(Path(cfg.lmdb_root)),
            "tracking_root": str(Path(cfg.tracking_root)),
            "event_root": str(Path(cfg.event_root)) if cfg.event_root is not None else None,
            "event_match_ids_discovered": list(inferred_match_ids)
            if inferred_match_ids is not None
            else None,
            "latent_manifest": store.manifest,
        },
        "outputs": {
            "partitioning": "match_id",
            "matches": match_outputs,
        },
        "counts": counts,
        "label_rules": label_manifest or {"status": "empty"},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest


def _select_match_ids(
    match_ids: list[Any],
    *,
    out_dir: Path,
    num_matches: int,
    force: bool,
) -> list[int]:
    if num_matches <= 0:
        raise ValueError("num_matches must be positive when provided.")
    selected: list[int] = []
    for match_id in match_ids:
        match_id_i = int(match_id)
        if not force and _match_is_complete(out_dir, match_id_i):
            continue
        selected.append(match_id_i)
        if len(selected) >= num_matches:
            break
    return selected


def _match_is_complete(out_dir: Path, match_id: int) -> bool:
    match_dir = out_dir / f"match_id={int(match_id)}"
    required = [
        match_dir / "manifest.json",
        match_dir / "sequence_labels.parquet",
        match_dir / "entity_labels.parquet",
        match_dir / "label_assignments.parquet",
    ]
    return all(path.exists() for path in required)


def _existing_match_result(out_dir: Path, match_id: int) -> dict[str, Any]:
    match_dir = out_dir / f"match_id={int(match_id)}"
    manifest_path = match_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        manifest = {}
    outputs = {
        "match_id": int(match_id),
        "sequence_labels": str(match_dir / "sequence_labels.parquet"),
        "entity_labels": str(match_dir / "entity_labels.parquet"),
        "label_assignments": str(match_dir / "label_assignments.parquet"),
        "errors": str(match_dir / "errors.parquet")
        if (match_dir / "errors.parquet").exists()
        else None,
        "manifest": str(manifest_path),
        "skipped": True,
    }
    return {
        "outputs": outputs,
        "counts": manifest.get(
            "counts",
            {
                "requested_sequences": 0,
                "sequence_rows": 0,
                "entity_rows": 0,
                "label_assignments": 0,
                "errors": 0,
            },
        ),
        "label_rules": manifest.get("label_rules", {"status": "existing"}),
    }


def _process_match(
    *,
    match_id: int,
    match_meta: pd.DataFrame,
    loader: TrackingLoader,
    out_dir: Path,
    verbose: bool,
) -> dict[str, Any]:
    sequence_rows: list[dict[str, Any]] = []
    entity_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    try:
        tracking_df, sequence_meta_df = loader.load_match(match_id)
        tracking_stats = dict(tracking_df.attrs.get("tracking_stats", {}))
    except Exception as exc:
        errors = [
            {
                "poss_row": _safe_meta_int(meta_row, "poss_row"),
                "match_id": _safe_meta_int(meta_row, "match_id"),
                "sequence_id": str(meta_row.get("sequence_id", "")),
                "base_idx": _safe_meta_int(meta_row, "base_idx"),
                "error": str(exc),
            }
            for _idx, meta_row in match_meta.iterrows()
        ]
        return _write_match_outputs(
            match_id=match_id,
            match_meta=match_meta,
            sequence_rows=[],
            entity_rows=[],
            errors=errors,
            out_dir=out_dir,
            tracking_stats={},
        )
    sequence_meta_df = sequence_meta_df.copy()
    if not sequence_meta_df.empty:
        sequence_meta_df["sequence_id"] = pd.to_numeric(
            sequence_meta_df["sequence_id"], errors="coerce"
        )
    selected_sequence_ids = set(
        pd.to_numeric(match_meta["sequence_id"], errors="coerce").dropna().astype(int)
    )
    tracking_by_sequence = _tracking_by_sequence(
        tracking_df,
        match_id=match_id,
        sequence_ids=selected_sequence_ids,
    )
    sequence_meta_by_id = _sequence_meta_by_id(sequence_meta_df)

    iterator = match_meta.iterrows()
    for _idx, meta_row in tqdm(
        iterator,
        total=len(match_meta),
        desc=f"match {match_id}",
        leave=False,
        disable=not verbose,
    ):
        try:
            sequence_id = int(meta_row["sequence_id"])
            sequence_row, sequence_entity_rows = build_rows_from_tracking_slice(
                meta_row=meta_row,
                tracking_df=tracking_by_sequence.get(sequence_id, pd.DataFrame()),
                sequence_meta=sequence_meta_by_id.get(sequence_id),
            )
            sequence_rows.append(sequence_row)
            entity_rows.extend(sequence_entity_rows)
        except Exception as exc:
            errors.append(
                {
                    "poss_row": _safe_meta_int(meta_row, "poss_row"),
                    "match_id": _safe_meta_int(meta_row, "match_id"),
                    "sequence_id": str(meta_row.get("sequence_id", "")),
                    "base_idx": _safe_meta_int(meta_row, "base_idx"),
                    "error": str(exc),
                }
            )

    return _write_match_outputs(
        match_id=match_id,
        match_meta=match_meta,
        sequence_rows=sequence_rows,
        entity_rows=entity_rows,
        errors=errors,
        out_dir=out_dir,
        tracking_stats=tracking_stats,
    )


def _write_match_outputs(
    *,
    match_id: int,
    match_meta: pd.DataFrame,
    sequence_rows: list[dict[str, Any]],
    entity_rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    out_dir: Path,
    tracking_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    match_dir = out_dir / f"match_id={int(match_id)}"
    match_dir.mkdir(parents=True, exist_ok=True)
    sequence_path = match_dir / "sequence_labels.parquet"
    entity_path = match_dir / "entity_labels.parquet"
    label_assignments_path = match_dir / "label_assignments.parquet"
    errors_path = match_dir / "errors.parquet"

    sequence_df = add_match_context_features(pd.DataFrame(sequence_rows))
    entity_df = pd.DataFrame(entity_rows)
    errors_df = pd.DataFrame(errors)
    sequence_df, entity_df, label_assignments_df, label_manifest = apply_label_rules(
        sequence_df,
        entity_df,
    )

    sequence_df.to_parquet(sequence_path, index=False)
    entity_df.to_parquet(entity_path, index=False)
    label_assignments_df.to_parquet(label_assignments_path, index=False)
    if not errors_df.empty:
        errors_df.to_parquet(errors_path, index=False)
    elif errors_path.exists():
        errors_path.unlink()

    match_manifest = {
        "match_id": int(match_id),
        "created_at_unix": time.time(),
        "counts": {
            "requested_sequences": int(len(match_meta)),
            "sequence_rows": int(len(sequence_df)),
            "entity_rows": int(len(entity_df)),
            "label_assignments": int(len(label_assignments_df)),
            "errors": int(len(errors_df)),
        },
        "outputs": {
            "sequence_labels": str(sequence_path),
            "entity_labels": str(entity_path),
            "label_assignments": str(label_assignments_path),
            "errors": str(errors_path) if not errors_df.empty else None,
        },
        "tracking_stats": tracking_stats or {},
    }
    (match_dir / "manifest.json").write_text(
        json.dumps(match_manifest, indent=2, default=str),
        encoding="utf-8",
    )

    return {
        "outputs": {
            "match_id": int(match_id),
            "sequence_labels": str(sequence_path),
            "entity_labels": str(entity_path),
            "label_assignments": str(label_assignments_path),
            "errors": str(errors_path) if not errors_df.empty else None,
            "manifest": str(match_dir / "manifest.json"),
        },
        "counts": match_manifest["counts"],
        "label_rules": label_manifest,
    }


def _config_for_manifest(cfg: CharacterizationConfig) -> dict[str, Any]:
    out = asdict(cfg)
    for key, value in list(out.items()):
        if isinstance(value, Path):
            out[key] = str(value)
        elif isinstance(value, tuple):
            out[key] = list(value)
    return out


def _tracking_by_sequence(
    tracking_df: pd.DataFrame,
    *,
    match_id: int,
    sequence_ids: set[int],
) -> dict[int, pd.DataFrame]:
    if tracking_df.empty:
        return {}
    prepared = tracking_df.copy()
    prepared["match_id"] = pd.to_numeric(prepared["match_id"], errors="coerce")
    prepared["sequence_id"] = pd.to_numeric(prepared["sequence_id"], errors="coerce")
    prepared = prepared[
        (prepared["match_id"] == int(match_id))
        & prepared["sequence_id"].isin(sequence_ids)
    ].drop_duplicates(["sequence_id", "frame_id", "player_id"], keep="first")
    return {
        int(sequence_id): sub.copy()
        for sequence_id, sub in prepared.groupby("sequence_id", sort=False)
    }


def _sequence_meta_by_id(sequence_meta_df: pd.DataFrame) -> dict[int, pd.Series]:
    if sequence_meta_df.empty or "sequence_id" not in sequence_meta_df:
        return {}
    prepared = sequence_meta_df.dropna(subset=["sequence_id"])
    return {
        int(sequence_id): sub.iloc[0]
        for sequence_id, sub in prepared.groupby("sequence_id", sort=False)
    }


def _safe_meta_int(row: pd.Series, key: str) -> int | None:
    try:
        return int(row.get(key))
    except Exception:
        return None
