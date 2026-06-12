from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from data.helpers import DT_DEFAULT, PITCH_L, PITCH_W
from data.views import BALL_PLAYER_ID, IDX_IS_ATTACKING, IDX_IS_BALL, IDX_X, IDX_Y, PAD_ID


@dataclass(frozen=True)
class LmdbWindow:
    key: str
    traj: torch.Tensor
    memory_padding: torch.Tensor
    padding_spatial: torch.Tensor
    padding_temp: torch.Tensor
    slot_to_player_id: torch.Tensor
    slot_to_team_id: torch.Tensor
    attacking_team_id: int
    defending_team_id: int
    flip_lr: int
    has_shot: int
    has_goal: int
    has_set_piece: int
    num_agents: int
    num_frames: int
    extra_meta: dict[str, Any]


@dataclass(frozen=True)
class TrackingSequenceSummary:
    ball_by_frame: pd.DataFrame
    player_groups: dict[int, pd.DataFrame]
    ball_distances: dict[int, np.ndarray]
    opponent_metrics: dict[int, dict[str, Any]]
    context_metrics: dict[str, Any]


def build_rows_from_tracking_slice(
    *,
    meta_row: pd.Series,
    tracking_df: pd.DataFrame,
    sequence_meta: pd.Series | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build both output row families from one already-selected tracking sequence."""
    sub = tracking_df.drop_duplicates(["frame_id", "player_id"], keep="first").copy()
    match_id = int(meta_row["match_id"])
    sequence_id = str(meta_row["sequence_id"])
    if sub.empty:
        raise ValueError(f"No tracking rows for match_id={match_id} sequence_id={sequence_id}")
    seq_meta = sequence_meta if sequence_meta is not None else pd.Series(dtype=object)
    attacking_team_id = _safe_int(_metadata_value(seq_meta, {}, "attacking_team_id"), default=-1)
    summary = _summarize_tracking_sequence(sub, attacking_team_id=attacking_team_id)
    return (
        _build_sequence_row_from_tracking_slice(
            meta_row=meta_row,
            sub=sub,
            sequence_meta=seq_meta,
            summary=summary,
        ),
        _build_entity_rows_from_tracking_slice(
            meta_row=meta_row,
            sub=sub,
            sequence_meta=seq_meta,
            summary=summary,
        ),
    )


def build_sequence_row_from_tracking(
    *,
    meta_row: pd.Series,
    tracking_df: pd.DataFrame,
    sequence_meta: pd.Series | None,
) -> dict[str, Any]:
    sequence_id = str(meta_row["sequence_id"])
    match_id = int(meta_row["match_id"])
    sub = _sequence_tracking_slice(tracking_df, match_id=match_id, sequence_id=sequence_id)
    if sub.empty:
        raise ValueError(f"No tracking rows for match_id={match_id} sequence_id={sequence_id}")
    seq_meta = sequence_meta if sequence_meta is not None else pd.Series(dtype=object)
    attacking_team_id = _safe_int(_metadata_value(seq_meta, {}, "attacking_team_id"), default=-1)
    return _build_sequence_row_from_tracking_slice(
        meta_row=meta_row,
        sub=sub,
        sequence_meta=seq_meta,
        summary=_summarize_tracking_sequence(sub, attacking_team_id=attacking_team_id),
    )


def _build_sequence_row_from_tracking_slice(
    *,
    meta_row: pd.Series,
    sub: pd.DataFrame,
    sequence_meta: pd.Series,
    summary: TrackingSequenceSummary,
) -> dict[str, Any]:
    sequence_id = str(meta_row["sequence_id"])
    match_id = int(meta_row["match_id"])
    frame_tbl = summary.ball_by_frame
    ball_xy = frame_tbl[["ball_x", "ball_y"]].to_numpy(dtype=np.float64)
    frame_ids = frame_tbl["frame_id"].to_numpy(dtype=np.int64)
    game_clock = game_clock_for_model_window(
        sub,
        match_id=match_id,
        sequence_id=sequence_id,
        frame_ids=frame_ids,
    )
    attacking_team_id = _safe_int(_metadata_value(sequence_meta, {}, "attacking_team_id"), default=-1)
    valid_frames = int(len(frame_ids))
    max_players_per_frame = int(
        sub.dropna(subset=["frame_id", "player_id"])
        .groupby("frame_id")["player_id"]
        .nunique()
        .max()
    )
    row = {
        "poss_row": int(meta_row.get("poss_row", -1)),
        "poss_id": str(meta_row.get("poss_id", f"{match_id}_{sequence_id}")),
        "match_id": match_id,
        "sequence_id": sequence_id,
        "base_idx": _safe_int(_metadata_value(meta_row, {}, "base_idx"), default=-1),
        "lmdb_key": None,
        "start_frame": int(frame_ids[0]) if len(frame_ids) else -1,
        "end_frame": int(frame_ids[-1]) if len(frame_ids) else -1,
        "num_frames": valid_frames,
        "duration_sec": _duration_from_game_clock_or_frames(game_clock, valid_frames),
        "attacking_team_id": attacking_team_id,
        "defending_team_id": _safe_int(_metadata_value(sequence_meta, {}, "defending_team_id"), default=-1),
        "flip_lr": _safe_int(_metadata_value(sequence_meta, {}, "flip_lr"), default=0),
        "has_shot": _safe_int(_metadata_value(sequence_meta, {}, "has_shot"), default=0),
        "has_goal": _safe_int(_metadata_value(sequence_meta, {}, "has_goal"), default=0),
        "has_set_piece": _safe_int(_metadata_value(sequence_meta, {}, "has_set_piece"), default=0),
        "is_corner": _safe_int(_metadata_value(sequence_meta, {}, "is_corner"), default=0),
        "is_penalty": _safe_int(_metadata_value(sequence_meta, {}, "is_penalty"), default=0),
        "is_free_kick": _safe_int(_metadata_value(sequence_meta, {}, "is_free_kick"), default=0),
        "is_throw_in": _safe_int(_metadata_value(sequence_meta, {}, "is_throw_in"), default=0),
        "event_count": _safe_int(_metadata_value(sequence_meta, {}, "event_count"), default=0),
        "period_id": _safe_int(_metadata_value(sequence_meta, {}, "period_id"), default=-1),
        "home_team_id": _safe_int(_metadata_value(sequence_meta, {}, "home_team_id"), default=-1),
        "away_team_id": _safe_int(_metadata_value(sequence_meta, {}, "away_team_id"), default=-1),
        "attacking_is_home": _safe_int(_metadata_value(sequence_meta, {}, "attacking_is_home"), default=-1),
        "tracking_frame_count": valid_frames,
        "max_players_per_frame": max_players_per_frame,
        "alignment_warning": "",
        "has_alignment_warning": False,
        "mean_ball_x_norm": float(np.nanmean(ball_xy[:, 0])),
        "mean_ball_y_norm": float(np.nanmean(ball_xy[:, 1])),
        "start_ball_x_norm": float(ball_xy[0, 0]),
        "start_ball_y_norm": float(ball_xy[0, 1]),
        "end_ball_x_norm": float(ball_xy[-1, 0]),
        "end_ball_y_norm": float(ball_xy[-1, 1]),
    }
    row.update(summary.context_metrics)
    row.update(game_clock)
    for col in [
        "event_source",
        "set_piece_coverage",
        "video_url",
        "video_start_time_sec",
        "video_end_time_sec",
        "sequence_start_video_time_milli",
        "sequence_end_video_time_milli",
        "raw_attacking_lr",
    ]:
        if col in sequence_meta.index:
            row[col] = _safe_scalar(sequence_meta[col])
    return row


def build_entity_rows_from_tracking(
    *,
    meta_row: pd.Series,
    tracking_df: pd.DataFrame,
    sequence_meta: pd.Series | None,
) -> list[dict[str, Any]]:
    match_id = int(meta_row["match_id"])
    sequence_id = str(meta_row["sequence_id"])
    sub = _sequence_tracking_slice(tracking_df, match_id=match_id, sequence_id=sequence_id)
    if sub.empty:
        return []
    seq_meta = sequence_meta if sequence_meta is not None else pd.Series(dtype=object)
    attacking_team_id = _safe_int(_metadata_value(seq_meta, {}, "attacking_team_id"), default=-1)
    return _build_entity_rows_from_tracking_slice(
        meta_row=meta_row,
        sub=sub,
        sequence_meta=seq_meta,
        summary=_summarize_tracking_sequence(sub, attacking_team_id=attacking_team_id),
    )


def _build_entity_rows_from_tracking_slice(
    *,
    meta_row: pd.Series,
    sub: pd.DataFrame,
    sequence_meta: pd.Series,
    summary: TrackingSequenceSummary,
) -> list[dict[str, Any]]:
    match_id = int(meta_row["match_id"])
    sequence_id = str(meta_row["sequence_id"])
    attacking_team_id = _safe_int(_metadata_value(sequence_meta, {}, "attacking_team_id"), default=-1)
    rows: list[dict[str, Any]] = []
    for player_id, p in summary.player_groups.items():
        distances = summary.ball_distances.get(player_id)
        team_id = _safe_int(p["team_id"].iloc[0], default=-1)
        xy = p[["x", "y"]].to_numpy(dtype=np.float64)
        rows.append(
            {
                "poss_row": int(meta_row.get("poss_row", -1)),
                "match_id": match_id,
                "sequence_id": sequence_id,
                "base_idx": _safe_int(meta_row.get("base_idx"), default=-1),
                "entity_type": "player",
                "entity_id": int(player_id),
                "agent_slot": int(len(rows)),
                "team_id": int(team_id),
                "is_ball": False,
                "is_attacking_team": bool(team_id == attacking_team_id),
                "valid_frame_count": int(len(p)),
                "mean_x": float(np.nanmean(xy[:, 0])),
                "mean_y": float(np.nanmean(xy[:, 1])),
                "start_x": float(xy[0, 0]),
                "start_y": float(xy[0, 1]),
                "end_x": float(xy[-1, 0]),
                "end_y": float(xy[-1, 1]),
                "mean_distance_to_ball": _safe_float_array_mean(distances),
                "min_distance_to_ball": _safe_float_array_min(distances),
                "mean_distance_to_ball_m": _safe_float_array_mean(distances),
                "min_distance_to_ball_m": _safe_float_array_min(distances),
                **summary.opponent_metrics.get(player_id, _empty_player_opponent_metrics()),
            }
        )
    rows.append(_ball_entity_row(meta_row=meta_row, sub=sub, slot=len(rows)))
    rows.extend(
        _team_rows_from_entity_rows(
            meta_row=meta_row,
            sequence_meta=sequence_meta,
            entity_rows=rows,
        )
    )
    return rows


def unpack_lmdb_item(item: tuple[Any, ...]) -> LmdbWindow:
    if len(item) < 15:
        raise ValueError(f"Unexpected LMDB item length: {len(item)}")
    extra_meta = item[15] if len(item) > 15 and isinstance(item[15], dict) else {}
    return LmdbWindow(
        traj=item[0],
        memory_padding=item[1],
        padding_spatial=item[2],
        padding_temp=item[3],
        slot_to_player_id=item[4],
        slot_to_team_id=item[5],
        attacking_team_id=int(item[6]),
        defending_team_id=int(item[7]),
        flip_lr=int(item[8]),
        has_shot=int(item[9]),
        has_goal=int(item[10]),
        has_set_piece=int(item[11]),
        num_agents=int(item[12]),
        num_frames=int(item[13]),
        key=str(item[14].decode("utf-8") if isinstance(item[14], (bytes, bytearray)) else item[14]),
        extra_meta=dict(extra_meta),
    )


def frame_ids_for_model_window(
    tracking_df: pd.DataFrame,
    *,
    match_id: int,
    sequence_id: int | str,
    num_frames: int,
) -> np.ndarray:
    if tracking_df is None or tracking_df.empty:
        raise ValueError(f"tracking_df is empty for match_id={match_id}")

    df = tracking_df.copy()
    df["match_id"] = pd.to_numeric(df["match_id"], errors="coerce")
    df["sequence_id"] = pd.to_numeric(df["sequence_id"], errors="coerce")
    df["frame_id"] = pd.to_numeric(df["frame_id"], errors="coerce")
    seq_id = int(sequence_id)
    sub = df[(df["match_id"] == int(match_id)) & (df["sequence_id"] == seq_id)].dropna(
        subset=["frame_id"]
    )
    if sub.empty:
        raise ValueError(f"No tracking rows for match_id={match_id} sequence_id={sequence_id}")

    if "elapsed_seconds" in sub.columns and pd.to_numeric(
        sub["elapsed_seconds"], errors="coerce"
    ).notna().any():
        frame_tbl = (
            sub[["frame_id", "elapsed_seconds"]]
            .drop_duplicates("frame_id")
            .assign(elapsed_seconds=lambda x: pd.to_numeric(x["elapsed_seconds"], errors="coerce"))
            .sort_values(["elapsed_seconds", "frame_id"])
        )
        frame_ids_full = frame_tbl["frame_id"].to_numpy(dtype=np.int64)
    else:
        frame_ids_full = np.sort(sub["frame_id"].drop_duplicates().to_numpy(dtype=np.int64))

    if frame_ids_full.size == 0:
        raise ValueError(f"No frame ids for match_id={match_id} sequence_id={sequence_id}")
    if int(num_frames) <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    return frame_ids_full[-int(num_frames) :]


def game_clock_for_model_window(
    tracking_df: pd.DataFrame,
    *,
    match_id: int,
    sequence_id: int | str,
    frame_ids: np.ndarray,
) -> dict[str, float | None]:
    """Extract game-clock timing for the model window from raw/normalized tracking."""
    if tracking_df is None or tracking_df.empty or frame_ids.size == 0:
        return _empty_game_clock()

    df = tracking_df.copy()
    df["match_id"] = pd.to_numeric(df["match_id"], errors="coerce")
    df["sequence_id"] = pd.to_numeric(df["sequence_id"], errors="coerce")
    df["frame_id"] = pd.to_numeric(df["frame_id"], errors="coerce")
    seq_id = int(sequence_id)
    sub = df[
        (df["match_id"] == int(match_id))
        & (df["sequence_id"] == seq_id)
        & (df["frame_id"].isin(frame_ids.astype(np.int64).tolist()))
    ].copy()
    if sub.empty:
        return _empty_game_clock()

    time_col = _first_existing_column(
        sub,
        ["periodGameClockTime", "periodElapsedTime", "elapsed_seconds"],
    )
    if time_col is None:
        return _empty_game_clock()

    frame_clock = (
        sub[["frame_id", time_col]]
        .drop_duplicates("frame_id")
        .assign(**{time_col: lambda x: pd.to_numeric(x[time_col], errors="coerce")})
        .dropna(subset=[time_col])
        .sort_values("frame_id")
    )
    if frame_clock.empty:
        return _empty_game_clock()

    values = frame_clock[time_col].to_numpy(dtype=np.float64)
    start = float(values[0])
    end = float(values[-1])
    return {
        "game_clock_start_sec": start,
        "game_clock_end_sec": end,
        "game_clock_mid_sec": float((start + end) / 2.0),
        "game_clock_duration_sec": float(max(0.0, end - start)),
    }


def _empty_game_clock() -> dict[str, None]:
    return {
        "game_clock_start_sec": None,
        "game_clock_end_sec": None,
        "game_clock_mid_sec": None,
        "game_clock_duration_sec": None,
    }


def _first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _sequence_tracking_slice(
    tracking_df: pd.DataFrame,
    *,
    match_id: int,
    sequence_id: int | str,
) -> pd.DataFrame:
    df = tracking_df.copy()
    df["match_id"] = pd.to_numeric(df["match_id"], errors="coerce")
    df["sequence_id"] = pd.to_numeric(df["sequence_id"], errors="coerce")
    return df[
        (df["match_id"] == int(match_id))
        & (df["sequence_id"] == int(sequence_id))
    ].drop_duplicates(["frame_id", "player_id"], keep="first").copy()


def _duration_from_game_clock_or_frames(
    game_clock: dict[str, float | None],
    valid_frames: int,
) -> float:
    duration = game_clock.get("game_clock_duration_sec")
    if duration is not None and np.isfinite(float(duration)):
        return float(duration)
    return max(0, int(valid_frames) - 1) * float(DT_DEFAULT)


def _summarize_tracking_sequence(
    sub: pd.DataFrame,
    *,
    attacking_team_id: int,
) -> TrackingSequenceSummary:
    ball_by_frame = (
        sub[["frame_id", "ball_x", "ball_y"]]
        .drop_duplicates("frame_id")
        .sort_values("frame_id")
    )
    numeric_player_ids = pd.to_numeric(sub["player_id"], errors="coerce")
    player_ids = sorted(numeric_player_ids.dropna().astype(int).unique())
    player_groups = {
        int(player_id): sub[numeric_player_ids == int(player_id)].sort_values("frame_id")
        for player_id in player_ids
    }

    entity_points = sub[["frame_id", "player_id", "x", "y", "team_id"]].merge(
        ball_by_frame, on="frame_id", how="inner"
    )
    if entity_points.empty:
        ball_distances: dict[int, np.ndarray] = {}
    else:
        entity_points = entity_points.copy()
        entity_points["_ball_distance_m"] = np.linalg.norm(
            _xy_delta_to_meters(
                entity_points[["x", "y"]].to_numpy(dtype=np.float64)
                - entity_points[["ball_x", "ball_y"]].to_numpy(dtype=np.float64)
            ),
            axis=1,
        )
        entity_point_ids = pd.to_numeric(entity_points["player_id"], errors="coerce")
        ball_distances = {
            int(player_id): entity_points.loc[
                entity_point_ids == int(player_id), "_ball_distance_m"
            ].to_numpy(dtype=np.float64)
            for player_id in player_ids
        }

    player_cols = ["frame_id", "player_id", "team_id", "x", "y", "ball_x", "ball_y"]
    players = (
        sub[player_cols]
        .dropna(subset=player_cols)
        .drop_duplicates(["frame_id", "player_id"], keep="first")
        .copy()
    )
    if players.empty:
        return TrackingSequenceSummary(
            ball_by_frame=ball_by_frame,
            player_groups=player_groups,
            ball_distances=ball_distances,
            opponent_metrics={},
            context_metrics=_empty_sequence_context_metrics(),
        )

    resolved_attacking_team_id = int(attacking_team_id)
    if resolved_attacking_team_id < 0:
        resolved_attacking_team_id = _infer_attacking_team_from_rows(players)
    team_ids = sorted(pd.to_numeric(players["team_id"], errors="coerce").dropna().astype(int).unique())
    defending_team_ids = [team_id for team_id in team_ids if team_id != resolved_attacking_team_id]
    structure_teams = {
        "attacking": resolved_attacking_team_id,
        "defensive": int(defending_team_ids[0]) if defending_team_ids else -1,
    }

    count_keys = [
        "num_players_near_ball_2m",
        "num_players_near_ball_5m",
        "num_players_near_ball_10m",
        "num_attackers_near_ball_5m",
        "num_defenders_near_ball_5m",
        "local_attackers_5m",
        "local_defenders_5m",
        "local_attackers_10m",
        "local_defenders_10m",
    ]
    counts = {key: 0 for key in count_keys}
    sums = {key: 0.0 for key in count_keys}
    ball_distance_by_player: dict[int, list[float]] = {int(player_id): [] for player_id in player_ids}
    player_team_by_id = {
        int(player_id): _safe_int(group["team_id"].iloc[0], default=-1)
        for player_id, group in player_groups.items()
    }
    opponent_values: dict[int, dict[str, list[Any]]] = {
        int(player_id): {
            "nearest_distances": [],
            "nearest_ids": [],
            "counts_2m": [],
            "counts_5m": [],
            "counts_10m": [],
        }
        for player_id in player_ids
    }
    structure_values = {
        prefix: {"centroids": [], "widths": [], "depths": [], "compactness": []}
        for prefix in structure_teams
    }
    player_counts_by_team: dict[int, list[int]] = {int(team_id): [] for team_id in team_ids}
    frame_count = 0

    for _frame_id, frame in players.groupby("frame_id"):
        frame_count += 1
        pids = frame["player_id"].to_numpy(dtype=np.int64)
        frame_team_ids = frame["team_id"].to_numpy(dtype=np.int64)
        xy = frame[["x", "y"]].to_numpy(dtype=np.float64)
        xy_m = _xy_norm_to_meters(xy)
        ball_xy = frame[["ball_x", "ball_y"]].iloc[0].to_numpy(dtype=np.float64)
        ball_dists = np.linalg.norm(_xy_delta_to_meters(xy - ball_xy), axis=1)
        is_attacker = frame_team_ids == int(resolved_attacking_team_id)

        frame_counts = {
            "num_players_near_ball_2m": int((ball_dists <= 2.0).sum()),
            "num_players_near_ball_5m": int((ball_dists <= 5.0).sum()),
            "num_players_near_ball_10m": int((ball_dists <= 10.0).sum()),
            "num_attackers_near_ball_5m": int(((ball_dists <= 5.0) & is_attacker).sum()),
            "num_defenders_near_ball_5m": int(((ball_dists <= 5.0) & ~is_attacker).sum()),
            "local_attackers_5m": int(((ball_dists <= 5.0) & is_attacker).sum()),
            "local_defenders_5m": int(((ball_dists <= 5.0) & ~is_attacker).sum()),
            "local_attackers_10m": int(((ball_dists <= 10.0) & is_attacker).sum()),
            "local_defenders_10m": int(((ball_dists <= 10.0) & ~is_attacker).sum()),
        }
        for key, value in frame_counts.items():
            counts[key] = max(counts[key], int(value))
            sums[key] += float(value)
        for player_id, distance in zip(pids, ball_dists):
            ball_distance_by_player.setdefault(int(player_id), []).append(float(distance))

        pairwise_distances = np.linalg.norm(xy_m[:, None, :] - xy_m[None, :, :], axis=2)
        for idx, player_id in enumerate(pids):
            opponent_mask = frame_team_ids != int(frame_team_ids[idx])
            distances = pairwise_distances[idx, opponent_mask]
            if not distances.size:
                continue
            opponent_ids = pids[opponent_mask]
            nearest_idx = int(np.nanargmin(distances))
            accumulator = opponent_values[int(player_id)]
            accumulator["nearest_distances"].append(float(distances[nearest_idx]))
            accumulator["nearest_ids"].append(int(opponent_ids[nearest_idx]))
            accumulator["counts_2m"].append(int((distances <= 2.0).sum()))
            accumulator["counts_5m"].append(int((distances <= 5.0).sum()))
            accumulator["counts_10m"].append(int((distances <= 10.0).sum()))

        for team_id in team_ids:
            team_count = int((frame_team_ids == int(team_id)).sum())
            if team_count:
                player_counts_by_team[int(team_id)].append(team_count)
        for prefix, team_id in structure_teams.items():
            team_xy = xy[frame_team_ids == int(team_id)]
            if not team_xy.size:
                continue
            team_xy_m = _xy_norm_to_meters(team_xy)
            values = structure_values[prefix]
            values["centroids"].append(team_xy.mean(axis=0))
            values["widths"].append(float(team_xy_m[:, 1].max() - team_xy_m[:, 1].min()))
            values["depths"].append(float(team_xy_m[:, 0].max() - team_xy_m[:, 0].min()))
            values["compactness"].append(_mean_pairwise_distance_m(team_xy_m))

    opponent_metrics: dict[int, dict[str, Any]] = {}
    for player_id, values in opponent_values.items():
        nearest_distances = values["nearest_distances"]
        nearest_min_idx = (
            int(np.argmin(np.asarray(nearest_distances, dtype=np.float64)))
            if nearest_distances
            else -1
        )
        opponent_metrics[player_id] = (
            {
                "nearest_opponent_id": int(values["nearest_ids"][nearest_min_idx]),
                "mean_nearest_opponent_distance_m": _safe_float_array_mean(nearest_distances),
                "min_nearest_opponent_distance_m": _safe_float_array_min(nearest_distances),
                "mean_opponents_within_2m": _safe_float_array_mean(values["counts_2m"]),
                "max_opponents_within_2m": _safe_float_array_max(values["counts_2m"]),
                "mean_opponents_within_5m": _safe_float_array_mean(values["counts_5m"]),
                "max_opponents_within_5m": _safe_float_array_max(values["counts_5m"]),
                "mean_opponents_within_10m": _safe_float_array_mean(values["counts_10m"]),
                "max_opponents_within_10m": _safe_float_array_max(values["counts_10m"]),
            }
            if nearest_distances
            else _empty_player_opponent_metrics()
        )

    player_summaries = [
        {
            "entity_id": int(player_id),
            "team_id": player_team_by_id.get(int(player_id), -1),
            "is_attacker": player_team_by_id.get(int(player_id), -1) == resolved_attacking_team_id,
            "min_distance_m": float(np.nanmin(distances)),
        }
        for player_id, distances in ball_distance_by_player.items()
        if distances
    ]
    nearest = _nearest_summary(player_summaries)
    nearest_attacker = _nearest_summary([row for row in player_summaries if row["is_attacker"]])
    nearest_defender = _nearest_summary([row for row in player_summaries if not row["is_attacker"]])
    context_metrics = {
        **counts,
        **{
            f"{key}_mean": (float(value) / float(frame_count)) if frame_count else 0.0
            for key, value in sums.items()
        },
        "nearest_player_to_ball_id": nearest["entity_id"],
        "nearest_player_to_ball_team_id": nearest["team_id"],
        "nearest_player_to_ball_distance_m": nearest["min_distance_m"],
        "nearest_attacker_to_ball_id": nearest_attacker["entity_id"],
        "nearest_attacker_to_ball_distance_m": nearest_attacker["min_distance_m"],
        "nearest_defender_to_ball_id": nearest_defender["entity_id"],
        "nearest_defender_to_ball_distance_m": nearest_defender["min_distance_m"],
    }
    for prefix, values in structure_values.items():
        centroids = values["centroids"]
        if not centroids:
            context_metrics.update(
                {
                    f"{prefix}_centroid_start_x": None,
                    f"{prefix}_centroid_start_y": None,
                    f"{prefix}_centroid_end_x": None,
                    f"{prefix}_centroid_end_y": None,
                    f"{prefix}_centroid_mean_x": None,
                    f"{prefix}_centroid_mean_y": None,
                    f"{prefix}_width_m": None,
                    f"{prefix}_depth_m": None,
                    f"{prefix}_compactness_m": None,
                }
            )
            continue
        centroid_arr = np.asarray(centroids, dtype=np.float64)
        context_metrics.update(
            {
                f"{prefix}_centroid_start_x": float(centroid_arr[0, 0]),
                f"{prefix}_centroid_start_y": float(centroid_arr[0, 1]),
                f"{prefix}_centroid_end_x": float(centroid_arr[-1, 0]),
                f"{prefix}_centroid_end_y": float(centroid_arr[-1, 1]),
                f"{prefix}_centroid_mean_x": float(np.nanmean(centroid_arr[:, 0])),
                f"{prefix}_centroid_mean_y": float(np.nanmean(centroid_arr[:, 1])),
                f"{prefix}_width_m": _safe_float_array_mean(values["widths"]),
                f"{prefix}_depth_m": _safe_float_array_mean(values["depths"]),
                f"{prefix}_compactness_m": _safe_float_array_mean(values["compactness"]),
            }
        )

    defending_team_id = int(defending_team_ids[0]) if defending_team_ids else -1
    context_metrics.update(
        {
            "attacking_players_min": _minimum_player_count(
                player_counts_by_team, resolved_attacking_team_id
            ),
            "defensive_players_min": _minimum_player_count(
                player_counts_by_team, defending_team_id
            ),
            "home_players_min": _minimum_player_count(
                player_counts_by_team, int(team_ids[0]) if team_ids else -1
            ),
            "away_players_min": _minimum_player_count(
                player_counts_by_team, int(team_ids[1]) if len(team_ids) > 1 else -1
            ),
        }
    )
    return TrackingSequenceSummary(
        ball_by_frame=ball_by_frame,
        player_groups=player_groups,
        ball_distances=ball_distances,
        opponent_metrics=opponent_metrics,
        context_metrics=context_metrics,
    )


def _minimum_player_count(counts_by_team: dict[int, list[int]], team_id: int) -> int:
    counts = counts_by_team.get(int(team_id), [])
    return int(min(counts)) if counts else 0


def _tensor_to_numpy(value: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def build_sequence_row(
    *,
    meta_row: pd.Series,
    window: LmdbWindow,
    frame_ids: np.ndarray,
    warnings: list[str],
    game_clock: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    valid_frames = int(window.num_frames)
    duration_sec = max(0, valid_frames - 1) * float(DT_DEFAULT)
    ball_xy = _ball_xy(window)
    if ball_xy is not None and ball_xy.size:
        mean_ball_x = float(np.nanmean(ball_xy[:, 0]))
        mean_ball_y = float(np.nanmean(ball_xy[:, 1]))
        start_ball_x = float(ball_xy[0, 0])
        start_ball_y = float(ball_xy[0, 1])
        end_ball_x = float(ball_xy[-1, 0])
        end_ball_y = float(ball_xy[-1, 1])
    else:
        mean_ball_x = mean_ball_y = start_ball_x = start_ball_y = end_ball_x = end_ball_y = None
    period_id = _safe_int(_metadata_value(meta_row, window.extra_meta, "period_id"), default=-1)
    home_team_id = _safe_int(_metadata_value(meta_row, window.extra_meta, "home_team_id"), default=-1)
    away_team_id = _safe_int(_metadata_value(meta_row, window.extra_meta, "away_team_id"), default=-1)
    attacking_is_home = _metadata_value(meta_row, window.extra_meta, "attacking_is_home")
    context_metrics = _sequence_context_metrics(window)
    row = {
        "poss_row": int(meta_row["poss_row"]),
        "poss_id": str(meta_row.get("poss_id", window.key)),
        "match_id": int(meta_row["match_id"]),
        "sequence_id": str(meta_row["sequence_id"]),
        "base_idx": int(meta_row["base_idx"]),
        "lmdb_key": window.key,
        "start_frame": int(frame_ids[0]) if frame_ids.size else -1,
        "end_frame": int(frame_ids[-1]) if frame_ids.size else -1,
        "num_frames": valid_frames,
        "duration_sec": float(duration_sec),
        "attacking_team_id": int(window.attacking_team_id),
        "defending_team_id": int(window.defending_team_id),
        "flip_lr": int(window.flip_lr),
        "has_shot": int(window.has_shot),
        "has_goal": int(window.has_goal),
        "has_set_piece": int(window.has_set_piece),
        "is_corner": _safe_int(_metadata_value(meta_row, window.extra_meta, "is_corner"), default=0),
        "is_penalty": _safe_int(_metadata_value(meta_row, window.extra_meta, "is_penalty"), default=0),
        "is_free_kick": _safe_int(_metadata_value(meta_row, window.extra_meta, "is_free_kick"), default=0),
        "is_throw_in": _safe_int(_metadata_value(meta_row, window.extra_meta, "is_throw_in"), default=0),
        "event_count": _safe_int(_metadata_value(meta_row, window.extra_meta, "event_count"), default=0),
        "period_id": period_id,
        "home_team_id": home_team_id,
        "away_team_id": away_team_id,
        "attacking_is_home": _safe_int(attacking_is_home, default=-1),
        "tracking_frame_count": int(frame_ids.size),
        "alignment_warning": "; ".join(warnings),
        "has_alignment_warning": bool(warnings),
        "mean_ball_x_norm": mean_ball_x,
        "mean_ball_y_norm": mean_ball_y,
        "start_ball_x_norm": start_ball_x,
        "start_ball_y_norm": start_ball_y,
        "end_ball_x_norm": end_ball_x,
        "end_ball_y_norm": end_ball_y,
    }
    row.update(context_metrics)
    row.update(game_clock or _empty_game_clock())
    for col in [
        "split",
        "video_url",
        "video_start_time_sec",
        "video_end_time_sec",
        "sequence_start_video_time_milli",
        "sequence_end_video_time_milli",
        "raw_attacking_lr",
    ]:
        if col in meta_row.index:
            row[col] = _safe_scalar(meta_row[col])
    return row


def add_match_context_features(sequence_df: pd.DataFrame) -> pd.DataFrame:
    if sequence_df.empty:
        return sequence_df
    df = sequence_df.copy()
    for col in [
        "home_score_before",
        "away_score_before",
        "home_score_after",
        "away_score_after",
        "attacking_score_before",
        "defending_score_before",
        "score_diff_for_attacking",
    ]:
        df[col] = 0

    sort_cols = [
        col
        for col in ["match_id", "period_id", "game_clock_start_sec", "start_frame", "poss_row"]
        if col in df.columns
    ]
    work = df.sort_values(sort_cols, na_position="last") if sort_cols else df.copy()

    for _match_id, idxs in work.groupby("match_id", sort=False).groups.items():
        home_score = 0
        away_score = 0
        for idx in idxs:
            home_id = _safe_int(df.at[idx, "home_team_id"] if "home_team_id" in df.columns else None, default=-1)
            away_id = _safe_int(df.at[idx, "away_team_id"] if "away_team_id" in df.columns else None, default=-1)
            attacking_team_id = _safe_int(
                df.at[idx, "attacking_team_id"] if "attacking_team_id" in df.columns else None,
                default=-1,
            )
            defending_team_id = _safe_int(
                df.at[idx, "defending_team_id"] if "defending_team_id" in df.columns else None,
                default=-1,
            )

            df.at[idx, "home_score_before"] = int(home_score)
            df.at[idx, "away_score_before"] = int(away_score)
            df.at[idx, "attacking_score_before"] = _team_score(
                attacking_team_id, home_id, away_id, home_score, away_score
            )
            df.at[idx, "defending_score_before"] = _team_score(
                defending_team_id, home_id, away_id, home_score, away_score
            )
            df.at[idx, "score_diff_for_attacking"] = (
                int(df.at[idx, "attacking_score_before"])
                - int(df.at[idx, "defending_score_before"])
            )

            if _safe_int(df.at[idx, "has_goal"] if "has_goal" in df.columns else None, default=0) > 0:
                if attacking_team_id == home_id:
                    home_score += 1
                elif attacking_team_id == away_id:
                    away_score += 1

            df.at[idx, "home_score_after"] = int(home_score)
            df.at[idx, "away_score_after"] = int(away_score)
    return df


def _sequence_context_metrics(window: LmdbWindow) -> dict[str, Any]:
    traj = _tensor_to_numpy(window.traj)
    mem_pad = _tensor_to_numpy(window.memory_padding).astype(bool)
    pad_spatial = _tensor_to_numpy(window.padding_spatial).astype(bool)
    slot_to_player_id = _tensor_to_numpy(window.slot_to_player_id).astype(np.int64)
    slot_to_team_id = _tensor_to_numpy(window.slot_to_team_id).astype(np.int64)
    n_frames = int(window.num_frames)

    ball_slot = _find_ball_slot(window, traj, slot_to_player_id)
    if ball_slot is None:
        return _empty_sequence_context_metrics()
    valid_ball = (~mem_pad[ball_slot])[:n_frames]
    if not valid_ball.any():
        return _empty_sequence_context_metrics()
    ball_xy = traj[ball_slot, :n_frames][:, [IDX_X, IDX_Y]]

    player_slots: list[int] = []
    for slot, pid in enumerate(slot_to_player_id.tolist()):
        if slot >= len(pad_spatial) or bool(pad_spatial[slot]):
            continue
        if int(pid) in {int(PAD_ID), int(BALL_PLAYER_ID)}:
            continue
        is_ball = bool((traj[slot, :n_frames, IDX_IS_BALL] > 0.5).any())
        if not is_ball:
            player_slots.append(int(slot))

    player_summaries: list[dict[str, Any]] = []
    counts = {
        "num_players_near_ball_2m": 0,
        "num_players_near_ball_5m": 0,
        "num_players_near_ball_10m": 0,
        "num_attackers_near_ball_5m": 0,
        "num_defenders_near_ball_5m": 0,
        "local_attackers_5m": 0,
        "local_defenders_5m": 0,
        "local_attackers_10m": 0,
        "local_defenders_10m": 0,
    }
    sums = {key: 0.0 for key in counts}
    valid_context_frames = 0

    for t in range(n_frames):
        if not valid_ball[t]:
            continue
        valid_context_frames += 1
        frame_counts = {key: 0 for key in counts}
        for slot in player_slots:
            valid = (not mem_pad[slot, t]) and int(slot_to_player_id[slot]) != int(PAD_ID)
            if not valid:
                continue
            dist_m = _xy_distance_m(traj[slot, t, [IDX_X, IDX_Y]], ball_xy[t])
            is_attacker = int(slot_to_team_id[slot]) == int(window.attacking_team_id)
            if dist_m <= 2.0:
                frame_counts["num_players_near_ball_2m"] += 1
            if dist_m <= 5.0:
                frame_counts["num_players_near_ball_5m"] += 1
                if is_attacker:
                    frame_counts["num_attackers_near_ball_5m"] += 1
                    frame_counts["local_attackers_5m"] += 1
                else:
                    frame_counts["num_defenders_near_ball_5m"] += 1
                    frame_counts["local_defenders_5m"] += 1
            if dist_m <= 10.0:
                frame_counts["num_players_near_ball_10m"] += 1
                if is_attacker:
                    frame_counts["local_attackers_10m"] += 1
                else:
                    frame_counts["local_defenders_10m"] += 1
        for key, value in frame_counts.items():
            counts[key] = max(counts[key], int(value))
            sums[key] += float(value)

    for slot in player_slots:
        valid = (~mem_pad[slot])[:n_frames] & valid_ball
        if not valid.any():
            continue
        player_xy = traj[slot, :n_frames][:, [IDX_X, IDX_Y]]
        distances = np.linalg.norm(_xy_delta_to_meters(player_xy[valid] - ball_xy[valid]), axis=1)
        if not distances.size:
            continue
        player_summaries.append(
            {
                "entity_id": int(slot_to_player_id[slot]),
                "team_id": int(slot_to_team_id[slot]),
                "is_attacker": int(slot_to_team_id[slot]) == int(window.attacking_team_id),
                "min_distance_m": float(np.nanmin(distances)),
            }
        )

    nearest = _nearest_summary(player_summaries)
    nearest_attacker = _nearest_summary([row for row in player_summaries if row["is_attacker"]])
    nearest_defender = _nearest_summary([row for row in player_summaries if not row["is_attacker"]])
    means = {
        f"{key}_mean": (float(value) / float(valid_context_frames))
        if valid_context_frames
        else 0.0
        for key, value in sums.items()
    }
    out = {
        **counts,
        **means,
        "nearest_player_to_ball_id": nearest["entity_id"],
        "nearest_player_to_ball_team_id": nearest["team_id"],
        "nearest_player_to_ball_distance_m": nearest["min_distance_m"],
        "nearest_attacker_to_ball_id": nearest_attacker["entity_id"],
        "nearest_attacker_to_ball_distance_m": nearest_attacker["min_distance_m"],
        "nearest_defender_to_ball_id": nearest_defender["entity_id"],
        "nearest_defender_to_ball_distance_m": nearest_defender["min_distance_m"],
    }
    out.update(
        _team_structure_metrics(
            window=window,
            traj=traj,
            mem_pad=mem_pad,
            pad_spatial=pad_spatial,
            slot_to_player_id=slot_to_player_id,
            slot_to_team_id=slot_to_team_id,
        )
    )
    out.update(
        _player_count_metrics(
            window=window,
            mem_pad=mem_pad,
            pad_spatial=pad_spatial,
            slot_to_player_id=slot_to_player_id,
            slot_to_team_id=slot_to_team_id,
        )
    )
    return out


def _empty_sequence_context_metrics() -> dict[str, Any]:
    out: dict[str, Any] = {
        "nearest_player_to_ball_id": -1,
        "nearest_player_to_ball_team_id": -1,
        "nearest_player_to_ball_distance_m": None,
        "nearest_attacker_to_ball_id": -1,
        "nearest_attacker_to_ball_distance_m": None,
        "nearest_defender_to_ball_id": -1,
        "nearest_defender_to_ball_distance_m": None,
        "num_players_near_ball_2m": 0,
        "num_players_near_ball_5m": 0,
        "num_players_near_ball_10m": 0,
        "num_attackers_near_ball_5m": 0,
        "num_defenders_near_ball_5m": 0,
        "local_attackers_5m": 0,
        "local_defenders_5m": 0,
        "local_attackers_10m": 0,
        "local_defenders_10m": 0,
    }
    out.update({f"{key}_mean": 0.0 for key in list(out) if key.startswith(("num_", "local_"))})
    for prefix in ["attacking", "defensive"]:
        out.update(
            {
                f"{prefix}_centroid_start_x": None,
                f"{prefix}_centroid_start_y": None,
                f"{prefix}_centroid_end_x": None,
                f"{prefix}_centroid_end_y": None,
                f"{prefix}_centroid_mean_x": None,
                f"{prefix}_centroid_mean_y": None,
                f"{prefix}_width_m": None,
                f"{prefix}_depth_m": None,
                f"{prefix}_compactness_m": None,
            }
        )
    for prefix in ["attacking", "defensive", "home", "away"]:
        out.update(
            {
                f"{prefix}_players_start": 0,
                f"{prefix}_players_end": 0,
                f"{prefix}_players_min": 0,
                f"{prefix}_players_max": 0,
                f"{prefix}_players_mean": None,
            }
        )
    return out


def _player_count_metrics(
    *,
    window: LmdbWindow,
    mem_pad: np.ndarray,
    pad_spatial: np.ndarray,
    slot_to_player_id: np.ndarray,
    slot_to_team_id: np.ndarray,
) -> dict[str, Any]:
    team_prefixes = {
        "attacking": int(window.attacking_team_id),
        "defensive": int(window.defending_team_id),
        "home": _safe_int(window.extra_meta.get("home_team_id"), default=-1),
        "away": _safe_int(window.extra_meta.get("away_team_id"), default=-1),
    }
    out: dict[str, Any] = {}
    n_frames = int(window.num_frames)
    for prefix, team_id in team_prefixes.items():
        counts: list[int] = []
        for t in range(n_frames):
            count = 0
            for slot, pid in enumerate(slot_to_player_id.tolist()):
                if slot >= len(pad_spatial) or bool(pad_spatial[slot]):
                    continue
                if int(pid) in {int(PAD_ID), int(BALL_PLAYER_ID)}:
                    continue
                if int(slot_to_team_id[slot]) != int(team_id):
                    continue
                if not bool(mem_pad[slot, t]):
                    count += 1
            counts.append(int(count))
        clean = np.asarray(counts, dtype=np.float64)
        clean = clean[np.isfinite(clean)]
        out.update(
            {
                f"{prefix}_players_start": int(clean[0]) if clean.size else 0,
                f"{prefix}_players_end": int(clean[-1]) if clean.size else 0,
                f"{prefix}_players_min": int(clean.min()) if clean.size else 0,
                f"{prefix}_players_max": int(clean.max()) if clean.size else 0,
                f"{prefix}_players_mean": float(clean.mean()) if clean.size else None,
            }
        )
    return out


def _nearest_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"entity_id": -1, "team_id": -1, "min_distance_m": None}
    return min(rows, key=lambda row: float(row["min_distance_m"]))


def _team_structure_metrics(
    *,
    window: LmdbWindow,
    traj: np.ndarray,
    mem_pad: np.ndarray,
    pad_spatial: np.ndarray,
    slot_to_player_id: np.ndarray,
    slot_to_team_id: np.ndarray,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for prefix, team_id in [
        ("attacking", int(window.attacking_team_id)),
        ("defensive", int(window.defending_team_id)),
    ]:
        out.update(_single_team_structure(prefix, team_id, traj, mem_pad, pad_spatial, slot_to_player_id, slot_to_team_id, int(window.num_frames)))
    return out


def _team_score(
    team_id: int,
    home_team_id: int,
    away_team_id: int,
    home_score: int,
    away_score: int,
) -> int:
    if team_id == home_team_id:
        return int(home_score)
    if team_id == away_team_id:
        return int(away_score)
    return 0


def _infer_attacking_team_from_rows(players: pd.DataFrame) -> int:
    teams = pd.to_numeric(players["team_id"], errors="coerce").dropna().astype(int)
    return int(teams.mode().iloc[0]) if not teams.empty else -1


def _ball_entity_row(*, meta_row: pd.Series, sub: pd.DataFrame, slot: int) -> dict[str, Any]:
    ball = sub[["frame_id", "ball_x", "ball_y"]].drop_duplicates("frame_id").sort_values("frame_id")
    xy = ball[["ball_x", "ball_y"]].to_numpy(dtype=np.float64)
    return {
        "poss_row": int(meta_row.get("poss_row", -1)),
        "match_id": int(meta_row["match_id"]),
        "sequence_id": str(meta_row["sequence_id"]),
        "base_idx": _safe_int(meta_row.get("base_idx"), default=-1),
        "entity_type": "ball",
        "entity_id": int(BALL_PLAYER_ID),
        "agent_slot": int(slot),
        "team_id": -1,
        "is_ball": True,
        "is_attacking_team": False,
        "valid_frame_count": int(len(ball)),
        "mean_x": float(np.nanmean(xy[:, 0])),
        "mean_y": float(np.nanmean(xy[:, 1])),
        "start_x": float(xy[0, 0]),
        "start_y": float(xy[0, 1]),
        "end_x": float(xy[-1, 0]),
        "end_y": float(xy[-1, 1]),
        "mean_distance_to_ball_m": None,
        "min_distance_to_ball_m": None,
        **_empty_player_opponent_metrics(),
    }


def _team_rows_from_entity_rows(
    *,
    meta_row: pd.Series,
    sequence_meta: pd.Series,
    entity_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    out=[]
    for team_id, role in [
        (_safe_int(sequence_meta.get("attacking_team_id"), default=-1), "attacking_team"),
        (_safe_int(sequence_meta.get("defending_team_id"), default=-1), "defending_team"),
    ]:
        players=[row for row in entity_rows if row["entity_type"] == "player" and int(row["team_id"]) == int(team_id)]
        if not players:
            continue
        out.append({
            "poss_row": int(meta_row.get("poss_row", -1)),
            "match_id": int(meta_row["match_id"]),
            "sequence_id": str(meta_row["sequence_id"]),
            "base_idx": _safe_int(meta_row.get("base_idx"), default=-1),
            "entity_type": role,
            "entity_id": int(team_id),
            "agent_slot": -1,
            "team_id": int(team_id),
            "is_ball": False,
            "is_attacking_team": role == "attacking_team",
            "valid_frame_count": int(sum(row["valid_frame_count"] for row in players)),
            "mean_x": _safe_float_array_mean([row["mean_x"] for row in players]),
            "mean_y": _safe_float_array_mean([row["mean_y"] for row in players]),
            "start_x": _safe_float_array_mean([row["start_x"] for row in players]),
            "start_y": _safe_float_array_mean([row["start_y"] for row in players]),
            "end_x": _safe_float_array_mean([row["end_x"] for row in players]),
            "end_y": _safe_float_array_mean([row["end_y"] for row in players]),
            "mean_distance_to_ball_m": _safe_float_array_mean([row["mean_distance_to_ball_m"] for row in players]),
            "min_distance_to_ball_m": _safe_float_array_min([row["min_distance_to_ball_m"] for row in players]),
            **_empty_player_opponent_metrics(),
        })
    return out


def _single_team_structure(
    prefix: str,
    team_id: int,
    traj: np.ndarray,
    mem_pad: np.ndarray,
    pad_spatial: np.ndarray,
    slot_to_player_id: np.ndarray,
    slot_to_team_id: np.ndarray,
    n_frames: int,
) -> dict[str, Any]:
    empty = {
        f"{prefix}_centroid_start_x": None,
        f"{prefix}_centroid_start_y": None,
        f"{prefix}_centroid_end_x": None,
        f"{prefix}_centroid_end_y": None,
        f"{prefix}_centroid_mean_x": None,
        f"{prefix}_centroid_mean_y": None,
        f"{prefix}_width_m": None,
        f"{prefix}_depth_m": None,
        f"{prefix}_compactness_m": None,
    }
    slots = [
        int(slot)
        for slot, pid in enumerate(slot_to_player_id.tolist())
        if slot < len(pad_spatial)
        and not bool(pad_spatial[slot])
        and int(pid) not in {int(PAD_ID), int(BALL_PLAYER_ID)}
        and int(slot_to_team_id[slot]) == int(team_id)
    ]
    if not slots:
        return empty

    centroids: list[np.ndarray] = []
    widths: list[float] = []
    depths: list[float] = []
    compactness: list[float] = []
    for t in range(n_frames):
        frame_xy = []
        for slot in slots:
            if not mem_pad[slot, t]:
                frame_xy.append(traj[slot, t, [IDX_X, IDX_Y]])
        if not frame_xy:
            continue
        xy_norm = np.asarray(frame_xy, dtype=np.float64)
        xy_m = _xy_norm_to_meters(xy_norm)
        centroids.append(xy_norm.mean(axis=0))
        widths.append(float(xy_m[:, 1].max() - xy_m[:, 1].min()))
        depths.append(float(xy_m[:, 0].max() - xy_m[:, 0].min()))
        compactness.append(_mean_pairwise_distance_m(xy_m))

    if not centroids:
        return empty
    centroid_arr = np.asarray(centroids, dtype=np.float64)
    return {
        f"{prefix}_centroid_start_x": float(centroid_arr[0, 0]),
        f"{prefix}_centroid_start_y": float(centroid_arr[0, 1]),
        f"{prefix}_centroid_end_x": float(centroid_arr[-1, 0]),
        f"{prefix}_centroid_end_y": float(centroid_arr[-1, 1]),
        f"{prefix}_centroid_mean_x": float(np.nanmean(centroid_arr[:, 0])),
        f"{prefix}_centroid_mean_y": float(np.nanmean(centroid_arr[:, 1])),
        f"{prefix}_width_m": _safe_float_array_mean(widths),
        f"{prefix}_depth_m": _safe_float_array_mean(depths),
        f"{prefix}_compactness_m": _safe_float_array_mean(compactness),
    }


def _ball_xy(window: LmdbWindow) -> np.ndarray | None:
    traj = _tensor_to_numpy(window.traj)
    mem_pad = _tensor_to_numpy(window.memory_padding).astype(bool)
    slot_to_player_id = _tensor_to_numpy(window.slot_to_player_id).astype(np.int64)
    ball_slot = _find_ball_slot(window, traj, slot_to_player_id)
    if ball_slot is None:
        return None
    valid = (~mem_pad[ball_slot])[: window.num_frames]
    if not valid.any():
        return None
    return traj[ball_slot, : window.num_frames][:, [IDX_X, IDX_Y]][valid]


def _find_ball_slot(
    window: LmdbWindow,
    traj: np.ndarray,
    slot_to_player_id: np.ndarray,
) -> int | None:
    for slot, pid in enumerate(slot_to_player_id.tolist()):
        if int(pid) == int(BALL_PLAYER_ID):
            return int(slot)
    if traj.shape[-1] > IDX_IS_BALL:
        flags = traj[:, : window.num_frames, IDX_IS_BALL] > 0.5
        candidates = np.where(flags.any(axis=1))[0]
        if candidates.size:
            return int(candidates[0])
    return None


def build_entity_rows(*, meta_row: pd.Series, window: LmdbWindow) -> list[dict[str, Any]]:
    traj = _tensor_to_numpy(window.traj)
    mem_pad = _tensor_to_numpy(window.memory_padding).astype(bool)
    pad_spatial = _tensor_to_numpy(window.padding_spatial).astype(bool)
    slot_to_player_id = _tensor_to_numpy(window.slot_to_player_id).astype(np.int64)
    slot_to_team_id = _tensor_to_numpy(window.slot_to_team_id).astype(np.int64)

    rows: list[dict[str, Any]] = []
    poss_row = int(meta_row["poss_row"])
    match_id = int(meta_row["match_id"])
    sequence_id = str(meta_row["sequence_id"])

    ball_slot = None
    for slot, pid in enumerate(slot_to_player_id.tolist()):
        if int(pid) == int(BALL_PLAYER_ID):
            ball_slot = slot
            break
    if ball_slot is None and traj.shape[-1] > IDX_IS_BALL:
        ball_flags = traj[:, :, IDX_IS_BALL] > 0.5
        candidates = np.where(ball_flags.any(axis=1))[0]
        if candidates.size:
            ball_slot = int(candidates[0])

    ball_xy = None
    if ball_slot is not None:
        valid_ball = (~mem_pad[ball_slot])[: window.num_frames]
        if valid_ball.any():
            ball_xy = traj[ball_slot, : window.num_frames][:, [IDX_X, IDX_Y]]

    player_slots = [
        int(slot)
        for slot, pid in enumerate(slot_to_player_id.tolist())
        if int(pid) != int(PAD_ID)
        and int(pid) != int(BALL_PLAYER_ID)
        and slot < len(pad_spatial)
        and not bool(pad_spatial[slot])
        and not bool((traj[slot, : window.num_frames, IDX_IS_BALL] > 0.5).any())
    ]

    for slot, pid in enumerate(slot_to_player_id.tolist()):
        pid_i = int(pid)
        team_i = int(slot_to_team_id[slot])
        if pid_i == int(PAD_ID) or slot >= len(pad_spatial) or bool(pad_spatial[slot]):
            continue

        valid = (~mem_pad[slot])[: window.num_frames]
        if not valid.any():
            continue
        xy = traj[slot, : window.num_frames][:, [IDX_X, IDX_Y]]
        valid_xy = xy[valid]
        is_ball = pid_i == int(BALL_PLAYER_ID) or bool(
            (traj[slot, : window.num_frames, IDX_IS_BALL] > 0.5).any()
        )
        distances = None
        if ball_xy is not None and not is_ball:
            common_valid = valid
            if ball_slot is not None:
                common_valid = common_valid & (~mem_pad[ball_slot])[: window.num_frames]
            if common_valid.any():
                distances = np.linalg.norm(
                    _xy_delta_to_meters(
                        traj[slot, : window.num_frames][:, [IDX_X, IDX_Y]][common_valid]
                        - ball_xy[common_valid]
                    ),
                    axis=1,
                )
        opponent_metrics = (
            _player_opponent_metrics(
                slot=int(slot),
                player_slots=player_slots,
                traj=traj,
                mem_pad=mem_pad,
                slot_to_player_id=slot_to_player_id,
                slot_to_team_id=slot_to_team_id,
                num_frames=int(window.num_frames),
            )
            if not is_ball
            else _empty_player_opponent_metrics()
        )

        rows.append(
            {
                "poss_row": poss_row,
                "match_id": match_id,
                "sequence_id": sequence_id,
                "base_idx": int(meta_row["base_idx"]),
                "entity_type": "ball" if is_ball else "player",
                "entity_id": pid_i,
                "agent_slot": int(slot),
                "team_id": team_i,
                "is_ball": bool(is_ball),
                "is_attacking_team": bool(team_i == int(window.attacking_team_id)),
                "valid_frame_count": int(valid.sum()),
                "mean_x": float(np.nanmean(valid_xy[:, 0])),
                "mean_y": float(np.nanmean(valid_xy[:, 1])),
                "start_x": float(valid_xy[0, 0]),
                "start_y": float(valid_xy[0, 1]),
                "end_x": float(valid_xy[-1, 0]),
                "end_y": float(valid_xy[-1, 1]),
                "mean_distance_to_ball": _safe_float_array_mean(distances),
                "min_distance_to_ball": _safe_float_array_min(distances),
                "mean_distance_to_ball_m": _safe_float_array_mean(distances),
                "min_distance_to_ball_m": _safe_float_array_min(distances),
                **opponent_metrics,
            }
        )
    rows.extend(_team_rows(meta_row=meta_row, window=window, entity_rows=rows))
    return rows


def _team_rows(
    *,
    meta_row: pd.Series,
    window: LmdbWindow,
    entity_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for team_id, role in [
        (int(window.attacking_team_id), "attacking_team"),
        (int(window.defending_team_id), "defending_team"),
    ]:
        players = [
            row
            for row in entity_rows
            if row["entity_type"] == "player" and int(row["team_id"]) == team_id
        ]
        if not players:
            continue
        out.append(
            {
                "poss_row": int(meta_row["poss_row"]),
                "match_id": int(meta_row["match_id"]),
                "sequence_id": str(meta_row["sequence_id"]),
                "base_idx": int(meta_row["base_idx"]),
                "entity_type": role,
                "entity_id": team_id,
                "agent_slot": -1,
                "team_id": team_id,
                "is_ball": False,
                "is_attacking_team": role == "attacking_team",
                "valid_frame_count": int(max(row["valid_frame_count"] for row in players)),
                "mean_x": float(np.mean([row["mean_x"] for row in players])),
                "mean_y": float(np.mean([row["mean_y"] for row in players])),
                "start_x": float(np.mean([row["start_x"] for row in players])),
                "start_y": float(np.mean([row["start_y"] for row in players])),
                "end_x": float(np.mean([row["end_x"] for row in players])),
                "end_y": float(np.mean([row["end_y"] for row in players])),
                "mean_distance_to_ball": _safe_float_array_mean(
                    [row["mean_distance_to_ball"] for row in players]
                ),
                "min_distance_to_ball": _safe_float_array_min(
                    [row["min_distance_to_ball"] for row in players]
                ),
                "mean_distance_to_ball_m": _safe_float_array_mean(
                    [row["mean_distance_to_ball_m"] for row in players]
                ),
                "min_distance_to_ball_m": _safe_float_array_min(
                    [row["min_distance_to_ball_m"] for row in players]
                ),
                "mean_nearest_opponent_distance_m": _safe_float_array_mean(
                    [row["mean_nearest_opponent_distance_m"] for row in players]
                ),
                "min_nearest_opponent_distance_m": _safe_float_array_min(
                    [row["min_nearest_opponent_distance_m"] for row in players]
                ),
                "mean_opponents_within_2m": _safe_float_array_mean(
                    [row["mean_opponents_within_2m"] for row in players]
                ),
                "max_opponents_within_2m": _safe_float_array_max(
                    [row["max_opponents_within_2m"] for row in players]
                ),
                "mean_opponents_within_5m": _safe_float_array_mean(
                    [row["mean_opponents_within_5m"] for row in players]
                ),
                "max_opponents_within_5m": _safe_float_array_max(
                    [row["max_opponents_within_5m"] for row in players]
                ),
                "mean_opponents_within_10m": _safe_float_array_mean(
                    [row["mean_opponents_within_10m"] for row in players]
                ),
                "max_opponents_within_10m": _safe_float_array_max(
                    [row["max_opponents_within_10m"] for row in players]
                ),
            }
        )
    return out


def _player_opponent_metrics(
    *,
    slot: int,
    player_slots: list[int],
    traj: np.ndarray,
    mem_pad: np.ndarray,
    slot_to_player_id: np.ndarray,
    slot_to_team_id: np.ndarray,
    num_frames: int,
) -> dict[str, Any]:
    own_team = int(slot_to_team_id[slot])
    opponent_slots = [
        other
        for other in player_slots
        if other != slot and int(slot_to_team_id[other]) != own_team
    ]
    if not opponent_slots:
        return _empty_player_opponent_metrics()

    nearest_distances: list[float] = []
    nearest_ids: list[int] = []
    counts_2m: list[int] = []
    counts_5m: list[int] = []
    counts_10m: list[int] = []

    for t in range(num_frames):
        if bool(mem_pad[slot, t]):
            continue
        own_xy = traj[slot, t, [IDX_X, IDX_Y]]
        frame_distances: list[tuple[float, int]] = []
        for other in opponent_slots:
            if bool(mem_pad[other, t]):
                continue
            dist_m = _xy_distance_m(own_xy, traj[other, t, [IDX_X, IDX_Y]])
            frame_distances.append((dist_m, int(slot_to_player_id[other])))
        if not frame_distances:
            continue
        distances = np.asarray([item[0] for item in frame_distances], dtype=np.float64)
        nearest_idx = int(np.argmin(distances))
        nearest_distances.append(float(distances[nearest_idx]))
        nearest_ids.append(int(frame_distances[nearest_idx][1]))
        counts_2m.append(int((distances <= 2.0).sum()))
        counts_5m.append(int((distances <= 5.0).sum()))
        counts_10m.append(int((distances <= 10.0).sum()))

    if not nearest_distances:
        return _empty_player_opponent_metrics()
    nearest_min_idx = int(np.argmin(np.asarray(nearest_distances, dtype=np.float64)))
    return {
        "nearest_opponent_id": int(nearest_ids[nearest_min_idx]),
        "mean_nearest_opponent_distance_m": _safe_float_array_mean(nearest_distances),
        "min_nearest_opponent_distance_m": _safe_float_array_min(nearest_distances),
        "mean_opponents_within_2m": _safe_float_array_mean(counts_2m),
        "max_opponents_within_2m": _safe_float_array_max(counts_2m),
        "mean_opponents_within_5m": _safe_float_array_mean(counts_5m),
        "max_opponents_within_5m": _safe_float_array_max(counts_5m),
        "mean_opponents_within_10m": _safe_float_array_mean(counts_10m),
        "max_opponents_within_10m": _safe_float_array_max(counts_10m),
    }


def _empty_player_opponent_metrics() -> dict[str, Any]:
    return {
        "nearest_opponent_id": -1,
        "mean_nearest_opponent_distance_m": None,
        "min_nearest_opponent_distance_m": None,
        "mean_opponents_within_2m": None,
        "max_opponents_within_2m": 0,
        "mean_opponents_within_5m": None,
        "max_opponents_within_5m": 0,
        "mean_opponents_within_10m": None,
        "max_opponents_within_10m": 0,
    }


def _xy_delta_to_meters(delta_xy_norm: np.ndarray) -> np.ndarray:
    delta = np.asarray(delta_xy_norm, dtype=np.float64).copy()
    if delta.ndim == 1:
        delta = delta.reshape(1, -1)
    delta[:, 0] *= float(PITCH_L) / 2.0
    delta[:, 1] *= float(PITCH_W) / 2.0
    return delta


def _xy_norm_to_meters(xy_norm: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy_norm, dtype=np.float64).copy()
    if xy.ndim == 1:
        xy = xy.reshape(1, -1)
    xy[:, 0] *= float(PITCH_L) / 2.0
    xy[:, 1] *= float(PITCH_W) / 2.0
    return xy


def _xy_distance_m(a_xy_norm: np.ndarray, b_xy_norm: np.ndarray) -> float:
    return float(np.linalg.norm(_xy_delta_to_meters(np.asarray(a_xy_norm) - np.asarray(b_xy_norm))))


def _mean_pairwise_distance_m(xy_m: np.ndarray) -> float:
    xy = np.asarray(xy_m, dtype=np.float64)
    if xy.shape[0] < 2:
        return 0.0
    distances = []
    for i in range(xy.shape[0]):
        for j in range(i + 1, xy.shape[0]):
            distances.append(float(np.linalg.norm(xy[i] - xy[j])))
    return float(np.mean(distances)) if distances else 0.0


def validate_alignment(meta_row: pd.Series, window: LmdbWindow, frame_ids: np.ndarray) -> list[str]:
    warnings: list[str] = []
    poss_id = str(meta_row.get("poss_id", ""))
    if poss_id and poss_id != window.key:
        warnings.append(f"poss_id != lmdb_key ({poss_id} != {window.key})")
    if int(meta_row.get("number_of_frames", window.num_frames)) != int(window.num_frames):
        warnings.append(
            "latent number_of_frames != lmdb num_frames "
            f"({meta_row.get('number_of_frames')} != {window.num_frames})"
        )
    if int(frame_ids.size) != int(window.num_frames):
        warnings.append(f"tracking frame count != lmdb num_frames ({frame_ids.size} != {window.num_frames})")
    return warnings


def _safe_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    return value


def _metadata_value(meta_row: pd.Series, extra_meta: dict[str, Any], key: str) -> Any:
    if key in meta_row.index and not pd.isna(meta_row[key]):
        return meta_row[key]
    return extra_meta.get(key)


def _safe_int(value: Any, *, default: int) -> int:
    try:
        if pd.isna(value):
            return int(default)
        return int(value)
    except Exception:
        return int(default)


def _safe_float_array_mean(value: Any) -> float | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else None


def _safe_float_array_min(value: Any) -> float | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.min()) if arr.size else None


def _safe_float_array_max(value: Any) -> float | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.max()) if arr.size else None
