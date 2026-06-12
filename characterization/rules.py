from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


RULE_VERSION = "1.0"


@dataclass(frozen=True)
class RuleThresholds:
    duration_q33: float
    duration_q66: float
    ball_distance_q33_m: float
    ball_distance_q66_m: float
    near_ball_m: float = 5.0
    very_near_ball_m: float = 2.0

    def to_manifest(self) -> dict[str, float]:
        return {
            "duration_q33": float(self.duration_q33),
            "duration_q66": float(self.duration_q66),
            "ball_distance_q33_m": float(self.ball_distance_q33_m),
            "ball_distance_q66_m": float(self.ball_distance_q66_m),
            "near_ball_m": float(self.near_ball_m),
            "very_near_ball_m": float(self.very_near_ball_m),
        }


def apply_label_rules(
    sequence_df: pd.DataFrame,
    entity_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    thresholds = compute_thresholds(sequence_df, entity_df)
    seq = _apply_sequence_rules(sequence_df.copy(), thresholds)
    ent = _apply_entity_rules(entity_df.copy(), thresholds)
    assignment_parts = [
        part for part in [_sequence_assignments(seq), _entity_assignments(ent)] if not part.empty
    ]
    assignments = (
        pd.concat(assignment_parts, ignore_index=True)
        if assignment_parts
        else _assignments_df([])
    )
    manifest = {
        "status": "active",
        "rule_version": RULE_VERSION,
        "threshold_policy": "hybrid",
        "thresholds": thresholds.to_manifest(),
        "rules": [
            "duration_bucket",
            "period_label",
            "game_time",
            "attacking_home_away",
            "ball_mean_third",
            "ball_end_third",
            "ball_mean_channel",
            "ball_start_zone",
            "ball_end_zone",
            "ball_zone_transition",
            "ball_progressed_third",
            "ball_regressed_third",
            "ball_changed_lane",
            "ball_entered_offensive_third",
            "ball_pressure",
            "attacking_width",
            "defensive_width",
            "attacking_depth",
            "defensive_depth",
            "defensive_compactness",
            "local_advantage_5m",
            "local_advantage_10m",
            "attacking_score_state",
            "score_margin_bucket",
            "manpower_situation",
            "home_player_count_state",
            "away_player_count_state",
            "set_piece_sequence",
            "corner_sequence",
            "penalty_sequence",
            "free_kick_sequence",
            "throw_in_sequence",
            "shot_sequence",
            "goal_sequence",
            "entity_role",
            "player_start_zone",
            "player_end_zone",
            "player_zone_transition",
            "player_progressed_third",
            "player_regressed_third",
            "player_changed_lane",
            "player_entered_offensive_third",
            "player_left_offensive_third",
            "nearest_opponent_distance_bucket",
            "opponent_pressure",
            "opponents_within_5m",
            "ball_distance_bucket",
            "near_ball",
            "very_near_ball",
        ],
    }
    return seq, ent, assignments, manifest


def compute_thresholds(sequence_df: pd.DataFrame, entity_df: pd.DataFrame) -> RuleThresholds:
    duration = _numeric(sequence_df.get("duration_sec"))
    q33, q66 = _quantiles(duration, default_low=2.0, default_high=6.0)

    distances = _numeric(entity_df.loc[entity_df.get("entity_type") == "player", "mean_distance_to_ball_m"]) if (
        not entity_df.empty and "entity_type" in entity_df and "mean_distance_to_ball_m" in entity_df
    ) else pd.Series(dtype=float)
    d33, d66 = _quantiles(distances, default_low=5.0, default_high=15.0)

    return RuleThresholds(
        duration_q33=float(q33),
        duration_q66=float(q66),
        ball_distance_q33_m=float(d33),
        ball_distance_q66_m=float(d66),
    )


def _apply_sequence_rules(df: pd.DataFrame, thresholds: RuleThresholds) -> pd.DataFrame:
    if df.empty:
        return df
    df["label_duration_bucket"] = df["duration_sec"].map(
        lambda value: _bucket_numeric(value, thresholds.duration_q33, thresholds.duration_q66)
    )
    df["score_duration_sec"] = _numeric(df["duration_sec"])
    df["label_period_label"] = df["period_id"].map(_period_label)
    df["label_game_time"] = df.apply(_game_time_label, axis=1)
    df["score_game_clock_mid_sec"] = _numeric(df["game_clock_mid_sec"])
    df["label_attacking_home_away"] = df.apply(_attacking_home_away, axis=1)

    df["label_ball_mean_third"] = df["mean_ball_x_norm"].map(_x_third)
    df["score_ball_mean_x_norm"] = _numeric(df["mean_ball_x_norm"])
    df["label_ball_end_third"] = df["end_ball_x_norm"].map(_x_third)
    df["score_ball_end_x_norm"] = _numeric(df["end_ball_x_norm"])

    df["label_ball_mean_channel"] = df["mean_ball_y_norm"].map(_y_channel)
    df["score_ball_mean_y_norm"] = _numeric(df["mean_ball_y_norm"])

    df["label_ball_start_third"] = df["start_ball_x_norm"].map(_x_third_3)
    df["label_ball_start_lane"] = df["start_ball_y_norm"].map(_y_lane_5)
    df["label_ball_start_zone"] = df.apply(
        lambda row: _spatial_zone(row.get("label_ball_start_third"), row.get("label_ball_start_lane")),
        axis=1,
    )
    df["label_ball_end_third_3"] = df["end_ball_x_norm"].map(_x_third_3)
    df["label_ball_end_lane"] = df["end_ball_y_norm"].map(_y_lane_5)
    df["label_ball_end_zone"] = df.apply(
        lambda row: _spatial_zone(row.get("label_ball_end_third_3"), row.get("label_ball_end_lane")),
        axis=1,
    )
    df["label_ball_zone_transition"] = df.apply(
        lambda row: _transition(row.get("label_ball_start_zone"), row.get("label_ball_end_zone")),
        axis=1,
    )
    df["label_ball_third_transition"] = df.apply(
        lambda row: _transition(row.get("label_ball_start_third"), row.get("label_ball_end_third_3")),
        axis=1,
    )
    df["label_ball_lane_transition"] = df.apply(
        lambda row: _transition(row.get("label_ball_start_lane"), row.get("label_ball_end_lane")),
        axis=1,
    )
    df["label_ball_progressed_third"] = df.apply(
        lambda row: _third_index(row.get("label_ball_end_third_3"))
        > _third_index(row.get("label_ball_start_third")),
        axis=1,
    )
    df["label_ball_regressed_third"] = df.apply(
        lambda row: _third_index(row.get("label_ball_end_third_3"))
        < _third_index(row.get("label_ball_start_third")),
        axis=1,
    )
    df["label_ball_changed_lane"] = df.apply(
        lambda row: _changed(row.get("label_ball_start_lane"), row.get("label_ball_end_lane")),
        axis=1,
    )
    df["label_ball_entered_offensive_third"] = df.apply(
        lambda row: row.get("label_ball_start_third") != "offensive_third"
        and row.get("label_ball_end_third_3") == "offensive_third",
        axis=1,
    )
    defenders_5m = _numeric_col(df, "num_defenders_near_ball_5m_mean").fillna(
        _numeric_col(df, "num_defenders_near_ball_5m").fillna(0)
    )
    defenders_10m = _numeric_col(df, "local_defenders_10m_mean").fillna(
        _numeric_col(df, "local_defenders_10m").fillna(0)
    )
    df["label_ball_pressure"] = [
        _pressure_label(def_5, def_10) for def_5, def_10 in zip(defenders_5m, defenders_10m)
    ]
    df["label_attacking_width"] = _numeric_col(df, "attacking_width_m").map(_width_label)
    df["label_defensive_width"] = _numeric_col(df, "defensive_width_m").map(_width_label)
    df["label_attacking_depth"] = _numeric_col(df, "attacking_depth_m").map(_depth_label)
    df["label_defensive_depth"] = _numeric_col(df, "defensive_depth_m").map(_depth_label)
    df["label_defensive_compactness"] = _numeric_col(df, "defensive_compactness_m").map(
        _compactness_label
    )
    df["label_local_advantage_5m"] = [
        _advantage_label(a, d)
        for a, d in zip(
            _numeric_col(df, "local_attackers_5m").fillna(0),
            _numeric_col(df, "local_defenders_5m").fillna(0),
        )
    ]
    df["label_local_advantage_10m"] = [
        _advantage_label(a, d)
        for a, d in zip(
            _numeric_col(df, "local_attackers_10m").fillna(0),
            _numeric_col(df, "local_defenders_10m").fillna(0),
        )
    ]
    score_diff = _numeric_col(df, "score_diff_for_attacking").fillna(0)
    df["label_attacking_score_state"] = score_diff.map(_score_state_label)
    df["label_score_margin_bucket"] = score_diff.map(_score_margin_bucket)
    df["label_manpower_situation"] = [
        _manpower_situation(a, d)
        for a, d in zip(
            _numeric_col(df, "attacking_players_min").fillna(0),
            _numeric_col(df, "defensive_players_min").fillna(0),
        )
    ]
    df["label_home_player_count_state"] = _numeric_col(df, "home_players_min").map(
        _player_count_state
    )
    df["label_away_player_count_state"] = _numeric_col(df, "away_players_min").map(
        _player_count_state
    )

    df["label_set_piece_sequence"] = _set_piece_label_series(df, "has_set_piece")
    df["label_corner_sequence"] = _set_piece_label_series(df, "is_corner")
    df["label_penalty_sequence"] = _set_piece_label_series(df, "is_penalty")
    df["label_free_kick_sequence"] = _set_piece_label_series(df, "is_free_kick")
    df["label_throw_in_sequence"] = _set_piece_label_series(df, "is_throw_in")
    df["label_shot_sequence"] = _numeric(df["has_shot"]).fillna(0).astype(int) > 0
    df["label_goal_sequence"] = _numeric(df["has_goal"]).fillna(0).astype(int) > 0
    return df


def _apply_entity_rules(df: pd.DataFrame, thresholds: RuleThresholds) -> pd.DataFrame:
    if df.empty:
        return df
    df["label_entity_role"] = df.apply(_entity_role, axis=1)
    df["label_player_start_third"] = df["start_x"].map(_x_third_3)
    df["label_player_start_lane"] = df["start_y"].map(_y_lane_5)
    df["label_player_start_zone"] = df.apply(
        lambda row: _spatial_zone(row.get("label_player_start_third"), row.get("label_player_start_lane")),
        axis=1,
    )
    df["label_player_end_third"] = df["end_x"].map(_x_third_3)
    df["label_player_end_lane"] = df["end_y"].map(_y_lane_5)
    df["label_player_end_zone"] = df.apply(
        lambda row: _spatial_zone(row.get("label_player_end_third"), row.get("label_player_end_lane")),
        axis=1,
    )
    df["label_player_zone_transition"] = df.apply(
        lambda row: _transition(row.get("label_player_start_zone"), row.get("label_player_end_zone")),
        axis=1,
    )
    df["label_player_third_transition"] = df.apply(
        lambda row: _transition(row.get("label_player_start_third"), row.get("label_player_end_third")),
        axis=1,
    )
    df["label_player_lane_transition"] = df.apply(
        lambda row: _transition(row.get("label_player_start_lane"), row.get("label_player_end_lane")),
        axis=1,
    )
    df["label_player_progressed_third"] = df.apply(
        lambda row: _third_index(row.get("label_player_end_third"))
        > _third_index(row.get("label_player_start_third")),
        axis=1,
    )
    df["label_player_regressed_third"] = df.apply(
        lambda row: _third_index(row.get("label_player_end_third"))
        < _third_index(row.get("label_player_start_third")),
        axis=1,
    )
    df["label_player_changed_lane"] = df.apply(
        lambda row: _changed(row.get("label_player_start_lane"), row.get("label_player_end_lane")),
        axis=1,
    )
    df["label_player_entered_offensive_third"] = df.apply(
        lambda row: row.get("label_player_start_third") != "offensive_third"
        and row.get("label_player_end_third") == "offensive_third",
        axis=1,
    )
    df["label_player_left_offensive_third"] = df.apply(
        lambda row: row.get("label_player_start_third") == "offensive_third"
        and row.get("label_player_end_third") != "offensive_third",
        axis=1,
    )
    non_players = df["entity_type"] != "player"
    player_flag_cols = [
        "label_player_progressed_third",
        "label_player_regressed_third",
        "label_player_changed_lane",
        "label_player_entered_offensive_third",
        "label_player_left_offensive_third",
    ]
    player_categorical_cols = [
        col
        for col in df.columns
        if col.startswith("label_player_") and col not in player_flag_cols
    ]
    df.loc[non_players, player_categorical_cols] = None
    df.loc[non_players, player_flag_cols] = False
    df["label_nearest_opponent_distance_bucket"] = df[
        "min_nearest_opponent_distance_m"
    ].map(
        lambda value: _bucket_numeric(
            value,
            2.0,
            5.0,
            labels=("tight", "near", "free"),
        )
    )
    df["label_opponent_pressure"] = [
        _opponent_pressure_label(min_dist, max_2m, max_5m)
        for min_dist, max_2m, max_5m in zip(
            _numeric_col(df, "min_nearest_opponent_distance_m"),
            _numeric_col(df, "max_opponents_within_2m").fillna(0),
            _numeric_col(df, "max_opponents_within_5m").fillna(0),
        )
    ]
    df["label_opponents_within_5m"] = [
        _opponents_count_label(value)
        for value in _numeric_col(df, "max_opponents_within_5m").fillna(0)
    ]
    df.loc[
        non_players,
        [
            "label_nearest_opponent_distance_bucket",
            "label_opponent_pressure",
            "label_opponents_within_5m",
        ],
    ] = None
    df["label_ball_distance_bucket"] = df["mean_distance_to_ball_m"].map(
        lambda value: _bucket_numeric(
            value,
            thresholds.ball_distance_q33_m,
            thresholds.ball_distance_q66_m,
            labels=("near", "medium", "far"),
        )
    )
    dist_min = _numeric(df["min_distance_to_ball_m"])
    df["label_near_ball"] = dist_min <= float(thresholds.near_ball_m)
    df["label_very_near_ball"] = dist_min <= float(thresholds.very_near_ball_m)
    df.loc[df["entity_type"] != "player", ["label_ball_distance_bucket"]] = None
    df.loc[df["entity_type"] != "player", ["label_near_ball", "label_very_near_ball"]] = False
    df["score_mean_distance_to_ball_m"] = _numeric(df["mean_distance_to_ball_m"])
    df["score_min_distance_to_ball_m"] = _numeric(df["min_distance_to_ball_m"])
    return df


def _sequence_assignments(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    categorical = [
        ("duration_bucket", "label_duration_bucket", "score_duration_sec"),
        ("period_label", "label_period_label", "period_id"),
        ("game_time", "label_game_time", "score_game_clock_mid_sec"),
        ("attacking_home_away", "label_attacking_home_away", "attacking_is_home"),
        ("ball_mean_third", "label_ball_mean_third", "score_ball_mean_x_norm"),
        ("ball_end_third", "label_ball_end_third", "score_ball_end_x_norm"),
        ("ball_mean_channel", "label_ball_mean_channel", "score_ball_mean_y_norm"),
        ("ball_start_zone", "label_ball_start_zone", None),
        ("ball_end_zone", "label_ball_end_zone", None),
        ("ball_zone_transition", "label_ball_zone_transition", None),
        ("ball_pressure", "label_ball_pressure", "num_defenders_near_ball_5m"),
        ("attacking_width", "label_attacking_width", "attacking_width_m"),
        ("defensive_width", "label_defensive_width", "defensive_width_m"),
        ("attacking_depth", "label_attacking_depth", "attacking_depth_m"),
        ("defensive_depth", "label_defensive_depth", "defensive_depth_m"),
        ("defensive_compactness", "label_defensive_compactness", "defensive_compactness_m"),
        ("local_advantage_5m", "label_local_advantage_5m", "local_attackers_5m"),
        ("local_advantage_10m", "label_local_advantage_10m", "local_attackers_10m"),
        ("attacking_score_state", "label_attacking_score_state", "score_diff_for_attacking"),
        ("score_margin_bucket", "label_score_margin_bucket", "score_diff_for_attacking"),
        ("manpower_situation", "label_manpower_situation", "attacking_players_min"),
        ("home_player_count_state", "label_home_player_count_state", "home_players_min"),
        ("away_player_count_state", "label_away_player_count_state", "away_players_min"),
    ]
    boolean = [
        ("ball_progressed_third", "label_ball_progressed_third", None),
        ("ball_regressed_third", "label_ball_regressed_third", None),
        ("ball_changed_lane", "label_ball_changed_lane", None),
        ("ball_entered_offensive_third", "label_ball_entered_offensive_third", None),
        ("set_piece_sequence", "label_set_piece_sequence", "has_set_piece"),
        ("corner_sequence", "label_corner_sequence", "is_corner"),
        ("penalty_sequence", "label_penalty_sequence", "is_penalty"),
        ("free_kick_sequence", "label_free_kick_sequence", "is_free_kick"),
        ("throw_in_sequence", "label_throw_in_sequence", "is_throw_in"),
        ("shot_sequence", "label_shot_sequence", "has_shot"),
        ("goal_sequence", "label_goal_sequence", "has_goal"),
    ]
    for row in df.itertuples(index=False):
        base = _assignment_base(row, scope="sequence")
        for label_name, col, score_col in categorical:
            value = getattr(row, col, None)
            if value is None or pd.isna(value):
                continue
            rows.append(
                {
                    **base,
                    "label_name": label_name,
                    "label_value": str(value),
                    "score": _safe_float(getattr(row, score_col, None)) if score_col else None,
                    "rule_name": label_name,
                    "rule_version": RULE_VERSION,
                }
            )
        for label_name, col, score_col in boolean:
            value = getattr(row, col, False)
            if not _truthy_label(value):
                continue
            rows.append(
                {
                    **base,
                    "label_name": label_name,
                    "label_value": "true",
                    "score": _safe_float(getattr(row, score_col, None)) if score_col else None,
                    "rule_name": label_name,
                    "rule_version": RULE_VERSION,
                }
            )
    return _assignments_df(rows)


def _entity_assignments(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in df.itertuples(index=False):
        base = _assignment_base(row, scope="entity")
        role = getattr(row, "label_entity_role", None)
        if role:
            rows.append(
                {
                    **base,
                    "label_name": "entity_role",
                    "label_value": str(role),
                    "score": None,
                    "rule_name": "entity_role",
                    "rule_version": RULE_VERSION,
                }
            )
        for label_name, col in [
            ("player_start_zone", "label_player_start_zone"),
            ("player_end_zone", "label_player_end_zone"),
            ("player_zone_transition", "label_player_zone_transition"),
            ("nearest_opponent_distance_bucket", "label_nearest_opponent_distance_bucket"),
            ("opponent_pressure", "label_opponent_pressure"),
            ("opponents_within_5m", "label_opponents_within_5m"),
        ]:
            value = getattr(row, col, None)
            if value is not None and not pd.isna(value):
                rows.append(
                    {
                        **base,
                        "label_name": label_name,
                        "label_value": str(value),
                        "score": None,
                        "rule_name": label_name,
                        "rule_version": RULE_VERSION,
                    }
                )
        bucket = getattr(row, "label_ball_distance_bucket", None)
        if bucket is not None and not pd.isna(bucket):
            rows.append(
                {
                    **base,
                    "label_name": "ball_distance_bucket",
                    "label_value": str(bucket),
                    "score": _safe_float(getattr(row, "score_mean_distance_to_ball_m", None)),
                    "rule_name": "ball_distance_bucket",
                    "rule_version": RULE_VERSION,
                }
            )
        for label_name, col, score_col in [
            ("player_progressed_third", "label_player_progressed_third", None),
            ("player_regressed_third", "label_player_regressed_third", None),
            ("player_changed_lane", "label_player_changed_lane", None),
            ("player_entered_offensive_third", "label_player_entered_offensive_third", None),
            ("player_left_offensive_third", "label_player_left_offensive_third", None),
            ("near_ball", "label_near_ball", "score_min_distance_to_ball_m"),
            ("very_near_ball", "label_very_near_ball", "score_min_distance_to_ball_m"),
        ]:
            if _truthy_label(getattr(row, col, False)):
                rows.append(
                    {
                        **base,
                        "label_name": label_name,
                        "label_value": "true",
                        "score": _safe_float(getattr(row, score_col, None)) if score_col else None,
                        "rule_name": label_name,
                        "rule_version": RULE_VERSION,
                    }
                )
    return _assignments_df(rows)


def _assignments_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    columns = [
        "scope",
        "poss_row",
        "match_id",
        "sequence_id",
        "base_idx",
        "entity_type",
        "entity_id",
        "agent_slot",
        "label_name",
        "label_value",
        "score",
        "rule_name",
        "rule_version",
    ]
    return pd.DataFrame(rows, columns=columns)


def _assignment_base(row: Any, *, scope: str) -> dict[str, Any]:
    return {
        "scope": scope,
        "poss_row": int(getattr(row, "poss_row")),
        "match_id": int(getattr(row, "match_id")),
        "sequence_id": str(getattr(row, "sequence_id")),
        "base_idx": int(getattr(row, "base_idx")),
        "entity_type": str(getattr(row, "entity_type", "")) if scope == "entity" else None,
        "entity_id": int(getattr(row, "entity_id", -1)) if scope == "entity" else None,
        "agent_slot": int(getattr(row, "agent_slot", -1)) if scope == "entity" else None,
    }


def _x_third(value: Any) -> str | None:
    try:
        x = float(value)
    except Exception:
        return None
    if not np.isfinite(x):
        return None
    if x < -1.0 / 3.0:
        return "defensive_third"
    if x <= 1.0 / 3.0:
        return "middle_third"
    return "offensive_third"


def _y_channel(value: Any) -> str | None:
    try:
        y = float(value)
    except Exception:
        return None
    if not np.isfinite(y):
        return None
    if y < -1.0 / 3.0:
        return "left_wide"
    if y <= 1.0 / 3.0:
        return "central"
    return "right_wide"


def _x_third_3(value: Any) -> str | None:
    try:
        x = float(value)
    except Exception:
        return None
    if not np.isfinite(x):
        return None
    if x < -1.0 / 3.0:
        return "defensive_third"
    if x <= 1.0 / 3.0:
        return "middle_third"
    return "offensive_third"


def _y_lane_5(value: Any) -> str | None:
    try:
        y = float(value)
    except Exception:
        return None
    if not np.isfinite(y):
        return None
    if y < -0.6:
        return "left_wing"
    if y < -0.2:
        return "left_half_space"
    if y <= 0.2:
        return "center"
    if y <= 0.6:
        return "right_half_space"
    return "right_wing"


def _spatial_zone(third: Any, lane: Any) -> str | None:
    if third is None or lane is None or pd.isna(third) or pd.isna(lane):
        return None
    return f"{third}__{lane}"


def _transition(start: Any, end: Any) -> str | None:
    if start is None or end is None or pd.isna(start) or pd.isna(end):
        return None
    return f"{start}_to_{end}"


def _third_index(value: Any) -> int:
    return {
        "defensive_third": 0,
        "middle_third": 1,
        "offensive_third": 2,
    }.get(str(value), -1)


def _changed(start: Any, end: Any) -> bool:
    if start is None or end is None or pd.isna(start) or pd.isna(end):
        return False
    return str(start) != str(end)


def _pressure_label(defenders_5m: Any, defenders_10m: Any) -> str:
    def_5 = _safe_float(defenders_5m) or 0.0
    def_10 = _safe_float(defenders_10m) or 0.0
    if def_5 >= 2.0:
        return "high_pressure"
    if def_5 >= 1.0 or def_10 >= 2.0:
        return "medium_pressure"
    return "low_pressure"


def _width_label(value: Any) -> str | None:
    x = _safe_float(value)
    if x is None:
        return None
    if x <= 30.0:
        return "low"
    if x <= 45.0:
        return "medium"
    return "high"


def _depth_label(value: Any) -> str | None:
    x = _safe_float(value)
    if x is None:
        return None
    if x <= 20.0:
        return "low"
    if x <= 35.0:
        return "medium"
    return "high"


def _compactness_label(value: Any) -> str | None:
    x = _safe_float(value)
    if x is None:
        return None
    if x <= 18.0:
        return "compact"
    if x <= 28.0:
        return "medium"
    return "stretched"


def _advantage_label(attackers: Any, defenders: Any) -> str:
    atk = _safe_float(attackers) or 0.0
    defn = _safe_float(defenders) or 0.0
    diff = atk - defn
    if diff >= 1.0:
        return "attack_advantage"
    if diff <= -1.0:
        return "defense_advantage"
    return "balanced"


def _score_state_label(score_diff: Any) -> str:
    diff = _safe_float(score_diff) or 0.0
    if diff > 0:
        return "winning"
    if diff < 0:
        return "losing"
    return "drawing"


def _score_margin_bucket(score_diff: Any) -> str:
    diff = int(abs(_safe_float(score_diff) or 0.0))
    if diff == 0:
        return "level"
    if diff == 1:
        return "one_goal"
    return "multi_goal"


def _manpower_situation(attacking_players: Any, defensive_players: Any) -> str:
    atk = _safe_float(attacking_players) or 0.0
    defn = _safe_float(defensive_players) or 0.0
    if atk > defn:
        return "attacking_team_more_players"
    if atk < defn:
        return "attacking_team_fewer_players"
    return "even_strength"


def _player_count_state(value: Any) -> str:
    count = _safe_float(value)
    if count is None or count <= 0:
        return "unknown"
    if count >= 11:
        return "full_strength"
    return "short_handed"


def _opponent_pressure_label(min_distance_m: Any, max_2m: Any, max_5m: Any) -> str | None:
    min_dist = _safe_float(min_distance_m)
    if min_dist is None:
        return None
    n2 = _safe_float(max_2m) or 0.0
    n5 = _safe_float(max_5m) or 0.0
    if min_dist <= 2.0 or n2 >= 1.0:
        return "tight_pressure"
    if min_dist <= 5.0 or n5 >= 1.0:
        return "near_pressure"
    return "free"


def _opponents_count_label(value: Any) -> str:
    count = _safe_float(value) or 0.0
    if count <= 0:
        return "none"
    if count == 1:
        return "one"
    return "multiple"


def _game_time_label(row: pd.Series) -> str:
    try:
        period_id = int(row.get("period_id"))
        mid_sec = float(row.get("game_clock_mid_sec"))
    except Exception:
        return "unknown"
    if period_id <= 0 or not np.isfinite(mid_sec):
        return "unknown"
    period_sec = _period_elapsed_seconds(period_id=period_id, game_clock_sec=mid_sec)
    if period_sec < 900.0:
        suffix = "0_15"
    elif period_sec < 1800.0:
        suffix = "15_30"
    else:
        suffix = "30_plus"
    return f"period_{period_id}_{suffix}"


def _period_elapsed_seconds(*, period_id: int, game_clock_sec: float) -> float:
    """Convert absolute game clock to elapsed seconds within the period when needed."""
    offsets = {1: 0.0, 2: 2700.0, 3: 5400.0, 4: 6300.0}
    offset = offsets.get(int(period_id), 0.0)
    if float(game_clock_sec) >= offset:
        return float(game_clock_sec) - offset
    return float(game_clock_sec)


def _period_label(value: Any) -> str:
    try:
        period_id = int(value)
    except Exception:
        return "unknown"
    if period_id == 1:
        return "first_half"
    if period_id == 2:
        return "second_half"
    if period_id >= 3:
        return "extra_time"
    return "unknown"


def _attacking_home_away(row: pd.Series) -> str:
    attacking_team_id = _safe_int_value(row.get("attacking_team_id"))
    home_team_id = _safe_int_value(row.get("home_team_id"))
    away_team_id = _safe_int_value(row.get("away_team_id"))
    if attacking_team_id is not None and home_team_id is not None and attacking_team_id == home_team_id:
        return "attacking_home"
    if attacking_team_id is not None and away_team_id is not None and attacking_team_id == away_team_id:
        return "attacking_away"

    attacking_is_home = _safe_int_value(row.get("attacking_is_home"))
    if attacking_is_home == 1:
        return "attacking_home"
    if attacking_is_home == 0:
        return "attacking_away"
    return "unknown"


def _flag_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    return _numeric(df[col]).fillna(0).astype(int) > 0


def _set_piece_label_series(df: pd.DataFrame, col: str) -> pd.Series:
    values = _flag_series(df, col)
    if "set_piece_coverage" not in df.columns:
        return values
    coverage = df["set_piece_coverage"].fillna("").astype(str).str.lower()
    return values.mask(coverage != "available", pd.NA)


def _truthy_label(value: Any) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    return bool(value)


def _safe_int_value(value: Any) -> int | None:
    try:
        out = int(value)
    except Exception:
        return None
    return out if out >= 0 else None


def _bucket_numeric(
    value: Any,
    low: float,
    high: float,
    *,
    labels: tuple[str, str, str] = ("short", "medium", "long"),
) -> str | None:
    try:
        x = float(value)
    except Exception:
        return None
    if not np.isfinite(x):
        return None
    if x <= float(low):
        return labels[0]
    if x <= float(high):
        return labels[1]
    return labels[2]


def _entity_role(row: pd.Series) -> str:
    entity_type = str(row.get("entity_type", ""))
    if entity_type == "ball":
        return "ball"
    if entity_type in {"attacking_team", "defending_team"}:
        return entity_type
    return "attacking_player" if bool(row.get("is_attacking_team", False)) else "defending_player"


def _numeric(value: Any) -> pd.Series:
    if value is None:
        return pd.Series(dtype=float)
    return pd.to_numeric(value, errors="coerce")


def _numeric_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return _numeric(df[col])


def _quantiles(values: pd.Series, *, default_low: float, default_high: float) -> tuple[float, float]:
    clean = _numeric(values).dropna()
    clean = clean[np.isfinite(clean)]
    if clean.empty:
        return float(default_low), float(default_high)
    q33 = float(clean.quantile(1.0 / 3.0))
    q66 = float(clean.quantile(2.0 / 3.0))
    if q33 == q66:
        q33 = float(clean.min())
        q66 = float(clean.max())
    return q33, q66


def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    return out if np.isfinite(out) else None
