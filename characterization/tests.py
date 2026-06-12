from __future__ import annotations

import io
import json
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from characterization.core import CharacterizationConfig, generate_characterization
from characterization.features import (
    add_match_context_features,
    build_rows_from_tracking_slice,
    frame_ids_for_model_window,
    game_clock_for_model_window,
)
from characterization.rules import apply_label_rules
from characterization.tracking import TrackingRootLoader, discover_event_match_ids
from data.events import _event_outcome_flags, _event_set_piece_flags
from data.helpers import PITCH_L


def _make_npz_bytes(**arrays: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _write_lmdb_item(env: lmdb.Environment, key: str, arrays: dict[str, np.ndarray]) -> None:
    with env.begin(write=True) as txn:
        txn.put(key.encode("utf-8"), _make_npz_bytes(**arrays))


def _write_latent_store(root: Path) -> None:
    root.mkdir(parents=True)
    manifest = {
        "version": 1,
        "N_poss": 1,
        "A": 4,
        "D": 2,
        "files": {},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    np.save(root / "H_poss.npy", np.zeros((1, 2), dtype=np.float32))
    np.save(root / "H_agent.npy", np.zeros((1, 4, 2), dtype=np.float32))
    np.save(root / "agent_id.npy", np.array([[-2, 10, 20, -1]], dtype=np.int64))
    np.save(root / "agent_team_id.npy", np.array([[1, 1, 2, -1]], dtype=np.int64))
    np.save(root / "agent_valid_mask.npy", np.array([[True, True, True, False]], dtype=np.bool_))
    np.save(root / "ball_mask.npy", np.array([[True, False, False, False]], dtype=np.bool_))
    np.save(root / "is_attacking_agent.npy", np.array([[False, True, False, False]], dtype=np.bool_))

    table = pa.Table.from_pandas(
        pd.DataFrame(
            [
                {
                    "poss_row": 0,
                    "poss_id": "1_100",
                    "number_of_frames": 3,
                    "has_shot": 0,
                    "has_goal": 0,
                    "is_set_piece": 0,
                    "num_agents": 3,
                    "match_id": 1,
                    "sequence_id": "100",
                    "split": "all",
                    "base_idx": 0,
                    "attacking_team_id": 1,
                    "defending_team_id": 2,
                    "period_id": 1,
                    "home_team_id": 1,
                    "away_team_id": 2,
                    "attacking_is_home": 1,
                }
            ]
        )
    )
    pq.write_table(table, root / "poss_meta.parquet")


def _write_lmdb(root: Path) -> None:
    root.mkdir(parents=True)
    env = lmdb.open(str(root / "v1_shard_match_1.lmdb"), map_size=1 << 20)
    traj = np.zeros((4, 3, 8), dtype=np.float32)
    traj[0, :, 0] = [-8.0, 1.0, 8.0]
    traj[0, :, 1] = [-8.0, 0.0, 8.0]
    traj[0, :, 7] = 1.0
    traj[1, :, 0] = [-7.0, 0.0, 7.0]
    traj[1, :, 1] = [-7.0, 0.0, 7.0]
    traj[1, :, 6] = 1.0
    traj[2, :, 0] = [9.0, 8.5, 8.2]
    traj[2, :, 1] = [8.0, 8.0, 8.0]
    arrays = {
        "traj": traj,
        "memory_padding": np.array(
            [[0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 1, 1]], dtype=np.float32
        ),
        "padding_spatial": np.array([0, 0, 0, 1], dtype=np.float32),
        "padding_temp": np.array([0, 0, 0], dtype=np.float32),
        "slot_to_player_id": np.array([-2, 10, 20, -1], dtype=np.int64),
        "slot_to_team_id": np.array([1, 1, 2, -1], dtype=np.int64),
        "attacking_team_id": np.array([1], dtype=np.int32),
        "defending_team_id": np.array([2], dtype=np.int32),
        "flip_lr": np.array([0], dtype=np.uint8),
        "has_shot": np.array([0], dtype=np.uint8),
        "has_goal": np.array([0], dtype=np.uint8),
        "has_set_piece": np.array([1], dtype=np.uint8),
        "event_count": np.array([2], dtype=np.int32),
        "is_corner": np.array([1], dtype=np.uint8),
        "is_penalty": np.array([0], dtype=np.uint8),
        "is_free_kick": np.array([0], dtype=np.uint8),
        "is_throw_in": np.array([0], dtype=np.uint8),
        "home_team_id": np.array([1], dtype=np.int32),
        "away_team_id": np.array([2], dtype=np.int32),
        "num_frames": np.array([3], dtype=np.int32),
        "num_agents": np.array([3], dtype=np.int32),
    }
    _write_lmdb_item(env, "1_100", arrays)
    env.close()


class _FakeTrackingLoader:
    def load_match(self, match_id: int | str):
        tracking = pd.DataFrame(
            {
                "match_id": [1, 1, 1, 1, 1, 1, 1, 1],
                "sequence_id": [100] * 8,
                "frame_id": [10, 20, 30, 40, 10, 20, 30, 40],
                "player_id": [10, 10, 10, 10, 20, 20, 20, 20],
                "team_id": [1, 1, 1, 1, 2, 2, 2, 2],
                "x": [0.0, 0.1, 0.2, 0.3, 0.8, 0.8, 0.8, 0.8],
                "y": [0.0, 0.0, 0.0, 0.0, 0.8, 0.8, 0.8, 0.8],
                "ball_x": [0.0, 0.1, 0.2, 0.3, 0.0, 0.1, 0.2, 0.3],
                "ball_y": [0.0] * 8,
                "elapsed_seconds": [1.0, 1.2, 1.4, 1.6, 1.0, 1.2, 1.4, 1.6],
                "periodElapsedTime": [0.0, 899.0, 901.0, 1801.0, 0.0, 899.0, 901.0, 1801.0],
            }
        )
        tracking = pd.concat([tracking, tracking.iloc[[0, 4]]], ignore_index=True)
        tracking.attrs["tracking_stats"] = {
            "event_source": "test",
            "set_piece_coverage": "available",
            "duplicate_player_frame_rows_dropped": 2,
        }
        meta = pd.DataFrame(
            [
                {
                    "match_id": 1,
                    "sequence_id": 100,
                    "attacking_team_id": 1,
                    "defending_team_id": 2,
                    "home_team_id": 1,
                    "away_team_id": 2,
                    "attacking_is_home": 1,
                    "period_id": 1,
                    "flip_lr": 0,
                    "has_shot": 0,
                    "has_goal": 0,
                    "has_set_piece": 1,
                    "is_corner": 1,
                    "is_penalty": 0,
                    "is_free_kick": 0,
                    "is_throw_in": 0,
                    "event_source": "test",
                    "set_piece_coverage": "available",
                }
            ]
        )
        meta.attrs["tracking_stats"] = tracking.attrs["tracking_stats"]
        return tracking, meta


def test_frame_ids_for_model_window_uses_tail_crop() -> None:
    tracking = pd.DataFrame(
        {
            "match_id": [1, 1, 1, 1],
            "sequence_id": [2, 2, 2, 2],
            "frame_id": [1, 2, 3, 4],
        }
    )
    frames = frame_ids_for_model_window(tracking, match_id=1, sequence_id=2, num_frames=2)
    assert frames.tolist() == [3, 4]


def test_game_clock_for_model_window_prefers_game_clock_fields() -> None:
    tracking = pd.DataFrame(
        {
            "match_id": [1, 1, 1],
            "sequence_id": [2, 2, 2],
            "frame_id": [10, 20, 30],
            "elapsed_seconds": [100.0, 200.0, 300.0],
            "periodElapsedTime": [800.0, 900.0, 1000.0],
        }
    )
    clock = game_clock_for_model_window(
        tracking,
        match_id=1,
        sequence_id=2,
        frame_ids=np.array([20, 30], dtype=np.int64),
    )
    assert clock["game_clock_start_sec"] == 900.0
    assert clock["game_clock_end_sec"] == 1000.0
    assert clock["game_clock_mid_sec"] == 950.0


def test_game_event_g_token_is_not_goal_or_shot() -> None:
    has_shot, has_goal = _event_outcome_flags("G", None, None)
    assert has_shot == 0
    assert has_goal == 0


def test_shot_outcome_g_sets_goal_and_shot_flags() -> None:
    has_shot, has_goal = _event_outcome_flags("OTB", "SH", None, "G")
    assert has_shot == 1
    assert has_goal == 1


def test_sub_type_does_not_create_set_piece_or_goal_flags() -> None:
    has_shot, has_goal = _event_outcome_flags("SUB", None, "P", None)
    assert has_shot == 0
    assert has_goal == 0
    assert _event_set_piece_flags("O", "P") == (0, 0, 0, 0, 0)


def test_generate_characterization_writes_expected_tables(tmp_path: Path) -> None:
    store_dir = tmp_path / "latents"
    lmdb_root = tmp_path / "lmdb"
    tracking_root = tmp_path / "tracking"
    event_root = tmp_path / "events"
    out_dir = tmp_path / "out"
    tracking_root.mkdir()
    event_root.mkdir()
    _write_latent_store(store_dir)

    manifest = generate_characterization(
        CharacterizationConfig(
            store_dir=store_dir,
            lmdb_root=lmdb_root,
            tracking_root=tracking_root,
            event_root=event_root,
            out_dir=out_dir,
        ),
        tracking_loader=_FakeTrackingLoader(),
    )

    assert manifest["counts"]["sequence_rows"] == 1
    assert manifest["counts"]["errors"] == 0
    assert manifest["label_rules"]["status"] == "active"
    match_dir = out_dir / "match_id=1"
    seq = pd.read_parquet(match_dir / "sequence_labels.parquet")
    ent = pd.read_parquet(match_dir / "entity_labels.parquet")
    labels = pd.read_parquet(match_dir / "label_assignments.parquet")
    assert manifest["outputs"]["partitioning"] == "match_id"
    assert manifest["inputs"]["event_root"] == str(event_root)
    assert manifest["config"]["event_root"] == str(event_root)
    assert manifest["outputs"]["matches"][0]["match_id"] == 1
    match_manifest = json.loads((match_dir / "manifest.json").read_text(encoding="utf-8"))
    assert match_manifest["tracking_stats"]["duplicate_player_frame_rows_dropped"] == 2
    assert seq.loc[0, "start_frame"] == 10
    assert seq.loc[0, "end_frame"] == 40
    assert seq.loc[0, "label_ball_mean_third"] == "middle_third"
    assert seq.loc[0, "label_ball_start_zone"] == "middle_third__center"
    assert seq.loc[0, "label_ball_end_zone"] == "middle_third__center"
    assert seq.loc[0, "label_ball_zone_transition"] == "middle_third__center_to_middle_third__center"
    assert bool(seq.loc[0, "label_ball_progressed_third"]) is False
    assert bool(seq.loc[0, "label_ball_changed_lane"]) is False
    assert bool(seq.loc[0, "label_ball_entered_offensive_third"]) is False
    assert seq.loc[0, "nearest_player_to_ball_id"] == 10
    assert seq.loc[0, "nearest_defender_to_ball_id"] == 20
    assert seq.loc[0, "num_defenders_near_ball_5m"] == 0
    assert seq.loc[0, "max_players_per_frame"] == 2
    assert seq.loc[0, "set_piece_coverage"] == "available"
    assert seq.loc[0, "label_ball_pressure"] == "low_pressure"
    assert bool(seq.loc[0, "has_alignment_warning"]) is False
    assert seq.loc[0, "label_local_advantage_5m"] == "attack_advantage"
    assert seq.loc[0, "label_attacking_width"] == "low"
    assert seq.loc[0, "label_defensive_compactness"] == "compact"
    assert seq.loc[0, "attacking_players_min"] == 1
    assert seq.loc[0, "defensive_players_min"] == 1
    assert seq.loc[0, "label_manpower_situation"] == "even_strength"
    assert seq.loc[0, "home_score_before"] == 0
    assert seq.loc[0, "away_score_before"] == 0
    assert seq.loc[0, "label_attacking_score_state"] == "drawing"
    assert seq.loc[0, "game_clock_start_sec"] == 0.0
    assert seq.loc[0, "game_clock_end_sec"] == 1801.0
    assert seq.loc[0, "label_game_time"] == "period_1_15_30"
    assert seq.loc[0, "label_period_label"] == "first_half"
    assert seq.loc[0, "label_attacking_home_away"] == "attacking_home"
    assert bool(seq.loc[0, "label_set_piece_sequence"]) is True
    assert bool(seq.loc[0, "label_corner_sequence"]) is True
    assert "label_duration_bucket" in seq.columns
    assert {"player", "ball", "attacking_team", "defending_team"}.issubset(
        set(ent["entity_type"].tolist())
    )
    player = ent[(ent["entity_type"] == "player") & (ent["entity_id"] == 10)].iloc[0]
    assert player["label_entity_role"] == "attacking_player"
    assert player["label_player_start_zone"] == "middle_third__center"
    assert player["label_player_end_zone"] == "middle_third__center"
    assert player["label_player_zone_transition"] == "middle_third__center_to_middle_third__center"
    assert bool(player["label_player_progressed_third"]) is False
    assert bool(player["label_player_entered_offensive_third"]) is False
    assert player["min_distance_to_ball_m"] == 0
    assert player["nearest_opponent_id"] == 20
    assert player["min_nearest_opponent_distance_m"] > 0
    assert player["max_opponents_within_10m"] == 0
    assert player["label_opponents_within_5m"] == "none"
    assert player["label_opponent_pressure"] == "free"
    assert {"duration_bucket", "entity_role", "ball_mean_third", "game_time", "period_label", "corner_sequence", "ball_start_zone", "player_start_zone", "ball_pressure", "local_advantage_5m", "attacking_score_state", "manpower_situation", "opponent_pressure", "nearest_opponent_distance_bucket"}.issubset(
        set(labels["label_name"].tolist())
    )


def test_tracking_slice_summary_handles_duplicates_and_missing_player_frames() -> None:
    one_meter = 2.0 / float(PITCH_L)
    three_meters = 6.0 / float(PITCH_L)
    six_meters = 12.0 / float(PITCH_L)
    rows = [
        (1, 10, 1, 0.0),
        (1, 11, 1, three_meters),
        (1, 20, 2, one_meter),
        (1, 21, 2, six_meters),
        (2, 10, 1, one_meter),
        (2, 20, 2, 2.0 * one_meter),
    ]
    tracking = pd.DataFrame(
        [
            {
                "match_id": 1,
                "sequence_id": 100,
                "frame_id": frame_id,
                "player_id": player_id,
                "team_id": team_id,
                "x": x,
                "y": 0.0,
                "ball_x": 0.0,
                "ball_y": 0.0,
                "periodElapsedTime": float(frame_id),
            }
            for frame_id, player_id, team_id, x in rows
        ]
    )
    tracking = pd.concat([tracking, tracking.iloc[[2]]], ignore_index=True)
    meta_row = pd.Series({"poss_row": 0, "match_id": 1, "sequence_id": 100, "base_idx": 0})
    sequence_meta = pd.Series(
        {
            "attacking_team_id": 1,
            "defending_team_id": 2,
            "home_team_id": 1,
            "away_team_id": 2,
            "attacking_is_home": 1,
            "period_id": 1,
            "has_shot": 0,
            "has_goal": 0,
            "has_set_piece": 0,
        }
    )

    sequence_row, entity_rows = build_rows_from_tracking_slice(
        meta_row=meta_row,
        tracking_df=tracking,
        sequence_meta=sequence_meta,
    )
    entities = pd.DataFrame(entity_rows)
    player_10 = entities[(entities["entity_type"] == "player") & (entities["entity_id"] == 10)].iloc[0]
    player_21 = entities[(entities["entity_type"] == "player") & (entities["entity_id"] == 21)].iloc[0]

    assert sequence_row["max_players_per_frame"] == 4
    assert sequence_row["num_defenders_near_ball_5m"] == 1
    assert sequence_row["local_attackers_5m"] == 2
    assert np.isclose(player_10["mean_distance_to_ball_m"], 0.5)
    assert np.isclose(player_10["min_nearest_opponent_distance_m"], 1.0)
    assert np.isclose(player_10["mean_nearest_opponent_distance_m"], 1.0)
    assert player_10["nearest_opponent_id"] == 20
    assert player_10["max_opponents_within_2m"] == 1
    assert player_10["max_opponents_within_5m"] == 1
    assert player_10["max_opponents_within_10m"] == 2
    assert player_21["valid_frame_count"] == 1


def test_tracking_root_loader_uses_explicit_event_root(tmp_path: Path) -> None:
    tracking_root = tmp_path / "tracking" / "premier_league" / "2023-2024"
    inferred_event_root = tmp_path / "events" / "premier_league" / "23-24"
    explicit_event_root = tmp_path / "custom_events"
    tracking_root.mkdir(parents=True)
    inferred_event_root.mkdir(parents=True)
    explicit_event_root.mkdir()

    loader = TrackingRootLoader(tracking_root, event_root=explicit_event_root)

    assert loader._starter.event_roots == [explicit_event_root]


def test_discover_event_match_ids_accepts_both_provider_filename_forms(tmp_path: Path) -> None:
    event_root = tmp_path / "events"
    nested = event_root / "nested"
    nested.mkdir(parents=True)
    (event_root / "13335.json").write_text("{}", encoding="utf-8")
    (nested / "31996_events.json").write_text("{}", encoding="utf-8")
    (event_root / "metadata.json").write_text("{}", encoding="utf-8")

    assert discover_event_match_ids(event_root) == (13335, 31996)


def test_tracking_root_loader_finds_events_suffix_file(tmp_path: Path) -> None:
    tracking_root = tmp_path / "tracking"
    event_root = tmp_path / "events"
    tracking_root.mkdir()
    event_root.mkdir()
    expected = event_root / "31996_events.json"
    expected.write_text("{}", encoding="utf-8")

    loader = TrackingRootLoader(tracking_root, event_root=event_root)

    assert loader._starter._find_event_file("31996") == expected


def test_season_id_filters_mixed_latent_store_from_event_root(tmp_path: Path) -> None:
    store_dir = tmp_path / "latents"
    lmdb_root = tmp_path / "lmdb"
    tracking_root = tmp_path / "tracking"
    event_root = tmp_path / "events" / "23-24"
    out_dir = tmp_path / "out"
    tracking_root.mkdir()
    event_root.mkdir(parents=True)
    _write_latent_store(store_dir)

    poss_meta_path = store_dir / "poss_meta.parquet"
    poss_meta = pd.read_parquet(poss_meta_path)
    other_season = poss_meta.copy()
    other_season["poss_row"] = 1
    other_season["poss_id"] = "2_100"
    other_season["match_id"] = 2
    pd.concat([poss_meta, other_season], ignore_index=True).to_parquet(poss_meta_path, index=False)
    (event_root / "1.json").write_text("{}", encoding="utf-8")

    manifest = generate_characterization(
        CharacterizationConfig(
            store_dir=store_dir,
            lmdb_root=lmdb_root,
            tracking_root=tracking_root,
            event_root=event_root,
            season_id="23/24",
            out_dir=out_dir,
        ),
        tracking_loader=_FakeTrackingLoader(),
    )

    assert manifest["counts"]["matches"] == [1]
    assert manifest["counts"]["requested_sequences"] == 1
    assert manifest["config"]["season_id"] == "23/24"
    assert manifest["inputs"]["event_match_ids_discovered"] == [1]


def test_num_matches_skips_completed_unless_force(tmp_path: Path) -> None:
    store_dir = tmp_path / "latents"
    lmdb_root = tmp_path / "lmdb"
    tracking_root = tmp_path / "tracking"
    out_dir = tmp_path / "out"
    tracking_root.mkdir()
    _write_latent_store(store_dir)

    cfg = CharacterizationConfig(
        store_dir=store_dir,
        lmdb_root=lmdb_root,
        tracking_root=tracking_root,
        out_dir=out_dir,
        num_matches=1,
    )
    first = generate_characterization(cfg, tracking_loader=_FakeTrackingLoader())
    assert first["counts"]["matches"] == [1]
    assert first["counts"]["skipped_matches"] == []

    second = generate_characterization(cfg, tracking_loader=_FakeTrackingLoader())
    assert second["counts"]["requested_sequences"] == 0
    assert second["counts"]["matches"] == []

    forced = generate_characterization(
        CharacterizationConfig(
            store_dir=store_dir,
            lmdb_root=lmdb_root,
            tracking_root=tracking_root,
            out_dir=out_dir,
            num_matches=1,
            force=True,
        ),
        tracking_loader=_FakeTrackingLoader(),
    )
    assert forced["counts"]["matches"] == [1]
    assert forced["counts"]["sequence_rows"] == 1


def test_label_rules_emit_multilabel_wide_and_long_outputs() -> None:
    sequence = pd.DataFrame(
        [
            {
                "poss_row": 0,
                "match_id": 1,
                "sequence_id": "10",
                "base_idx": 0,
                "duration_sec": 1.0,
                "period_id": 1,
                "game_clock_mid_sec": 899.9,
                "attacking_team_id": 1,
                "home_team_id": 1,
                "away_team_id": 2,
                "attacking_is_home": 1,
                "mean_ball_x_norm": 8.0,
                "start_ball_x_norm": -8.0,
                "start_ball_y_norm": -8.0,
                "end_ball_x_norm": -8.0,
                "end_ball_y_norm": 8.0,
                "mean_ball_y_norm": 0.0,
                "has_set_piece": 1,
                "is_corner": 1,
                "is_penalty": 0,
                "is_free_kick": 0,
                "is_throw_in": 0,
                "has_shot": 1,
                "has_goal": 0,
                "num_defenders_near_ball_5m": 2,
                "local_defenders_10m": 2,
                "local_attackers_5m": 1,
                "local_defenders_5m": 2,
                "local_attackers_10m": 2,
                "attacking_width_m": 50.0,
                "defensive_width_m": 25.0,
                "attacking_depth_m": 40.0,
                "defensive_depth_m": 15.0,
                "defensive_compactness_m": 12.0,
                "score_diff_for_attacking": 1,
                "attacking_players_min": 10,
                "defensive_players_min": 11,
                "home_players_min": 10,
                "away_players_min": 11,
            },
            {
                "poss_row": 1,
                "match_id": 1,
                "sequence_id": "11",
                "base_idx": 1,
                "duration_sec": 9.0,
                "period_id": 2,
                "game_clock_mid_sec": 1800.0,
                "attacking_team_id": 2,
                "home_team_id": 1,
                "away_team_id": 2,
                "attacking_is_home": 0,
                "mean_ball_x_norm": -8.0,
                "start_ball_x_norm": 8.0,
                "start_ball_y_norm": 8.0,
                "end_ball_x_norm": 8.0,
                "end_ball_y_norm": -8.0,
                "mean_ball_y_norm": 8.0,
                "has_set_piece": 0,
                "is_corner": 0,
                "is_penalty": 1,
                "is_free_kick": 1,
                "is_throw_in": 1,
                "has_shot": 0,
                "has_goal": 1,
                "num_defenders_near_ball_5m": 0,
                "local_defenders_10m": 0,
                "local_attackers_5m": 2,
                "local_defenders_5m": 1,
                "local_attackers_10m": 3,
                "attacking_width_m": 20.0,
                "defensive_width_m": 50.0,
                "attacking_depth_m": 10.0,
                "defensive_depth_m": 40.0,
                "defensive_compactness_m": 35.0,
                "score_diff_for_attacking": -2,
                "attacking_players_min": 11,
                "defensive_players_min": 10,
                "home_players_min": 11,
                "away_players_min": 10,
            },
        ]
    )
    entity = pd.DataFrame(
        [
            {
                "poss_row": 0,
                "match_id": 1,
                "sequence_id": "10",
                "base_idx": 0,
                "entity_type": "player",
                "entity_id": 101,
                "agent_slot": 1,
                "team_id": 1,
                "is_attacking_team": True,
                "start_x": -8.0,
                "start_y": -8.0,
                "end_x": 8.0,
                "end_y": 8.0,
                "mean_distance_to_ball_m": 3.0,
                "min_distance_to_ball_m": 1.5,
                "min_nearest_opponent_distance_m": 1.5,
                "max_opponents_within_2m": 1,
                "max_opponents_within_5m": 1,
                "max_opponents_within_10m": 2,
            },
            {
                "poss_row": 0,
                "match_id": 1,
                "sequence_id": "10",
                "base_idx": 0,
                "entity_type": "player",
                "entity_id": 201,
                "agent_slot": 2,
                "team_id": 2,
                "is_attacking_team": False,
                "start_x": 8.0,
                "start_y": 8.0,
                "end_x": -8.0,
                "end_y": -8.0,
                "mean_distance_to_ball_m": 20.0,
                "min_distance_to_ball_m": 12.0,
                "min_nearest_opponent_distance_m": 8.0,
                "max_opponents_within_2m": 0,
                "max_opponents_within_5m": 0,
                "max_opponents_within_10m": 1,
            },
            {
                "poss_row": 0,
                "match_id": 1,
                "sequence_id": "10",
                "base_idx": 0,
                "entity_type": "ball",
                "entity_id": -2,
                "agent_slot": 0,
                "team_id": 1,
                "is_attacking_team": True,
                "start_x": 0.0,
                "start_y": 0.0,
                "end_x": 0.0,
                "end_y": 0.0,
                "mean_distance_to_ball_m": np.nan,
                "min_distance_to_ball_m": np.nan,
                "min_nearest_opponent_distance_m": np.nan,
                "max_opponents_within_2m": 0,
                "max_opponents_within_5m": 0,
                "max_opponents_within_10m": 0,
            },
        ]
    )

    seq_out, ent_out, labels, manifest = apply_label_rules(sequence, entity)

    assert manifest["status"] == "active"
    assert seq_out.loc[0, "label_ball_mean_third"] == "offensive_third"
    assert seq_out.loc[0, "label_ball_start_zone"] == "defensive_third__left_wing"
    assert seq_out.loc[0, "label_ball_end_zone"] == "defensive_third__right_wing"
    assert bool(seq_out.loc[0, "label_ball_changed_lane"]) is True
    assert seq_out.loc[0, "label_ball_pressure"] == "high_pressure"
    assert seq_out.loc[0, "label_attacking_width"] == "high"
    assert seq_out.loc[0, "label_defensive_width"] == "low"
    assert seq_out.loc[0, "label_attacking_depth"] == "high"
    assert seq_out.loc[0, "label_defensive_depth"] == "low"
    assert seq_out.loc[0, "label_defensive_compactness"] == "compact"
    assert seq_out.loc[0, "label_local_advantage_5m"] == "defense_advantage"
    assert seq_out.loc[0, "label_attacking_score_state"] == "winning"
    assert seq_out.loc[0, "label_score_margin_bucket"] == "one_goal"
    assert seq_out.loc[0, "label_manpower_situation"] == "attacking_team_fewer_players"
    assert seq_out.loc[0, "label_home_player_count_state"] == "short_handed"
    assert seq_out.loc[0, "label_away_player_count_state"] == "full_strength"
    assert seq_out.loc[0, "label_game_time"] == "period_1_0_15"
    assert seq_out.loc[0, "label_period_label"] == "first_half"
    assert seq_out.loc[0, "label_attacking_home_away"] == "attacking_home"
    assert seq_out.loc[1, "label_game_time"] == "period_2_30_plus"
    assert seq_out.loc[1, "label_period_label"] == "second_half"
    assert seq_out.loc[1, "label_attacking_home_away"] == "attacking_away"
    assert seq_out.loc[1, "label_ball_mean_channel"] == "right_wide"
    assert seq_out.loc[1, "label_ball_pressure"] == "low_pressure"
    assert seq_out.loc[1, "label_local_advantage_5m"] == "attack_advantage"
    assert seq_out.loc[1, "label_defensive_compactness"] == "stretched"
    assert seq_out.loc[1, "label_attacking_score_state"] == "losing"
    assert seq_out.loc[1, "label_score_margin_bucket"] == "multi_goal"
    assert seq_out.loc[1, "label_manpower_situation"] == "attacking_team_more_players"
    assert seq_out.loc[1, "label_away_player_count_state"] == "short_handed"
    near_player = ent_out[ent_out["entity_id"] == 101].iloc[0]
    assert near_player["label_entity_role"] == "attacking_player"
    assert near_player["label_player_start_zone"] == "defensive_third__left_wing"
    assert near_player["label_player_end_zone"] == "offensive_third__right_wing"
    assert bool(near_player["label_player_progressed_third"]) is True
    assert near_player["label_nearest_opponent_distance_bucket"] == "tight"
    assert near_player["label_opponent_pressure"] == "tight_pressure"
    assert near_player["label_opponents_within_5m"] == "one"
    assert bool(near_player["label_very_near_ball"]) is True
    assert {"set_piece_sequence", "corner_sequence", "penalty_sequence", "free_kick_sequence", "throw_in_sequence", "shot_sequence", "goal_sequence", "near_ball", "ball_start_zone", "ball_changed_lane", "player_start_zone", "player_progressed_third", "ball_pressure", "defensive_compactness", "local_advantage_5m", "attacking_score_state", "home_player_count_state", "opponent_pressure", "opponents_within_5m"}.issubset(
        set(labels["label_name"].tolist())
    )
    assert "match_phase" not in set(labels["label_name"].tolist())


def test_game_time_rule_boundaries_and_unknown() -> None:
    sequence = pd.DataFrame(
        [
            {"poss_row": 0, "match_id": 1, "sequence_id": "a", "base_idx": 0, "duration_sec": 1.0, "period_id": 1, "game_clock_mid_sec": 899.9, "attacking_team_id": 1, "home_team_id": 1, "away_team_id": 2, "attacking_is_home": 1, "mean_ball_x_norm": 0, "start_ball_x_norm": 0, "start_ball_y_norm": 0, "end_ball_x_norm": 0, "end_ball_y_norm": 0, "mean_ball_y_norm": 0, "has_set_piece": 0, "has_shot": 0, "has_goal": 0},
            {"poss_row": 1, "match_id": 1, "sequence_id": "b", "base_idx": 1, "duration_sec": 1.0, "period_id": 1, "game_clock_mid_sec": 900.0, "attacking_team_id": 1, "home_team_id": 1, "away_team_id": 2, "attacking_is_home": 1, "mean_ball_x_norm": 0, "start_ball_x_norm": 0, "start_ball_y_norm": 0, "end_ball_x_norm": 0, "end_ball_y_norm": 0, "mean_ball_y_norm": 0, "has_set_piece": 0, "has_shot": 0, "has_goal": 0},
            {"poss_row": 2, "match_id": 1, "sequence_id": "c", "base_idx": 2, "duration_sec": 1.0, "period_id": 1, "game_clock_mid_sec": 1799.9, "attacking_team_id": 1, "home_team_id": 1, "away_team_id": 2, "attacking_is_home": 1, "mean_ball_x_norm": 0, "start_ball_x_norm": 0, "start_ball_y_norm": 0, "end_ball_x_norm": 0, "end_ball_y_norm": 0, "mean_ball_y_norm": 0, "has_set_piece": 0, "has_shot": 0, "has_goal": 0},
            {"poss_row": 3, "match_id": 1, "sequence_id": "d", "base_idx": 3, "duration_sec": 1.0, "period_id": 1, "game_clock_mid_sec": 1800.0, "attacking_team_id": 1, "home_team_id": 1, "away_team_id": 2, "attacking_is_home": 1, "mean_ball_x_norm": 0, "start_ball_x_norm": 0, "start_ball_y_norm": 0, "end_ball_x_norm": 0, "end_ball_y_norm": 0, "mean_ball_y_norm": 0, "has_set_piece": 0, "has_shot": 0, "has_goal": 0},
            {"poss_row": 4, "match_id": 1, "sequence_id": "e", "base_idx": 4, "duration_sec": 1.0, "period_id": -1, "game_clock_mid_sec": np.nan, "attacking_team_id": -1, "home_team_id": -1, "away_team_id": -1, "attacking_is_home": -1, "mean_ball_x_norm": 0, "start_ball_x_norm": 0, "start_ball_y_norm": 0, "end_ball_x_norm": 0, "end_ball_y_norm": 0, "mean_ball_y_norm": 0, "has_set_piece": 0, "has_shot": 0, "has_goal": 0},
            {"poss_row": 5, "match_id": 1, "sequence_id": "f", "base_idx": 5, "duration_sec": 1.0, "period_id": 2, "game_clock_mid_sec": 2700.0, "attacking_team_id": 1, "home_team_id": 1, "away_team_id": 2, "attacking_is_home": 1, "mean_ball_x_norm": 0, "start_ball_x_norm": 0, "start_ball_y_norm": 0, "end_ball_x_norm": 0, "end_ball_y_norm": 0, "mean_ball_y_norm": 0, "has_set_piece": 0, "has_shot": 0, "has_goal": 0},
            {"poss_row": 6, "match_id": 1, "sequence_id": "g", "base_idx": 6, "duration_sec": 1.0, "period_id": 2, "game_clock_mid_sec": 3600.0, "attacking_team_id": 1, "home_team_id": 1, "away_team_id": 2, "attacking_is_home": 1, "mean_ball_x_norm": 0, "start_ball_x_norm": 0, "start_ball_y_norm": 0, "end_ball_x_norm": 0, "end_ball_y_norm": 0, "mean_ball_y_norm": 0, "has_set_piece": 0, "has_shot": 0, "has_goal": 0},
            {"poss_row": 7, "match_id": 1, "sequence_id": "h", "base_idx": 7, "duration_sec": 1.0, "period_id": 2, "game_clock_mid_sec": 4500.0, "attacking_team_id": 1, "home_team_id": 1, "away_team_id": 2, "attacking_is_home": 1, "mean_ball_x_norm": 0, "start_ball_x_norm": 0, "start_ball_y_norm": 0, "end_ball_x_norm": 0, "end_ball_y_norm": 0, "mean_ball_y_norm": 0, "has_set_piece": 0, "has_shot": 0, "has_goal": 0},
        ]
    )
    entity = pd.DataFrame(columns=["entity_type", "mean_distance_to_ball_m"])
    seq_out, _ent_out, labels, manifest = apply_label_rules(sequence, entity)

    assert "game_time" in manifest["rules"]
    assert seq_out["label_game_time"].tolist() == [
        "period_1_0_15",
        "period_1_15_30",
        "period_1_15_30",
        "period_1_30_plus",
        "unknown",
        "period_2_0_15",
        "period_2_15_30",
        "period_2_30_plus",
    ]
    assert seq_out["label_period_label"].tolist() == [
        "first_half",
        "first_half",
        "first_half",
        "first_half",
        "unknown",
        "second_half",
        "second_half",
        "second_half",
    ]
    assert "game_time" in set(labels["label_name"].tolist())


def test_set_piece_labels_are_unknown_when_event_coverage_unavailable() -> None:
    sequence = pd.DataFrame(
        [
            {
                "poss_row": 0,
                "match_id": 1,
                "sequence_id": "10",
                "base_idx": 0,
                "duration_sec": 1.0,
                "period_id": 1,
                "game_clock_mid_sec": 10.0,
                "attacking_team_id": 1,
                "home_team_id": 1,
                "away_team_id": 2,
                "attacking_is_home": 1,
                "mean_ball_x_norm": 0.0,
                "start_ball_x_norm": 0.0,
                "start_ball_y_norm": 0.0,
                "end_ball_x_norm": 0.0,
                "end_ball_y_norm": 0.0,
                "mean_ball_y_norm": 0.0,
                "has_set_piece": 0,
                "is_corner": 0,
                "is_penalty": 0,
                "is_free_kick": 0,
                "is_throw_in": 0,
                "set_piece_coverage": "unavailable",
                "has_shot": 0,
                "has_goal": 0,
            }
        ]
    )
    entity = pd.DataFrame(columns=["entity_type", "mean_distance_to_ball_m"])

    seq_out, _ent_out, labels, _manifest = apply_label_rules(sequence, entity)

    assert pd.isna(seq_out.loc[0, "label_set_piece_sequence"])
    assert pd.isna(seq_out.loc[0, "label_corner_sequence"])
    assert "set_piece_sequence" not in set(labels["label_name"].tolist())


def test_add_match_context_features_accumulates_score_by_match_order() -> None:
    sequence = pd.DataFrame(
        [
            {
                "poss_row": 0,
                "match_id": 1,
                "period_id": 1,
                "game_clock_start_sec": 100.0,
                "start_frame": 10,
                "home_team_id": 1,
                "away_team_id": 2,
                "attacking_team_id": 1,
                "defending_team_id": 2,
                "has_goal": 1,
            },
            {
                "poss_row": 1,
                "match_id": 1,
                "period_id": 1,
                "game_clock_start_sec": 200.0,
                "start_frame": 20,
                "home_team_id": 1,
                "away_team_id": 2,
                "attacking_team_id": 2,
                "defending_team_id": 1,
                "has_goal": 0,
            },
            {
                "poss_row": 2,
                "match_id": 1,
                "period_id": 1,
                "game_clock_start_sec": 300.0,
                "start_frame": 30,
                "home_team_id": 1,
                "away_team_id": 2,
                "attacking_team_id": 2,
                "defending_team_id": 1,
                "has_goal": 1,
            },
        ]
    )

    out = add_match_context_features(sequence)

    assert out.loc[0, "home_score_before"] == 0
    assert out.loc[0, "home_score_after"] == 1
    assert out.loc[1, "home_score_before"] == 1
    assert out.loc[1, "away_score_before"] == 0
    assert out.loc[1, "score_diff_for_attacking"] == -1
    assert out.loc[2, "away_score_before"] == 0
    assert out.loc[2, "away_score_after"] == 1
