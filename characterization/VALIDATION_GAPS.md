# Characterization Validation Gaps

This document records issues found while reviewing the current notebook outputs in `_data/characterization_notebook`.

## Current Validation Context

- The reviewed output was generated with `LIMIT=10`.
- Only 7 sequences were successfully characterized.
- 3 requested sequences failed with `No tracking rows for match_id=32230`.
- All valid rows came from match `32230`.
- The sample is too small and too early-match-biased to validate global label distributions.

## Gaps Identified

### 1. Non-representative sample

The previous notebook run used only 10 latent rows and produced 7 valid sequences. Distributions such as `game_time`, score state, manpower state, set-piece subtypes, shots, goals, pressure, and spatial transitions should not be interpreted as representative from this sample.

Action: rerun at least one complete match before evaluating distributions. The notebook now defaults to one full local match with `LIMIT=None`.

### 2. Tracking/LMDB alignment failures

Three rows failed because raw tracking had no rows for the corresponding `(match_id, sequence_id)`:

- `match_id=32230`, `sequence_id=105`
- `match_id=32230`, `sequence_id=106`
- `match_id=32230`, `sequence_id=109`

Action: investigate whether `sequence_id` values in `poss_meta.parquet`, LMDB extra metadata, and raw tracking use the same sequence identity and filtering rules.

### 3. Frame-count mismatches

Some valid rows had warnings like:

- `tracking frame count != lmdb num_frames (20 != 37)`
- `tracking frame count != lmdb num_frames (14 != 18)`
- `tracking frame count != lmdb num_frames (28 != 31)`

The current helper selects the last `num_frames` raw tracking frames for each sequence. If tracking contains fewer rows than the LMDB model window, timing and visualization are only partially aligned.

Action: audit window construction against LMDB metadata and raw tracking frame IDs. Add a coverage metric such as `tracking_frame_count / num_frames`.

### 4. Ball pressure likely over-detected

In the reviewed sample, `label_ball_pressure` was `high_pressure` for 7/7 valid sequences. The underlying nearest-player-to-ball distances were often near zero, and the pressure rule currently uses the maximum number of defenders near the ball in any frame of the sequence.

This may over-detect high pressure in longer windows because a single crowded frame can label the whole sequence as high pressure.

Action: consider pressure labels based on temporal persistence, for example percentage of frames with at least one/two defenders within 5m, mean defenders within radius, or separate `max_pressure` and `sustained_pressure` labels.

### 5. Set-piece subtype under-detection

The reviewed sample had one `set_piece_sequence=True`, but all subtype labels were false:

- `corner_sequence=False`
- `penalty_sequence=False`
- `free_kick_sequence=False`
- `throw_in_sequence=False`

The LMDB item had `has_set_piece=1`, while subtype flags in `extra_meta` were zero.

Action: verify whether subtype flags were populated during LMDB build. If not, enrich from event data or mark subtype labels as unavailable instead of false.

### 6. Spatial third naming inconsistency

The older broad third label uses `final_third`, while the newer start/end spatial labels use `offensive_third`.

Examples:

- `label_ball_end_third` can be `final_third`.
- `label_ball_end_third_3` and spatial zones use `offensive_third`.

Action: standardize on one vocabulary, preferably `offensive_third`, or document the legacy alias clearly.

### 7. Score and manpower labels not stress-tested

The reviewed sample contained only:

- `label_attacking_score_state=drawing`
- `label_score_margin_bucket=level`
- `label_manpower_situation=even_strength`
- `home/away_player_count_state=full_strength`

This is plausible for a short first-half sample, but it does not validate score changes, red-card/off-field scenarios, or non-even manpower states.

Action: validate on full matches and intentionally inspect sequences after goals, substitutions, and player-count changes.

### 8. Reproducibility/performance of notebook runs

Raw tracking loading can be slow, and complete-match characterization may take significantly longer than a smoke test. The notebook should keep a small smoke-test option documented, but the default should be a full-match run for meaningful label distributions.

Action: keep `LIMIT=None` for validation runs and temporarily set `LIMIT=10` only for path/debug smoke tests.

## Current Notebook Default

The notebook now defaults to:

- `SELECTED_MATCH_ID = first local tracking match`
- `MATCH_IDS = (SELECTED_MATCH_ID,)`
- `LIMIT = None`

This processes all latent rows for one local match, using the available raw tracking and LMDB data.
