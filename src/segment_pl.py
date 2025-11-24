# %% imports
import polars as pl
from dataclasses import dataclass

# type hints
from typing import Optional, Tuple

# modules
from metadata import MetaData
from flights import FlightsData
import utils


@dataclass
class PhaseConfig:
    # Vertical rate thresholds (ft/min)
    roc_climb_min: float = 300.0
    roc_descent_max: float = -300.0

    # Smoothing window (samples)
    smooth_window_small: int = 5


# def _has_col(lf: pl.LazyFrame, name: str) -> bool:
#     try:
#         return name in lf.columns
#     except Exception:
#         # Fallback: inspect schema if available
#         return name in getattr(lf, "schema", {})


@utils.timeit(label="preprocess_long_lazy", unit="ms")
def preprocess_long_lazy(
    lf: pl.LazyFrame,
    config: PhaseConfig = PhaseConfig(),
) -> pl.LazyFrame:
    """
    Preprocess a long (multi-flight) timeseries LazyFrame.

    - Keep standard columns if present
    - Parse timestamp -> Datetime[ns, UTC]
    - Sort within flight by timestamp/source, collapse duplicate timestamps per (flight_id, timestamp)
    - Compute smoothed altitude and vertical rate (ft/min)

    Returns a LazyFrame with:
      [flight_id, timestamp, longitude?, latitude?, altitude, vertical_rate?,
       alt_smooth, roc_fpm_raw, roc_fpm]
    """
    # Resolve schema once to avoid repeated lazy schema resolution
    schema = lf.collect_schema()
    names = set(schema.names())

    keep_candidates = {
        "flight_id",
        "timestamp",
        "longitude",
        "latitude",
        "altitude",
        "vertical_rate",
        "source",
    }
    keep = [c for c in keep_candidates if c in names]

    lf = lf.select(keep)

    # Parse timestamp -> Datetime[ns] in UTC based on input dtype
    ts_dtype = schema.get("timestamp")
    if ts_dtype == pl.Utf8:
        ts_expr = pl.col("timestamp").str.strptime(
            pl.Datetime("ns", "UTC"), strict=False
        )
    elif isinstance(ts_dtype, pl.DataType) and ts_dtype == pl.Datetime:
        ts_expr = pl.col("timestamp").dt.replace_time_zone("UTC")
    else:
        ts_expr = pl.col("timestamp").cast(pl.Datetime("ns", "UTC"))

    lf = lf.with_columns(timestamp=ts_expr.alias("timestamp")).drop_nulls(["timestamp"])

    # Sort within flight by time (and by source if present)
    sort_by = ["flight_id", "timestamp"] + (["source"] if "source" in keep else [])
    lf = lf.sort(sort_by)

    # Collapse duplicate timestamps per flight: median of numeric columns
    aggs = []
    if "longitude" in keep:
        aggs.append(pl.col("longitude").median().alias("longitude"))
    if "latitude" in keep:
        aggs.append(pl.col("latitude").median().alias("latitude"))
    aggs.append(pl.col("altitude").cast(pl.Float64).median().alias("altitude"))
    if "vertical_rate" in keep:
        aggs.append(
            pl.col("vertical_rate").cast(pl.Float64).median().alias("vertical_rate")
        )

    lf = (
        lf.group_by(["flight_id", "timestamp"]).agg(aggs).sort(["flight_id", "timestamp"])  # type: ignore[arg-type]
    )

    # Compute rate of climb (ft/min). Fill nulls in vertical_rate from altitude/time.
    epoch_ns = pl.col("timestamp").dt.epoch("ns")
    dalt = pl.col("altitude").diff().over("flight_id")
    dt_ns = epoch_ns.diff().over("flight_id")
    est_roc = (
        pl.when(dt_ns > 0)
        .then((dalt / (dt_ns.cast(pl.Float64) / 1e9)) * 60.0)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )

    if "vertical_rate" in keep:
        roc_raw = pl.coalesce([pl.col("vertical_rate").cast(pl.Float64), est_roc])
    else:
        roc_raw = est_roc

    # Rolling median smoothing (length-based, non-centered in Polars)
    win = max(1, int(config.smooth_window_small))
    lf = lf.with_columns(
        alt_smooth=pl.col("altitude")
        .rolling_median(window_size=win, min_samples=max(1, win // 2), center=True)
        .over("flight_id"),
        roc_fpm_raw=roc_raw.alias("roc_fpm_raw"),
    )

    lf = lf.with_columns(
        roc_fpm=pl.col("roc_fpm_raw")
        .rolling_median(window_size=win, min_samples=max(1, win // 2), center=True)
        .over("flight_id")
    )

    return lf


@utils.timeit(label="segment_all_flights", unit="ms")
def segment_all_flights(
    lf: pl.LazyFrame,
    config: PhaseConfig = PhaseConfig(),
    gap_seconds: int = 600,
) -> Tuple[pl.LazyFrame, pl.LazyFrame]:
    """
    Create initial phase labels and segments for all flights lazily (no min-merge yet).

    Returns (points_lf, segments0_lf)
      - points_lf: LazyFrame with per-point columns including phase0, valid, chunk_id, run_id
      - segments0_lf: LazyFrame with per-run segments built from consecutive identical phase0 within chunks
    """
    lf_p = preprocess_long_lazy(lf, config)

    # Valid mask: timestamp + roc finite
    valid = (
        pl.col("timestamp").is_not_null()
        & pl.col("roc_fpm").is_not_null()
        & pl.col("roc_fpm").is_finite()
    )

    epoch_ns = pl.col("timestamp").dt.epoch(time_unit="ns")
    dt_ns = epoch_ns.diff().over("flight_id")
    dt_s = dt_ns.cast(pl.Float64) / 1e9

    prev_valid = pl.col("valid").shift(1).over("flight_id").fill_null(False)
    new_chunk = (
        (~prev_valid & pl.col("valid"))
        | (pl.col("valid") & ((dt_s > gap_seconds).fill_null(False)))
    ).fill_null(False)

    points = (
        lf_p.with_columns(
            valid=valid.alias("valid"),
        )
        .with_columns(
            new_chunk=(
                (
                    (~pl.col("valid").shift(1).over("flight_id").fill_null(False))
                    & pl.col("valid")
                )
                | (pl.col("valid") & ((dt_s > gap_seconds).fill_null(False)))
            ).fill_null(False)
        )
        .with_columns(
            # chunk id starts at 0 for first valid row in each flight; null for invalid rows
            chunk_cum=pl.col("new_chunk")
            .cast(pl.Int64)
            .cum_sum()
            .over("flight_id"),
        )
        .with_columns(
            chunk_id=pl.when(pl.col("valid"))
            .then(pl.col("chunk_cum") - 1)
            .otherwise(pl.lit(None, dtype=pl.Int64))
        )
        .drop(["chunk_cum"])
        .with_columns(
            phase0=pl.when(pl.col("roc_fpm") >= config.roc_climb_min)
            .then(pl.lit("CLIMB"))
            .when(pl.col("roc_fpm") <= config.roc_descent_max)
            .then(pl.lit("DESCENT"))
            .otherwise(pl.lit("LEVEL"))
        )
        # Row indices per flight / per chunk; both guaranteed >= 0
        .with_columns(
            row_idx_in_flight=(
                pl.col("timestamp").rank("ordinal").over("flight_id") - 1
            ).cast(pl.Int64),
            row_idx_in_chunk=(
                pl.col("timestamp").rank("ordinal").over(["flight_id", "chunk_id"]) - 1
            ).cast(pl.Int64),
        )
        .with_columns(
            # IMPORTANT: detect phase changes within each chunk
    phase_change=(
        (
            pl.col("phase0")
            != pl.col("phase0").shift(1).over(["flight_id", "chunk_id"])
        )
        | pl.col("new_chunk")
    ).fill_null(True),
        )
        .with_columns(
            run_id=pl.col("phase_change")
            .cast(pl.Int64)
            .cum_sum()
            .over(["flight_id", "chunk_id"])
            - 1,
        )
        .drop(["phase_change"])
    )

    segments0 = (
        points.filter(pl.col("valid"))
        .group_by(["flight_id", "chunk_id", "run_id"])
        .agg(
            phase=pl.col("phase0").first(),
            start_idx=pl.col("row_idx_in_flight").min(),
            end_idx=pl.col("row_idx_in_flight").max(),
            start_time=pl.col("timestamp").min(),
            end_time=pl.col("timestamp").max(),
            duration_s=(
                pl.col("timestamp").dt.epoch("ns").max()
                - pl.col("timestamp").dt.epoch("ns").min()
            ).cast(pl.Float64)
            / 1e9,
            n_rows=(
                pl.col("row_idx_in_flight").max()
                - pl.col("row_idx_in_flight").min()
                + 1
            ),
        )
        .sort(["flight_id", "chunk_id", "start_idx"])
    )
    return points, segments0


def _merge_short_segments_per_group(
    segs: list[dict],
    min_dur: float,
    min_rows: int,
) -> tuple[list[dict], list[tuple[int, str]]]:
    """
    Iteratively merge short segments within a single (flight_id, chunk_id) group.

    Returns (final_compacted_segments, mapping_of_original_run_id_to_final_phase)

    Each seg dict must contain keys: phase, start_idx, end_idx, duration_s, run_id,
    start_time, end_time
    """
    if not segs:
        return [], []

    # Seed working list; track which original run_ids are contained in each segment
    work = []
    for s in segs:
        s2 = dict(s)
        s2["orig_runs"] = [int(s["run_id"])]
        work.append(s2)

    def is_short(s: dict) -> bool:
        rows = int(s["end_idx"]) - int(s["start_idx"]) + 1
        try:
            dur = float(s.get("duration_s") or 0.0)
        except (TypeError, ValueError):
            dur = 0.0
        return rows < min_rows or dur < min_dur or dur <= 0.0

    max_passes = 10
    for _ in range(max_passes):
        changed = False
        # Decide targets for short segments
        for i, s in enumerate(work):
            if not is_short(s):
                continue
            prev_seg = work[i - 1] if i - 1 >= 0 else None
            next_seg = work[i + 1] if i + 1 < len(work) else None
            if prev_seg is None and next_seg is None:
                continue
            if (
                prev_seg is not None
                and next_seg is not None
                and prev_seg["phase"] == next_seg["phase"]
            ):
                tgt = prev_seg["phase"]
            else:
                prev_dur_val = (
                    prev_seg.get("duration_s") if prev_seg is not None else -1.0
                )
                next_dur_val = (
                    next_seg.get("duration_s") if next_seg is not None else -1.0
                )
                prev_dur = float(prev_dur_val or 0.0)
                next_dur = float(next_dur_val or 0.0)
                if (prev_seg is not None) and (
                    prev_dur >= next_dur or next_seg is None
                ):
                    tgt = prev_seg["phase"]
                else:
                    tgt = next_seg["phase"] if next_seg is not None else s["phase"]
            if s["phase"] != tgt:
                s["phase"] = tgt
                changed = True

        # Compact consecutive equal-phase segments and update durations/indices
        new_work: list[dict] = []
        for s in work:
            if not new_work or new_work[-1]["phase"] != s["phase"]:
                new_work.append(dict(s))
            else:
                prev = new_work[-1]
                prev["end_idx"] = s["end_idx"]
                prev["end_time"] = s["end_time"]
                prev_dur = float(prev.get("duration_s") or 0.0)
                curr_dur = float(s.get("duration_s") or 0.0)
                prev["duration_s"] = prev_dur + curr_dur
                prev["orig_runs"].extend(s.get("orig_runs", []))
                changed = True  # segmentation changed
        work = new_work

        if not any(is_short(s) for s in work) and not changed:
            break

    # Final compacted segments without aux field
    compact = [
        {k: v for k, v in s.items() if k not in {"orig_runs", "run_id"}} for s in work
    ]

    # Mapping from original run_id to final phase label
    mapping: list[tuple[int, str]] = []
    for s in work:
        ph = s["phase"]
        for rid in s.get("orig_runs", []):
            mapping.append((int(rid), ph))

    return compact, mapping


@utils.timeit(label="merge_and_finalize_segments", unit="ms")
def merge_and_finalize_segments(
    segments0_df: pl.DataFrame,
    min_duration_s: Optional[float] = None,
    min_rows: Optional[int] = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Iteratively merge short segments within each (flight_id, chunk_id) group.

    Returns (segments_final_df, run_phase_mapping_df)
      - segments_final_df: compacted segments after merges (and final safety drop)
      - run_phase_mapping_df: mapping (flight_id, chunk_id, run_id) -> phase_final
    """
    if segments0_df.height == 0:
        return segments0_df, pl.DataFrame(
            {"flight_id": [], "chunk_id": [], "run_id": [], "phase_final": []}
        )

    min_rows_eff = int(min_rows) if min_rows is not None else 1
    min_dur_eff = float(min_duration_s) if min_duration_s is not None else -1.0

    all_compact: list[dict] = []
    all_map_rows: list[dict] = []

    for (fid, chunk), grp in segments0_df.group_by(
        ["flight_id", "chunk_id"], maintain_order=True
    ):
        grp_sorted = grp.sort("start_idx")
        # Convert to Python dicts for easier neighbor edits
        segs_list = [
            {
                "run_id": int(r["run_id"]),
                "phase": r["phase"],
                "start_idx": int(r["start_idx"]),
                "end_idx": int(r["end_idx"]),
                "start_time": r["start_time"],
                "end_time": r["end_time"],
                "duration_s": float(r["duration_s"]),
            }
            for r in grp_sorted.iter_rows(named=True)
        ]

        compact, mapping = _merge_short_segments_per_group(
            segs_list, min_dur_eff, min_rows_eff
        )

        # Final safety: drop any remaining too-short segments in the segment table only
        compact = [
            s
            for s in compact
            if (int(s["end_idx"]) - int(s["start_idx"]) + 1) >= min_rows_eff
            and float(s.get("duration_s") or 0.0) >= max(min_dur_eff, 0.0)
        ]

        for s in compact:
            row = {
                "flight_id": fid,
                "chunk_id": chunk,
                "phase": s["phase"],
                "start_idx": s["start_idx"],
                "end_idx": s["end_idx"],
                "start_time": s["start_time"],
                "end_time": s["end_time"],
                "duration_s": s["duration_s"],
            }
            all_compact.append(row)

        for run_id, ph in mapping:
            all_map_rows.append(
                {
                    "flight_id": fid,
                    "chunk_id": chunk,
                    "run_id": run_id,
                    "phase_final": ph,
                }
            )

    segments_final_df = (
        pl.DataFrame(all_compact) if all_compact else segments0_df.clear()
    )
    mapping_df = (
        pl.DataFrame(all_map_rows)
        if all_map_rows
        else pl.DataFrame(
            {"flight_id": [], "chunk_id": [], "run_id": [], "phase_final": []}
        )
    )

    return segments_final_df, mapping_df


@utils.timeit(label="run_for_all_flights_lazy", unit="ms")
def run_for_all_flights_lazy(
    lf_long: pl.LazyFrame,
    config: PhaseConfig = PhaseConfig(),
    gap_seconds: int = 600,
    min_duration_s: Optional[float] = 5.0,
    min_rows: Optional[int] = None,
) -> tuple[pl.LazyFrame, pl.DataFrame]:
    """
    End-to-end pipeline on a long LazyFrame with multiple flights.

    Parameters
    - lf_long: polars.LazyFrame with columns at least [flight_id, timestamp, altitude] and optionally [longitude, latitude, vertical_rate, source]
    - config: PhaseConfig thresholds
    - gap_seconds: split segments when time gap within a flight exceeds this many seconds
    - min_duration_s: merge too-short segments until this min duration is met, per original algorithm
    - min_rows: minimum number of consecutive rows for a valid segment (merged otherwise)

    Returns
    - labeled_points_lf: LazyFrame of all points with final 'phase' column
    - segments_final_df: Polars DataFrame of final segments per (flight_id)
    """
    points_lf, segments0_lf = segment_all_flights(
        lf_long, config=config, gap_seconds=gap_seconds
    )

    # Compute merges eagerly on the run-level segments
    segments0_df = segments0_lf.collect()
    segments_final_df, mapping_df = merge_and_finalize_segments(
        segments0_df,
        min_duration_s=min_duration_s,
        min_rows=min_rows,
    )

    # Join mapping back to points to assign final phase per point
    if mapping_df.height == 0:
        labeled_points_lf = points_lf.with_columns(phase=pl.lit(None, dtype=pl.Utf8))
    else:
        labeled_points_lf = (
            points_lf.join(
                mapping_df.lazy(),
                on=["flight_id", "chunk_id", "run_id"],
                how="left",
            )
            .with_columns(phase=pl.coalesce([pl.col("phase_final"), pl.col("phase0")]))
            .drop(["phase_final"])  # keep phase0 if needed for debugging
        )

    # Ensure duration_s exactly matches end-start
    if segments_final_df.height > 0:
        segments_final_df = segments_final_df.with_columns(
            duration_s=(
                pl.col("end_time").dt.epoch("ns") - pl.col("start_time").dt.epoch("ns")
            ).cast(pl.Float64)
            / 1e9
        )

    return labeled_points_lf, segments_final_df


if __name__ == "__main__":
    suffix = "_train"
    # Load schema
    schema_flights_yaml = utils.load_config("schema/schema_flights.yaml")
    schema_flights = utils.load_polars_schema_from_yaml(schema_flights_yaml)

    flights = FlightsData(
        path=f"C:/Users/nitya/Box/PRC-data-2025/flights{suffix}_weather", 
        schema=schema_flights,
        suffix=suffix
    )
    meta = MetaData(path="C:/Users/nitya/Box/PRC-data-2025", suffix=suffix)
    # meta.load() # loaded by default

    min_dur = 60
    points_lf, segs_df = run_for_all_flights_lazy(
        flights.data, min_duration_s=min_dur
    )

    segs_df.write_parquet(f"segs_df{suffix}_{str(min_dur)}.parquet")
