"""Deterministic, manufacturer-stratified predictor-group partitions."""

import json

import numpy as np
import pandas as pd

from src import config

PARTITIONS = ("train", "validation", "test")
RATIOS = (config.TRAIN_RATIO, config.VALIDATION_RATIO, config.TEST_RATIO)
ID_COLUMNS = ["listing_id", "group_id", "manufacturer"]
LISTINGS_PATH = config.PROCESSED_DATA_DIR / "listings.parquet"
SPLITS_PATH = config.RESULTS_DIR / "splits.csv"
SPLIT_COUNTS_PATH = config.RESULTS_DIR / "split_counts.csv"
SPLIT_CONFIG_PATH = config.ARTIFACTS_DIR / "split_config.json"


def assign_splits(records: pd.DataFrame, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Allocate shuffled, sorted unique groups independently within each manufacturer.

    Allocation uses group counts, not prices or target-derived information.
    Round cumulative group boundaries to the nearest integer (ties to even).
    """
    ids = records[ID_COLUMNS].copy()
    if ids.empty or ids.isna().any().any() or not ids["listing_id"].is_unique:
        raise ValueError("Nonempty, unique and complete listing identifiers are required.")
    groups = ids[["manufacturer", "group_id"]].drop_duplicates()
    if not groups["group_id"].is_unique:
        raise ValueError("A predictor group cannot span manufacturers.")
    rng = np.random.default_rng(seed)
    assignments = []
    for manufacturer, block in groups.groupby("manufacturer", sort=True):
        ordered = np.asarray(sorted(block["group_id"].tolist()), dtype=object)
        shuffled = rng.permutation(ordered)
        n = len(shuffled)
        first = round(n * RATIOS[0])
        second = round(n * sum(RATIOS[:2]))
        for partition, values in zip(PARTITIONS, (shuffled[:first], shuffled[first:second], shuffled[second:])):
            assignments.extend((value, partition) for value in values)
    mapping = pd.DataFrame(assignments, columns=["group_id", "partition"])
    result = ids.merge(mapping, on="group_id", how="left", validate="many_to_one")
    result = result.sort_values("listing_id", kind="stable").reset_index(drop=True)
    validate_splits(ids, result)
    return result


def validate_splits(records: pd.DataFrame, splits: pd.DataFrame) -> None:
    """Reject incomplete, overlapping, or inconsistent assignments."""
    if splits[ID_COLUMNS + ["partition"]].isna().any().any():
        raise ValueError("Incomplete split assignments.")
    if not splits["listing_id"].is_unique or not records["listing_id"].is_unique:
        raise ValueError("Duplicate listing identifiers.")
    if set(splits["listing_id"]) != set(records["listing_id"]):
        raise ValueError("Split assignments are not exhaustive.")
    if not set(splits["partition"]).issubset(PARTITIONS):
        raise ValueError("Unknown partition.")
    expected = records[ID_COLUMNS].sort_values("listing_id").reset_index(drop=True)
    actual = splits[ID_COLUMNS].sort_values("listing_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False)
    if splits.groupby("group_id")["partition"].nunique().max() != 1:
        raise ValueError("A predictor group crosses partitions.")


def split_summary(splits: pd.DataFrame) -> pd.DataFrame:
    """Return row and group counts, shares, and deviations for each manufacturer."""
    rows = []
    blocks = [("ALL", splits)] + list(splits.groupby("manufacturer", sort=True))
    for manufacturer, block in blocks:
        for partition, target in zip(PARTITIONS, RATIOS):
            subset = block[block["partition"].eq(partition)]
            share = len(subset) / len(block)
            group_count = subset["group_id"].nunique()
            group_share = group_count / block["group_id"].nunique()
            rows.append({"manufacturer": manufacturer, "partition": partition,
                         "rows": len(subset), "groups": group_count, "row_share": share,
                         "group_share": group_share, "target_share": target,
                         "row_deviation_pp": 100 * (share - target),
                         "group_deviation_pp": 100 * (group_share - target)})
    return pd.DataFrame(rows)


def prepare_splits() -> pd.DataFrame:
    """Write fixed assignments and configuration without reading target prices."""
    records = pd.read_parquet(LISTINGS_PATH, columns=ID_COLUMNS)
    splits = assign_splits(records)
    counts = split_summary(splits)
    if set(splits["partition"]) != set(PARTITIONS):
        raise ValueError("All three partitions must contain data.")
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    splits.to_csv(SPLITS_PATH, index=False)
    counts.to_csv(SPLIT_COUNTS_PATH, index=False)
    settings = {"seed": config.RANDOM_SEED, "partitions": dict(zip(PARTITIONS, RATIOS)),
                "algorithm": "Sort groups, shuffle within manufacturer with NumPy default_rng, round cumulative group boundaries.",
                "assignment_unit": "canonical predictor group", "uses_target": False,
                "listing_count": len(splits), "group_count": splits["group_id"].nunique(),
                "counts": counts.to_dict(orient="records")}
    SPLIT_CONFIG_PATH.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("\nSPLIT SUMMARY")
    print(counts[counts["manufacturer"].eq("ALL")].to_string(index=False))
    print("\nMANUFACTURER ROW COUNTS")
    print(counts[counts["manufacturer"].ne("ALL")].pivot(index="manufacturer", columns="partition", values="rows").to_string())
    return splits


def load_splits() -> pd.DataFrame:
    return pd.read_csv(SPLITS_PATH, dtype=str)


def load_partition(partition: str, columns=None) -> pd.DataFrame:
    """Read only requested partition rows; callers must explicitly request test."""
    if partition not in PARTITIONS:
        raise ValueError(f"Unknown partition: {partition}")
    assignments = load_splits()
    selected = assignments.loc[assignments["partition"].eq(partition), "listing_id"].tolist()
    requested = None if columns is None else list(dict.fromkeys(["listing_id", *columns]))
    frame = pd.read_parquet(LISTINGS_PATH, columns=requested, filters=[("listing_id", "in", selected)])
    if not frame["listing_id"].is_unique or set(frame["listing_id"]) != set(selected):
        raise ValueError("Partition data do not match saved assignments.")
    return frame.sort_values("listing_id", kind="stable").reset_index(drop=True)


if __name__ == "__main__":
    prepare_splits()
