"""Deterministic source audit, canonicalization and duplicate handling."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, data

NUMERIC_COLUMNS = ("price", "year", "mileage", "engineSize", "mpg", "tax")
CATEGORICAL_COLUMNS = ("model", "transmission", "fuelType")
SOURCE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
PREDICTOR_COLUMNS = (
    "manufacturer", "model", "year", "mileage", "transmission",
    "fuelType", "engineSize", "mpg", "tax",
)
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "?", "-"}
HEADER_ALIASES = {"tax(\u00a3)": "tax", "fuel type": "fuelType", "engine size": "engineSize"}
CATEGORY_LABELS = {
    "transmission": {x.casefold(): x for x in ("Manual", "Automatic", "Semi-Auto", "Other")},
    "fuelType": {x.casefold(): x for x in ("Petrol", "Diesel", "Hybrid", "Electric", "Other")},
}
# Fixed physical/calendar bounds; not estimated from target prices.
MIN_VALID_YEAR = 1886
MAX_VALID_YEAR = 2026
HISTORICAL_REVIEW_YEAR = 1970

CLEANING_RULES = {
    "source_order": "Alphabetical source filename, then 1-based CSV data record number.",
    "missing_tokens": sorted(MISSING_TOKENS),
    "numeric_parsing": "Trim whitespace, parse as finite numeric values; no rounding or target imputation.",
    "categorical_parsing": "Trim and collapse whitespace, casefold model labels, map known fuel/transmission labels; preserve other labels and missing values.",
    "year_bounds_inclusive": [MIN_VALID_YEAR, MAX_VALID_YEAR],
    "year_bounds_rationale": "1886 is a conventional earliest motor-car year; 2026 is the fixed development calendar year. Future 2060 is implausible; older plausible years are not excluded solely for rarity.",
    "historical_review_year_inclusive": HISTORICAL_REVIEW_YEAR,
    "exclude": ["invalid or missing price", "nonpositive price", "nonmissing invalid or out-of-range year", "negative mileage"],
    "invalid_predictors": "Other nonnumeric/nonfinite predictors, negative engine size/tax, and nonpositive mpg become missing; training-only imputation occurs later.",
    "zero_policy": "Retain zero mileage, tax and reported engine size. Flag zero engine size as ambiguous, not verified physical capacity.",
    "outlier_policy": "No price, upper mileage, or upper mpg trimming. Preserve plausible extreme records.",
    "duplicate_policy": "Keep the first exact canonical predictor-plus-price record in stable source order. Matching profiles do not prove vehicle identity.",
    "group_policy": "SHA256 of ordered canonical predictor values, with missing represented as JSON null; price and source identifiers excluded.",
    "alternative_policy": "Audit each alternative independently on its common complete fields with the corresponding manufacturer source. Do not repair ambiguous secondary fields, merge alternatives or claim vehicle identity.",
}

FIELD_DEFINITIONS = [
    ("manufacturer", "Manufacturer", "category", "Derived from primary source filename", "predictor"),
    ("model", "Model label", "category", "Source model, normalized; manufacturer qualifies the model", "predictor"),
    ("year", "Reported model/registration year", "calendar year", "Source year; not a listing timestamp; exact registration convention unverified", "predictor"),
    ("mileage", "Reported odometer reading", "miles", "Source mileage", "predictor"),
    ("transmission", "Transmission category", "category", "Source transmission", "predictor"),
    ("fuelType", "Fuel category", "category", "Source fuelType", "predictor"),
    ("engineSize", "Reported engine capacity", "litres", "Source engineSize; zero values are ambiguous", "predictor"),
    ("mpg", "Reported fuel efficiency", "mpg", "Source mpg; measurement/test cycle not documented here", "predictor"),
    ("tax", "Reported annual road tax", "GBP", "Source tax or Hyundai tax(GBP symbol); tax regime details unverified", "predictor"),
    ("price", "Recorded asking price, not transaction price", "GBP", "Source price", "target"),
    ("listing_id", "Stable source record identifier", "identifier", "Source filename and 1-based data record number; not a VIN", "metadata"),
    ("group_id", "Canonical predictor profile identifier", "identifier", "SHA256; not a vehicle identity", "metadata"),
    ("model_qualified", "Manufacturer-qualified canonical model", "category", "Derived from manufacturer and model", "derived predictor"),
]


def missing_mask(series):
    """Recognize explicit missing tokens without treating zero as missing."""
    return series.isna() | series.astype("string").str.strip().str.casefold().isin(MISSING_TOKENS)


def parse_numeric(series):
    """Return numeric values and disjoint missing/invalid diagnostic masks."""
    missing = missing_mask(series)
    parsed = pd.to_numeric(series.astype("string").str.strip().mask(missing), errors="coerce").astype(float)
    nonnumeric = ~missing & parsed.isna()
    nonfinite = parsed.notna() & ~np.isfinite(parsed)
    return parsed.mask(nonfinite), missing, nonnumeric, nonfinite


def normalize_category(series, column):
    """Normalize spelling and whitespace while retaining unknown categories."""
    normalized = (series.astype("string").str.strip()
                  .str.replace(r"\s+", " ", regex=True).str.casefold())
    normalized = normalized.mask(missing_mask(series))
    if column in CATEGORY_LABELS:
        normalized = normalized.map(lambda x: CATEGORY_LABELS[column].get(x, x), na_action="ignore").astype("string")
    return normalized


def read_source(path: Path, manufacturer: str, primary: bool) -> pd.DataFrame:
    """Read original text and preserve stable record positions and schema."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = next(reader)
        if len(header) != len(set(header)):
            raise ValueError(f"Duplicate source column names: {path.name}")
        records = []
        positions = []
        for position, row in enumerate(reader, start=1):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Malformed record: {path.name}:{position}")
            positions.append(position)
            records.append(row)
    frame = pd.DataFrame(records, columns=header, dtype="string")
    if primary and set(frame.rename(columns=HEADER_ALIASES).columns) != set(SOURCE_COLUMNS):
        raise ValueError(f"Unexpected primary schema: {path.name}")
    frame.attrs["original_columns"] = list(header)
    frame["manufacturer"] = manufacturer
    frame["source_file"] = path.name
    frame["source_row"] = positions
    frame["listing_id"] = [f"{path.name}:{number:06d}" for number in positions]
    return frame


def audit_record(source, manufacturer, role, field, metric, count, denominator, detail=""):
    return dict(source_file=source, manufacturer=manufacturer, role=role, field=field,
                metric=metric, count=int(count), denominator=int(denominator), detail=detail)


def canonicalize(raw: pd.DataFrame, primary: bool = True):
    """Keep original field values and construct audited canonical values."""
    source = raw["source_file"].iloc[0]
    manufacturer = raw["manufacturer"].iloc[0]
    role = "primary" if primary else "alternative"
    n = len(raw)
    audit = []
    def record(field, metric, count, detail=""):
        audit.append(audit_record(source, manufacturer, role, field, metric, count, n, detail))

    original_columns = raw.attrs.get("original_columns", [c for c in raw if c not in ("manufacturer", "source_file", "source_row", "listing_id")])
    aligned = raw.rename(columns=HEADER_ALIASES)
    if not aligned.columns.is_unique:
        raise ValueError(f"Ambiguous mapped columns: {source}")
    out = aligned[["manufacturer", "source_file", "source_row", "listing_id"]].copy()
    record("*", "source_rows", n)
    record("*", "malformed_rows", 0)
    record("*", "source_columns", len(original_columns), json.dumps(original_columns))
    record("*", "raw_duplicate_copies", raw[original_columns].duplicated().sum())
    for name in original_columns:
        record(name, "raw_missing", missing_mask(raw[name]).sum())
    for col in SOURCE_COLUMNS:
        if col not in aligned:
            if primary:
                raise ValueError(f"Missing primary column: {source}:{col}")
            record(col, "field_not_available", n)
            continue
        series = aligned[col]
        out[f"raw_{col}"] = series
        if col in NUMERIC_COLUMNS:
            parsed, missing, nonnumeric, nonfinite = parse_numeric(series)
            record(col, "nonnumeric", nonnumeric.sum())
            record(col, "nonfinite", nonfinite.sum())
            record(col, "zero", parsed.eq(0).sum())
            record(col, "negative", parsed.lt(0).sum())
            out[col] = parsed
            if col in ("engineSize", "tax"):
                out[col] = parsed.mask(parsed.lt(0))
            elif col == "mpg":
                out[col] = parsed.mask(parsed.le(0))
        else:
            out[col] = normalize_category(series, col)
            record(col, "whitespace_changes", series.ne(series.str.strip()).sum())
            record(col, "distinct_canonical_labels", out[col].nunique())
        record(col, "canonical_missing_before_exclusion", out[col].isna().sum())
    if not primary:
        return out, audit

    # Exclusion reasons are independent; a record can have multiple reasons.
    reasons = pd.Series("", index=out.index, dtype="string")
    year = out["year"]
    invalid_year = (~missing_mask(out["raw_year"])) & (
        year.isna() | year.mod(1).ne(0) | year.lt(MIN_VALID_YEAR) | year.gt(MAX_VALID_YEAR)
    )
    rules = {
        "invalid_or_missing_price": out["price"].isna(),
        "nonpositive_price": out["price"].le(0),
        "invalid_year": invalid_year,
        "negative_mileage": out["mileage"].lt(0),
    }
    for reason, mask in rules.items():
        mask = mask.fillna(False)
        record("*", reason, mask.sum())
        reasons.loc[mask] = reasons.loc[mask].map(lambda x: f"{x};{reason}" if x else reason)
    out["exclusion_reason"] = reasons
    out["engine_size_zero_flag"] = out["engineSize"].eq(0)
    out["historical_year_flag"] = year.le(HISTORICAL_REVIEW_YEAR) & ~invalid_year
    out["model_qualified"] = (out["manufacturer"].astype("string") + " | " + out["model"])
    record("engineSize", "zero_engine_size_review", out["engine_size_zero_flag"].sum())
    record("year", "historical_year_review", out["historical_year_flag"].sum())
    record("*", "invalid_rows_excluded", reasons.ne("").sum())
    return out, audit


def profile_id(values):
    """Hash an ordered predictor tuple with an explicit null representation."""
    normalized = []
    for value in values:
        if pd.isna(value):
            normalized.append(None)
        elif isinstance(value, (float, int, np.number)):
            normalized.append(0.0 if value == 0 else float(value))
        else:
            normalized.append(str(value))
    payload = json.dumps(normalized, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def clean_primary(canonical: pd.DataFrame):
    """Remove invalid rows and exact duplicate copies; retain price conflicts."""
    canonical = canonical.sort_values(["source_file", "source_row"], kind="stable").reset_index(drop=True)
    if not canonical["listing_id"].is_unique:
        raise ValueError("Source listing identifiers must be unique.")
    invalid = canonical["exclusion_reason"].ne("")
    excluded = canonical.loc[invalid].copy()
    valid = canonical.loc[~invalid].copy()
    valid["group_id"] = pd.array(
        [profile_id(row) for row in valid[list(PREDICTOR_COLUMNS)].itertuples(index=False, name=None)],
        dtype="string",
    )
    excluded["group_id"] = pd.Series(pd.NA, index=excluded.index, dtype="string")
    excluded["duplicate_of_listing_id"] = pd.Series(pd.NA, index=excluded.index, dtype="string")
    keys = ["group_id", "price"]
    duplicate = valid.duplicated(keys, keep="first")
    copies = valid.loc[duplicate].copy()
    first_id = valid.groupby(keys, sort=False)["listing_id"].transform("first")
    copies["duplicate_of_listing_id"] = first_id.loc[duplicate].astype("string")
    copies["exclusion_reason"] = "exact_canonical_duplicate"
    retained = valid.loc[~duplicate].copy()
    retained["price_conflict_flag"] = retained.groupby("group_id")["price"].transform("nunique").gt(1)
    retained["predictor_group_size"] = retained.groupby("group_id")["listing_id"].transform("size")
    if excluded.empty:
        excluded = copies.copy()
    elif not copies.empty:
        excluded = pd.concat([excluded, copies], ignore_index=True)
    excluded = excluded.sort_values(["source_file", "source_row"], kind="stable")
    return retained.reset_index(drop=True), excluded.reset_index(drop=True)


def audit_alternatives(primary_frames):
    """Measure complete-key overlap, not vehicle identity or a join for training."""
    rows = []
    audit = []
    common_keys = ["manufacturer", "model", "year", "price", "transmission", "mileage", "fuelType", "engineSize"]
    for name, manufacturer in sorted(data.ALTERNATIVE_FILES.items()):
        raw = read_source(data.RAW_DATA_DIR / name, manufacturer, primary=False)
        alt, details = canonicalize(raw, primary=False)
        audit.extend(details)
        if not set(common_keys).issubset(alt.columns):
            raise ValueError(f"Alternative lacks expected comparison fields: {name}")
        primary = primary_frames[manufacturer]
        a = alt[common_keys].dropna()
        p = primary[common_keys].dropna()
        ak = pd.MultiIndex.from_frame(a)
        pk = pd.MultiIndex.from_frame(p)
        matched = ak.isin(pk)
        distinct_a = ak.unique()
        distinct_p = pk.unique()
        rows.append({
            "source_file": name, "manufacturer": manufacturer,
            "alternative_rows": len(alt), "primary_rows": len(primary),
            "alternative_complete_key_rows": len(a), "primary_complete_key_rows": len(p),
            "alternative_incomplete_key_rows": len(alt) - len(a),
            "alternative_matching_rows": int(matched.sum()),
            "alternative_complete_unmatched_rows": int((~matched).sum()),
            "alternative_distinct_complete_keys": len(distinct_a),
            "matching_distinct_keys": int(distinct_a.isin(distinct_p).sum()),
            "matching_fraction_of_complete_rows": float(matched.mean()) if len(a) else np.nan,
            "comparison_fields": ";".join(common_keys),
            "secondary_fields_used": False,
            "included_in_main_dataset": False,
        })
    return pd.DataFrame(rows), audit


def prepare_data():
    """Acquire verified sources, then write reproducible preparation outputs."""
    manifest = data.ensure_source_data()
    frames = []
    by_manufacturer = {}
    audit = []
    for filename, manufacturer in sorted(data.MANUFACTURER_FILES.items()):
        raw = read_source(data.RAW_DATA_DIR / filename, manufacturer, primary=True)
        canonical, details = canonicalize(raw)
        frames.append(canonical)
        by_manufacturer[manufacturer] = canonical
        audit.extend(details)
    combined = pd.concat(frames, ignore_index=True)
    retained, excluded = clean_primary(combined)
    alternatives, alternative_details = audit_alternatives(by_manufacturer)
    audit.extend(alternative_details)
    for manufacturer, before in combined.groupby("manufacturer", sort=True):
        after = retained[retained["manufacturer"].eq(manufacturer)]
        removed = excluded[excluded["manufacturer"].eq(manufacturer)]
        source = before["source_file"].iloc[0]
        n = len(before)
        for metric, count in {
            "retained_rows": len(after), "excluded_rows": len(removed),
            "exact_duplicate_copies_removed": removed["exclusion_reason"].eq("exact_canonical_duplicate").sum(),
            "distinct_predictor_groups": after["group_id"].nunique(),
            "price_conflict_rows": after["price_conflict_flag"].sum(),
            "price_conflict_groups": after.loc[after["price_conflict_flag"], "group_id"].nunique(),
        }.items():
            audit.append(audit_record(source, manufacturer, "primary", "*", metric, count, n))
        for col in SOURCE_COLUMNS:
            audit.append(audit_record(source, manufacturer, "primary", col, "retained_missing", after[col].isna().sum(), len(after)))
    summary = {
        "primary_rows": len(combined), "retained_rows": len(retained), "excluded_rows": len(excluded),
        "invalid_rows_excluded": int(excluded["exclusion_reason"].ne("exact_canonical_duplicate").sum()),
        "exact_duplicate_copies_removed": int(excluded["exclusion_reason"].eq("exact_canonical_duplicate").sum()),
        "distinct_predictor_groups": retained["group_id"].nunique(),
        "price_conflict_rows": int(retained["price_conflict_flag"].sum()),
        "price_conflict_groups": retained.loc[retained["price_conflict_flag"], "group_id"].nunique(),
        "alternative_rows": int(alternatives["alternative_rows"].sum()),
    }
    assert summary["primary_rows"] == manifest["primary_row_count"]
    assert summary["alternative_rows"] == manifest["alternative_row_count"]
    assert len(retained) + len(excluded) == len(combined)
    assert not data.validate_source_files(data.RAW_DATA_DIR)
    for metric, count in summary.items():
        audit.append(audit_record("ALL", "ALL", "alternative" if metric == "alternative_rows" else "primary", "*", metric, count, summary["alternative_rows"] if metric == "alternative_rows" else len(combined)))
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    retained.to_parquet(config.PROCESSED_DATA_DIR / "listings.parquet", index=False)
    excluded.to_parquet(config.PROCESSED_DATA_DIR / "excluded_listings.parquet", index=False)
    pd.DataFrame(audit).to_csv(config.RESULTS_DIR / "data_audit.csv", index=False)
    alternatives.to_csv(config.RESULTS_DIR / "alternative_audit.csv", index=False)
    pd.DataFrame(FIELD_DEFINITIONS, columns=["field", "meaning", "unit", "provenance", "role"]).to_csv(config.RESULTS_DIR / "field_definitions.csv", index=False)
    (config.PROCESSED_DATA_DIR / "cleaning_rules.json").write_text(json.dumps(CLEANING_RULES, indent=2) + "\n", encoding="utf-8")
    print("\nCLEANING SUMMARY")
    print(json.dumps(summary, indent=2))
    print("\nEXCLUSION REASONS")
    print(excluded["exclusion_reason"].value_counts().to_string())
    print("\nRETAINED ROWS BY MANUFACTURER")
    print(retained["manufacturer"].value_counts().to_string())
    print("\nRETAINED MISSING VALUES")
    print(retained[list(SOURCE_COLUMNS)].isna().sum().to_string())
    print("\nALTERNATIVE FILE AUDIT")
    print(alternatives[["source_file", "alternative_rows", "alternative_incomplete_key_rows", "alternative_matching_rows", "alternative_complete_unmatched_rows", "matching_distinct_keys"]].to_string(index=False))
    print("\nSOURCE INTEGRITY: PASSED")
    return retained, excluded, summary


if __name__ == "__main__":
    prepare_data()
