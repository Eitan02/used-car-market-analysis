"""Independent cleaning and source-provenance checks."""

import json

import numpy as np
import pandas as pd
import pytest

from src import config, data
from src import data_cleaning as cleaning


def synthetic_raw(rows):
    """Create raw text records with stable identifiers for isolated tests."""
    default = dict(model=" Focus ", year="2018", price="10000", transmission="Manual",
                   mileage="0", fuelType="Petrol", tax="0", mpg="50", engineSize="1.2")
    frame = pd.DataFrame([default | row for row in rows], dtype="string")
    frame.attrs["original_columns"] = list(frame.columns)
    frame["manufacturer"] = "Ford"
    frame["source_file"] = "ford.csv"
    frame["source_row"] = range(1, len(frame) + 1)
    frame["listing_id"] = [f"ford.csv:{i:06d}" for i in frame["source_row"]]
    return frame


def test_canonical_values_and_zero_policy():
    raw = synthetic_raw([{}, {"mileage": "", "engineSize": "0"},
                         {"mileage": "bad", "tax": "-1", "mpg": "inf"},
                         {"model": "  FOCUS  ", "fuelType": " petrol ", "year": ""}])
    result, _ = cleaning.canonicalize(raw)
    assert result.loc[0, "raw_model"] == " Focus "
    assert result.loc[0, "model"] == result.loc[3, "model"] == "focus"
    assert result.loc[0, "mileage"] == result.loc[0, "tax"] == 0
    assert result.loc[1, "engineSize"] == 0
    assert bool(result.loc[1, "engine_size_zero_flag"])
    assert pd.isna(result.loc[1, "mileage"])
    assert result.loc[2, ["mileage", "tax", "mpg"]].isna().all()
    assert pd.isna(result.loc[3, "year"])
    assert result["exclusion_reason"].eq("").all()


@pytest.mark.parametrize("updates,reason", [
    ({"price": ""}, "invalid_or_missing_price"),
    ({"price": "bad"}, "invalid_or_missing_price"),
    ({"price": "inf"}, "invalid_or_missing_price"),
    ({"price": "0"}, "nonpositive_price"),
    ({"price": "-1"}, "nonpositive_price"),
    ({"year": "2060"}, "invalid_year"),
    ({"year": "2018.5"}, "invalid_year"),
    ({"mileage": "-1"}, "negative_mileage"),
])
def test_invalid_rows_are_excluded(updates, reason):
    raw = synthetic_raw([updates, {}])
    canonical, _ = cleaning.canonicalize(raw)
    kept, excluded = cleaning.clean_primary(canonical)
    assert len(kept) == len(excluded) == 1
    assert reason in excluded.iloc[0]["exclusion_reason"]
    assert kept.iloc[0]["listing_id"] == "ford.csv:000002"


def test_exact_duplicates_and_price_conflicts():
    raw = synthetic_raw([{}, {"model": "FOCUS", "price": "10000.0"},
                         {"price": "12000"}, {"mileage": ""}, {"price": "999999", "year": "1970"}])
    canonical, _ = cleaning.canonicalize(raw)
    kept, excluded = cleaning.clean_primary(canonical.iloc[::-1])
    assert len(kept) == 4 and len(excluded) == 1
    assert excluded.iloc[0]["listing_id"] == "ford.csv:000002"
    assert excluded.iloc[0]["duplicate_of_listing_id"] == "ford.csv:000001"
    assert kept.loc[0, "group_id"] == kept.loc[1, "group_id"]
    assert kept.loc[0, "group_id"] != kept.loc[2, "group_id"]
    assert kept["price_conflict_flag"].tolist() == [True, True, False, False]
    assert kept.loc[3, "price"] == 999999
    assert bool(kept.loc[3, "historical_year_flag"])
    changed = canonical.copy()
    changed.loc[0, "price"] = 9999
    new_kept, _ = cleaning.clean_primary(changed)
    assert new_kept.loc[0, "group_id"] == kept.loc[0, "group_id"]


def test_hyundai_header_mapping(tmp_path):
    path = tmp_path / "hyundi.csv"
    path.write_text("model,year,price,transmission,mileage,fuelType,tax(\u00a3),mpg,engineSize\n i20,2018,9000,Manual,0,Petrol,0,50,1.2\n", encoding="utf-8")
    raw = cleaning.read_source(path, "Hyundai", primary=True)
    canonical, _ = cleaning.canonicalize(raw)
    assert canonical.loc[0, "tax"] == 0
    assert canonical.loc[0, "raw_tax"] == "0"
    assert canonical.loc[0, "source_row"] == 1
    assert canonical.loc[0, "manufacturer"] == "Hyundai"



def test_alternative_overlap(tmp_path, monkeypatch):
    primary, _ = cleaning.canonicalize(synthetic_raw([{}, {"price": "12000"}]))
    path = tmp_path / "focus.csv"
    path.write_text(
        "model,year,price,transmission,mileage,fuelType,engineSize\n"
        "FOCUS,2018,10000,Manual,0,Petrol,1.2\n"
        "focus,2018,10000,Manual,0,Petrol,1.2\n"
        "focus,2018,11000,Manual,0,Petrol,1.2\n"
        "focus,2018,12000,Manual,,Petrol,1.2\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(data, "RAW_DATA_DIR", tmp_path, raising=False)
    monkeypatch.setattr(data, "ALTERNATIVE_FILES", {"focus.csv": "Ford"}, raising=False)
    result, _ = cleaning.audit_alternatives({"Ford": primary})
    row = result.iloc[0]
    assert row["alternative_matching_rows"] == 2
    assert row["matching_distinct_keys"] == 1
    assert row["alternative_complete_unmatched_rows"] == 1
    assert row["alternative_incomplete_key_rows"] == 1
    assert not row["included_in_main_dataset"]


@pytest.fixture(scope="module")
def prepared_outputs():
    """Read real generated artifacts; run the preparation module first."""
    kept = pd.read_parquet(config.PROCESSED_DATA_DIR / "listings.parquet")
    excluded = pd.read_parquet(config.PROCESSED_DATA_DIR / "excluded_listings.parquet")
    manifest = json.loads(data.SOURCE_MANIFEST_PATH.read_text(encoding="utf-8"))
    return kept, excluded, manifest


def test_real_source_accounting_and_integrity(prepared_outputs):
    kept, excluded, manifest = prepared_outputs
    assert not data.validate_source_files(data.RAW_DATA_DIR)
    assert len(kept) + len(excluded) == manifest["primary_row_count"]
    all_rows = pd.concat([kept, excluded], ignore_index=True)
    assert all_rows["listing_id"].is_unique
    assert set(all_rows["source_file"]) == set(data.MANUFACTURER_FILES)
    counts = all_rows.groupby("source_file").size().to_dict()
    assert counts == {f["filename"]: f["row_count"] for f in manifest["files"] if f["include_in_main_dataset"]}
    assert (kept["price"].gt(0) & np.isfinite(kept["price"])).all()
    assert not kept["mileage"].lt(0).any()
    assert kept["year"].dropna().between(cleaning.MIN_VALID_YEAR, cleaning.MAX_VALID_YEAR).all()
    assert excluded["exclusion_reason"].str.len().gt(0).all()


def test_real_duplicate_and_profile_consistency(prepared_outputs):
    kept, excluded, _ = prepared_outputs
    predictors = list(cleaning.PREDICTOR_COLUMNS)
    assert not kept.duplicated(predictors + ["price"]).any()
    assert kept.groupby(predictors, dropna=False)["group_id"].nunique().eq(1).all()
    assert len(kept[predictors].drop_duplicates()) == kept["group_id"].nunique()
    expected = kept.groupby("group_id")["price"].transform("nunique").gt(1)
    assert kept["price_conflict_flag"].equals(expected)
    copies = excluded[excluded["exclusion_reason"].eq("exact_canonical_duplicate")]
    original = kept.set_index("listing_id").loc[copies["duplicate_of_listing_id"]]
    assert original["group_id"].tolist() == copies["group_id"].tolist()
    assert original["price"].tolist() == copies["price"].tolist()
    assert original["source_file"].tolist() == copies["source_file"].tolist()
    assert (original["source_row"].to_numpy() < copies["source_row"].to_numpy()).all()


def test_real_audit_accounting(prepared_outputs):
    kept, excluded, manifest = prepared_outputs
    audit = pd.read_csv(config.RESULTS_DIR / "data_audit.csv")
    totals = audit[(audit["source_file"] == "ALL") & (audit["field"] == "*")].set_index("metric")["count"]
    assert totals["retained_rows"] == len(kept)
    assert totals["excluded_rows"] == len(excluded)
    assert totals["distinct_predictor_groups"] == kept["group_id"].nunique()
    alt = pd.read_csv(config.RESULTS_DIR / "alternative_audit.csv")
    assert set(alt["source_file"]) == set(data.ALTERNATIVE_FILES)
    assert alt["alternative_rows"].sum() == manifest["alternative_row_count"]
    assert not alt["included_in_main_dataset"].any()
    assert (alt["alternative_matching_rows"] + alt["alternative_complete_unmatched_rows"] + alt["alternative_incomplete_key_rows"]).equals(alt["alternative_rows"])
    assert (alt["matching_distinct_keys"] <= alt["alternative_matching_rows"]).all()
    fields = pd.read_csv(config.RESULTS_DIR / "field_definitions.csv")
    assert set(cleaning.SOURCE_COLUMNS).issubset(fields["field"])
    assert set(cleaning.PREDICTOR_COLUMNS).issubset(fields["field"])
