"""Numerical and integration checks for data partitioning, feature transformations and descriptive statistics."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config, splitting, features, descriptive_analysis as descriptive


def synthetic_listings():
    return pd.DataFrame({
        "listing_id": ["a1", "a2", "a3", "a4", "a5", "a6", "b1", "b2", "b3", "b4", "b5"],
        "group_id": ["g1", "g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8", "g9", "g10"],
        "manufacturer": ["A"]*6 + ["B"]*5,
        "price": np.arange(11) + 1,
    })


def training_inputs():
    return pd.DataFrame({"manufacturer": ["A", "A", "B", "B"], "model": ["x", "x", "x", "y"],
                         "year": [2016., 2018., 2020., 2019.], "mileage": [0., 100., np.nan, 300.],
                         "transmission": ["Manual", "Automatic", "Manual", None],
                         "fuelType": ["Petrol", "Diesel", "Petrol", "Hybrid"],
                         "engineSize": [1., 2., 1., 2.], "mpg": [40., 40., 40., 40.], "tax": [0., 10., 20., 30.],
                         "price": [10., 20., 30., 40.], "listing_id": ["1", "2", "3", "4"]})


def test_split_reproducibility_and_target_independence():
    source = synthetic_listings()
    first = splitting.assign_splits(source)
    changed = source.sample(frac=1, random_state=1).assign(price=-100000)
    pd.testing.assert_frame_equal(first, splitting.assign_splits(changed))
    splitting.validate_splits(source, first)
    assert first.groupby("group_id")["partition"].nunique().eq(1).all()
    assert set(first["partition"]) == set(splitting.PARTITIONS)


def test_split_rejects_incomplete_and_crossing():
    source = synthetic_listings()
    splits = splitting.assign_splits(source)
    with pytest.raises(ValueError, match="exhaustive"):
        splitting.validate_splits(source, splits.iloc[1:])
    changed = splits.copy()
    current = changed.loc[changed["listing_id"].eq("a1"), "partition"].iloc[0]
    changed.loc[changed["listing_id"].eq("a2"), "partition"] = next(p for p in splitting.PARTITIONS if p != current)
    with pytest.raises(ValueError, match="crosses"):
        splitting.validate_splits(source, changed)


def test_split_summary_counts():
    counts = splitting.split_summary(splitting.assign_splits(synthetic_listings()))
    for _, block in counts.groupby("manufacturer"):
        assert block["row_share"].sum() == pytest.approx(1)
        assert block["group_share"].sum() == pytest.approx(1)
        assert block["row_deviation_pp"].sum() == pytest.approx(0)


def test_input_allowlist_and_target_independence():
    train = training_inputs()
    transformer = features.VehiclePreprocessor().fit(train)
    altered = train.assign(price=999999, listing_id="changed", source_row=999)
    assert tuple(features.extract_inputs(train).columns) == features.RAW_PREDICTORS
    np.testing.assert_array_equal(transformer.transform(train), transformer.transform(altered))
    with pytest.raises(ValueError):
        features.extract_inputs(train, ("price",))


def test_medians_scales_missing_zero_and_constant():
    train = training_inputs()
    transformer = features.VehiclePreprocessor().fit(train)
    names = transformer.get_feature_names_out().tolist()
    encoded = transformer.transform(train)
    assert transformer.metadata()["medians"]["mileage"] == 100
    assert transformer.metadata()["scales"]["mpg"] == 1
    assert transformer.reference_year_ == 2020
    assert encoded[0, names.index("mileage__missing")] == 0
    assert encoded[2, names.index("mileage__missing")] == 1
    assert encoded[2, names.index("mileage")] == pytest.approx(encoded[1, names.index("mileage")])
    assert np.all(encoded[:, names.index("mpg")] == 0)


def test_categories_and_polynomial():
    train = training_inputs()
    common = features.VehiclePreprocessor().fit(train)
    polynomial = features.VehiclePreprocessor(polynomial=True).fit(train)
    assert len(polynomial.get_feature_names_out()) == len(common.get_feature_names_out()) + 3
    assert set(polynomial.get_feature_names_out()) - set(common.get_feature_names_out()) == {"year_scaled_squared", "mileage_scaled_squared", "year_scaled_x_mileage_scaled"}
    assert "A | x" in common.categories_["model_qualified"] and "B | x" in common.categories_["model_qualified"]
    held = train.iloc[[0]].assign(transmission="Unseen", fuelType=None)
    values = dict(zip(common.get_feature_names_out(), common.transform(held)[0]))
    assert all(value == 0 for name, value in values.items() if name.startswith("transmission_"))
    assert values["fuelType_" + features.MISSING_CATEGORY] == 1
    assert "Unseen" in common.describe_listing(held).loc[lambda x: x["field"].eq("transmission"), "encoding_note"].iloc[0]


def test_held_out_changes_do_not_refit_or_change_metadata():
    train = training_inputs()
    transformer = features.VehiclePreprocessor(polynomial=True).fit(train)
    before = transformer.metadata()
    original = transformer.transform(train)
    transformer.transform(train.assign(year=2050, mileage=1000000, model="unseen", price=9999))
    assert before == transformer.metadata()
    np.testing.assert_array_equal(original, transformer.transform(train))


def test_ablation_and_persistence(tmp_path):
    train = training_inputs()
    chosen = tuple(c for c in features.RAW_PREDICTORS if c != "mileage")
    transformer = features.VehiclePreprocessor(raw_features=chosen).fit(train)
    assert not any("mileage" in name for name in transformer.get_feature_names_out())
    path = tmp_path / "preprocessor.joblib"
    joblib.dump(transformer, path)
    np.testing.assert_array_equal(transformer.transform(train), joblib.load(path).transform(train))


def test_total_variation_known_example():
    assert descriptive.total_variation([.5, .3, .2], [.2, .4, .4]) == pytest.approx(.30)
    with pytest.raises(ValueError):
        descriptive.total_variation([.5, .3], [.4, .6])


def test_frozen_bins_and_inclusive_boundaries():
    edges = descriptive.fit_price_bins([10, 10, 20, 30, 30])
    assert np.all(np.diff(edges) > 0)
    counts = descriptive.bin_counts([1, 10, 20, 30, 999999], edges, "validation")
    assert counts["count"].sum() == 5
    assert counts["proportion"].sum() == pytest.approx(1)
    boundary = descriptive.bin_counts([9, 10, 19, 20], [-np.inf, 10, 20, np.inf], "train")
    assert boundary["count"].tolist() == [1, 2, 1]
    assert len(descriptive.fit_price_bins([10]*100)) == 3


def test_real_saved_splits():
    source = pd.read_parquet(splitting.LISTINGS_PATH, columns=splitting.ID_COLUMNS)
    saved = splitting.load_splits()
    splitting.validate_splits(source, saved)
    pd.testing.assert_frame_equal(saved, splitting.assign_splits(source), check_dtype=False)
    assert saved["manufacturer"].nunique() == 9
    assert saved.groupby("manufacturer")["partition"].nunique().eq(3).all()
    for partition, block in saved.groupby("partition"):
        assert abs(len(block)/len(saved) - dict(zip(splitting.PARTITIONS, splitting.RATIOS))[partition]) < .01
    counts = pd.read_csv(splitting.SPLIT_COUNTS_PATH)
    pd.testing.assert_frame_equal(counts, splitting.split_summary(saved), check_dtype=False)


def test_real_partition_read_and_saved_preprocessors():
    train = splitting.load_partition("train", columns=features.RAW_PREDICTORS)
    validation = splitting.load_partition("validation", columns=features.RAW_PREDICTORS)
    assert "price" not in train and "price" not in validation
    assert set(train["listing_id"]).isdisjoint(validation["listing_id"])
    metadata = json.loads(features.FEATURE_CONFIG_PATH.read_text(encoding="utf-8"))
    for key, path, poly in (("common", features.PREPROCESSOR_PATH, False), ("polynomial", features.POLYNOMIAL_PREPROCESSOR_PATH, True)):
        fitted = joblib.load(path)
        independently_fitted = features.VehiclePreprocessor(polynomial=poly).fit(train)
        assert metadata[key] == fitted.metadata() == independently_fitted.metadata()
        before = fitted.metadata()
        np.testing.assert_allclose(fitted.transform(validation.iloc[:30]), independently_fitted.transform(validation.iloc[:30]), rtol=0, atol=0)
        fitted.transform(validation.iloc[:30].assign(year=9999, price=-1, fuelType="unseen"))
        assert fitted.metadata() == before


def test_real_descriptive_artifact_accounting():
    settings = json.loads(descriptive.DESCRIPTIVE_CONFIG_PATH.read_text(encoding="utf-8"))
    edges = np.array([float(value) for value in settings["price_bin_edges_gbp"]])
    train = splitting.load_partition("train", columns=descriptive.NUMERIC_COLUMNS + descriptive.GROUP_COLUMNS)
    validation = splitting.load_partition("validation", columns=("price", "manufacturer"))
    np.testing.assert_array_equal(edges, descriptive.fit_price_bins(train["price"]))
    expected = pd.concat([descriptive.bin_counts(train["price"], edges, "train"), descriptive.bin_counts(validation["price"], edges, "validation")], ignore_index=True)
    saved = pd.read_csv(config.RESULTS_DIR / "price_bin_counts.csv")
    pd.testing.assert_frame_equal(saved[saved["partition"].ne("test")].reset_index(drop=True), expected, check_dtype=False)
    score = pd.read_csv(config.RESULTS_DIR / "total_variation.csv").iloc[0]
    assert score["total_variation"] == pytest.approx(descriptive.total_variation(expected[expected["partition"].eq("train")]["proportion"], expected[expected["partition"].eq("validation")]["proportion"]))
    numeric = pd.read_csv(config.RESULTS_DIR / "descriptive_statistics.csv")
    pd.testing.assert_frame_equal(numeric, descriptive.describe_numeric(train), check_dtype=False)
    composition = pd.read_csv(config.RESULTS_DIR / "price_bin_manufacturer_composition.csv")
    for partition, block in composition.groupby("partition"):
        assert block["share_of_all_partition_rows"].sum() == pytest.approx(1)
        assert block["count"].sum() == len(train if partition == "train" else validation)
