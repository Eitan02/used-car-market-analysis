"""Training-only feature transformations shared by the regression experiments."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src import config
from src.splitting import load_partition

RAW_PREDICTORS = ("manufacturer", "model", "year", "mileage", "transmission", "fuelType", "engineSize", "mpg", "tax")
NUMERIC_PREDICTORS = ("year", "mileage", "engineSize", "mpg", "tax")
CATEGORY_PREDICTORS = ("manufacturer", "model", "transmission", "fuelType")
MISSING_CATEGORY = "__MISSING__"
FEATURE_CONFIG_PATH = config.ARTIFACTS_DIR / "feature_config.json"
PREPROCESSOR_PATH = config.MODELS_DIR / "preprocessor.joblib"
POLYNOMIAL_PREPROCESSOR_PATH = config.MODELS_DIR / "polynomial_preprocessor.joblib"


def extract_inputs(records: pd.DataFrame, raw_features=RAW_PREDICTORS) -> pd.DataFrame:
    """Explicit allowlist; target, identifiers and metadata are never returned."""
    features = tuple(raw_features)
    if not features or len(set(features)) != len(features) or not set(features).issubset(RAW_PREDICTORS):
        raise ValueError("Invalid raw feature subset.")
    if "model" in features and "manufacturer" not in features:
        raise ValueError("Manufacturer is required to qualify model labels.")
    return records[list(features)].copy()


class VehiclePreprocessor(BaseEstimator, TransformerMixin):
    """Fit medians, scales, reference-coded categories and optional degree-two terms.

    All numerical predictors have explicit missing indicators, even when training
    has no missing values. Zero is not missing. Constant scales are one. A wholly
    missing training predictor uses zero as a documented fallback, not a median.
    Unknown categorical values encode to all zeros, as does the reference level;
    missing has its own named level even if absent during training.
    """

    def __init__(self, raw_features=RAW_PREDICTORS, polynomial=False, scale_numeric=True):
        self.raw_features = raw_features
        self.polynomial = polynomial
        self.scale_numeric = scale_numeric

    def _numeric(self, inputs):
        return inputs[list(self.numeric_columns_)].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float, na_value=np.nan)

    def _categories(self, inputs):
        result = pd.DataFrame(index=inputs.index)
        for name in self.category_columns_:
            if name == "model_qualified":
                values = inputs["manufacturer"].astype("string") + " | " + inputs["model"].astype("string")
            else:
                values = inputs[name].astype("string")
            if values.eq(MISSING_CATEGORY).fillna(False).any():
                raise ValueError("Reserved missing category occurs in source values.")
            result[name] = values.fillna(MISSING_CATEGORY).astype(str)
        return result

    @staticmethod
    def _polynomial_terms(year, mileage):
        return np.column_stack((year ** 2, mileage ** 2, year * mileage))

    def fit(self, X, y=None):
        inputs = extract_inputs(X, self.raw_features)
        if inputs.empty:
            raise ValueError("Cannot fit preprocessing on empty training data.")
        self.numeric_columns_ = tuple(c for c in NUMERIC_PREDICTORS if c in self.raw_features)
        self.category_columns_ = tuple("model_qualified" if c == "model" else c for c in CATEGORY_PREDICTORS if c in self.raw_features)
        numeric = self._numeric(inputs)
        if np.isinf(numeric).any():
            raise ValueError("Nonfinite canonical numerical input.")
        self.all_missing_ = np.isnan(numeric).all(axis=0)
        self.medians_ = np.array([np.median(col[~np.isnan(col)]) if np.any(~np.isnan(col)) else 0.0 for col in numeric.T])
        filled = np.where(np.isnan(numeric), self.medians_, numeric)
        self.scaler_ = StandardScaler().fit(filled) if self.numeric_columns_ else None
        self.reference_year_ = None
        if "year" in self.numeric_columns_:
            years = numeric[:, self.numeric_columns_.index("year")]
            valid_years = years[np.isfinite(years)]
            self.reference_year_ = float(valid_years.max()) if len(valid_years) else None
        self.encoder_ = None
        self.reference_categories_ = {}
        self.categories_ = {}
        if self.category_columns_:
            categories = self._categories(inputs)
            levels = []
            for name in self.category_columns_:
                observed = sorted(set(categories[name]) - {MISSING_CATEGORY})
                # A missing-only field still keeps a dedicated indicator.
                reference = observed[0] if observed else "__NO_OBSERVED_REFERENCE__"
                ordered = [reference] + [v for v in observed if v != reference] + [MISSING_CATEGORY]
                levels.append(ordered)
                self.reference_categories_[name] = reference
                self.categories_[name] = ordered
            self.encoder_ = OneHotEncoder(categories=levels, drop="first", handle_unknown="ignore", sparse_output=False, dtype=np.float64)
            self.encoder_.fit(categories)
        self.polynomial_scaler_ = None
        if self.polynomial:
            if not self.scale_numeric or not {"year", "mileage"}.issubset(self.numeric_columns_):
                raise ValueError("Polynomial preprocessing requires standardized year and mileage.")
            standardized = self.scaler_.transform(filled)
            terms = self._polynomial_terms(standardized[:, self.numeric_columns_.index("year")], standardized[:, self.numeric_columns_.index("mileage")])
            self.polynomial_scaler_ = StandardScaler().fit(terms)
        names = [*self.numeric_columns_, *[f"{c}__missing" for c in self.numeric_columns_]]
        if self.polynomial:
            names.extend(["year_scaled_squared", "mileage_scaled_squared", "year_scaled_x_mileage_scaled"])
        if self.encoder_ is not None:
            names.extend(self.encoder_.get_feature_names_out(self.category_columns_).tolist())
        self.feature_names_out_ = np.array(names, dtype=object)
        self.n_training_rows_ = len(inputs)
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_out_")
        inputs = extract_inputs(X, self.raw_features)
        numeric = self._numeric(inputs)
        if np.isinf(numeric).any():
            raise ValueError("Nonfinite canonical numerical input.")
        missing = np.isnan(numeric)
        filled = np.where(missing, self.medians_, numeric)
        standardized = self.scaler_.transform(filled) if self.scaler_ is not None and self.scale_numeric else filled
        blocks = [standardized, missing.astype(float)]
        if self.polynomial:
            terms = self._polynomial_terms(standardized[:, self.numeric_columns_.index("year")], standardized[:, self.numeric_columns_.index("mileage")])
            blocks.append(self.polynomial_scaler_.transform(terms))
        if self.encoder_ is not None:
            categories = self._categories(inputs)
            # Explicitly replace unknown values with the reference to avoid warnings.
            for name in self.category_columns_:
                categories[name] = categories[name].where(categories[name].isin(self.categories_[name]), self.reference_categories_[name])
            blocks.append(self.encoder_.transform(categories))
        return np.ascontiguousarray(np.column_stack(blocks), dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_out_")
        return self.feature_names_out_.copy()

    def metadata(self):
        """Serializable transformation details used in the report and final config."""
        check_is_fitted(self, "feature_names_out_")
        return {"raw_features": list(self.raw_features), "feature_names": self.feature_names_out_.tolist(),
                "fit_partition": "train (or training-only subsample)", "training_rows": self.n_training_rows_,
                "numerical_columns": list(self.numeric_columns_), "medians": dict(zip(self.numeric_columns_, self.medians_.tolist())),
                "means": dict(zip(self.numeric_columns_, self.scaler_.mean_.tolist())) if self.scaler_ else {},
                "scales": dict(zip(self.numeric_columns_, self.scaler_.scale_.tolist())) if self.scaler_ else {},
                "constant_numeric": [name for name, variance in zip(self.numeric_columns_, self.scaler_.var_) if variance == 0] if self.scaler_ else [],
                "all_missing_numeric_fallback_zero": [name for name, flag in zip(self.numeric_columns_, self.all_missing_) if flag],
                "scale_numeric": self.scale_numeric, "reference_year": self.reference_year_,
                "categories": self.categories_, "reference_categories": self.reference_categories_,
                "missing_category": MISSING_CATEGORY, "unknown_category_policy": "All zeros; indistinguishable from the reference in the encoded representation, separately flagged in provenance.",
                "polynomial": self.polynomial,
                "polynomial_means": self.polynomial_scaler_.mean_.tolist() if self.polynomial else [],
                "polynomial_scales": self.polynomial_scaler_.scale_.tolist() if self.polynomial else []}

    def describe_listing(self, listing: pd.DataFrame) -> pd.DataFrame:
        """Return per-input provenance, including actual transformed values."""
        if len(listing) != 1:
            raise ValueError("Exactly one listing is required.")
        inputs = extract_inputs(listing, self.raw_features)
        row = listing.iloc[0]
        encoded = dict(zip(self.get_feature_names_out(), self.transform(inputs)[0]))
        categories = self._categories(inputs)
        rows = []
        for name in self.raw_features:
            canonical = row[name]
            item = {"field": name, "source_file": row.get("source_file"), "source_row": row.get("source_row"),
                    "raw_value": row.get(f"raw_{name}", canonical), "canonical_value": canonical,
                    "missing": bool(pd.isna(canonical)), "imputed_value": None, "transformed_value": None,
                    "encoding_note": ""}
            if name in self.numeric_columns_:
                item["imputed_value"] = float(self.medians_[self.numeric_columns_.index(name)]) if pd.isna(canonical) else float(canonical)
                item["transformed_value"] = float(encoded[name])
                item["encoding_note"] = f"Missing indicator: {int(encoded[name + '__missing'])}"
            else:
                key = "model_qualified" if name == "model" else name
                value = categories[key].iloc[0]
                reference = self.reference_categories_[key]
                if value not in self.categories_[key]:
                    note = "Unseen category; all zeros"
                elif value == reference:
                    note = "Reference category; all zeros"
                else:
                    note = f"Active indicator: {key}_{value}"
                item["encoding_note"] = note
            rows.append(item)
        if self.polynomial:
            for name in ("year_scaled_squared", "mileage_scaled_squared", "year_scaled_x_mileage_scaled"):
                rows.append({"field": name, "transformed_value": float(encoded[name]), "encoding_note": "Training-standardized derived term"})
        return pd.DataFrame(rows)


def prepare_features():
    training = load_partition("train", columns=RAW_PREDICTORS)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    common = VehiclePreprocessor().fit(training)
    polynomial = VehiclePreprocessor(polynomial=True).fit(training)
    joblib.dump(common, PREPROCESSOR_PATH)
    joblib.dump(polynomial, POLYNOMIAL_PREPROCESSOR_PATH)
    # Verify persistence on training inputs, never on test outcomes.
    for transformer, path in ((common, PREPROCESSOR_PATH), (polynomial, POLYNOMIAL_PREPROCESSOR_PATH)):
        np.testing.assert_allclose(transformer.transform(training.iloc[:20]), joblib.load(path).transform(training.iloc[:20]), rtol=0, atol=0)
    metadata = {"common": common.metadata(), "polynomial": polynomial.metadata(),
                "relative_age_definition": "Maximum valid training year minus recorded model year; not age at listing."}
    FEATURE_CONFIG_PATH.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("\nFEATURE SUMMARY")
    print("Training rows:", len(training))
    print("Common encoded features:", len(common.get_feature_names_out()))
    print("Polynomial encoded features:", len(polynomial.get_feature_names_out()))
    print("Reference year:", common.reference_year_)
    print("Training medians:", metadata["common"]["medians"])
    print("Reference categories:", common.reference_categories_)
    print("Preprocessor reload checks passed.")
    return common, polynomial


if __name__ == "__main__":
    from src.features import prepare_features as run_features
    run_features()
