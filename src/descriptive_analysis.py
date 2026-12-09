"""Training descriptive statistics and fixed training/validation distribution checks."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

from src import config
from src.features import NUMERIC_PREDICTORS
from src.splitting import load_partition

NUMERIC_COLUMNS = ("price", *NUMERIC_PREDICTORS)
GROUP_COLUMNS = ("manufacturer", "fuelType", "transmission")
PRICE_QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)
PRICE_BIN_QUANTILES = tuple(np.arange(1, 10) / 10)
DESCRIPTIVE_CONFIG_PATH = config.ARTIFACTS_DIR / "descriptive_config.json"


def describe_numeric(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute observed-value summaries; sample SD uses ddof=1."""
    rows = []
    for column in NUMERIC_COLUMNS:
        values = frame[column].dropna().astype(float)
        q = values.quantile(PRICE_QUANTILES)
        rows.append({"partition": "train", "field": column, "n": len(values),
                     "missing_count": len(frame) - len(values), "mean": values.mean(),
                     "median": values.median(), "std_sample": values.std(ddof=1),
                     "min": values.min(), "max": values.max(), "iqr": q.loc[0.75] - q.loc[0.25],
                     **{f"q{int(level * 100):02d}": value for level, value in q.items()}})
    return pd.DataFrame(rows)


def describe_groups(frame: pd.DataFrame) -> pd.DataFrame:
    """Training group counts and price summaries, including missing labels."""
    rows = []
    for column in GROUP_COLUMNS:
        for label, group in frame.groupby(column, dropna=False, sort=True):
            prices = group["price"]
            rows.append({"partition": "train", "group_field": column,
                         "group_label": "__MISSING__" if pd.isna(label) else str(label),
                         "n": len(group), "mean_price": prices.mean(), "median_price": prices.median(),
                         "q25_price": prices.quantile(0.25), "q75_price": prices.quantile(0.75),
                         "min_price": prices.min(), "max_price": prices.max()})
    return pd.DataFrame(rows)


def _valid_prices(prices):
    values = np.asarray(prices, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("A nonempty vector of finite positive prices is required.")
    return values


def fit_price_bins(training_prices) -> np.ndarray:
    """Fit internal decile edges on training prices; add infinite outer bounds."""
    values = _valid_prices(training_prices)
    internal = np.unique(np.quantile(values, PRICE_BIN_QUANTILES))
    return np.r_[-np.inf, internal, np.inf]


def bin_counts(prices, edges, partition: str) -> pd.DataFrame:
    """Assign every price exactly once using left-closed, right-open intervals."""
    values = _valid_prices(prices)
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or edges[0] != -np.inf or edges[-1] != np.inf or not np.all(np.diff(edges) > 0):
        raise ValueError("Bin edges must be increasing with infinite outer bounds.")
    bins = np.searchsorted(edges[1:-1], values, side="right")
    counts = np.bincount(bins, minlength=len(edges) - 1)
    assert counts.sum() == len(values)
    return pd.DataFrame({"partition": partition, "bin_id": np.arange(len(counts)),
                         "lower_gbp": edges[:-1], "upper_gbp": edges[1:],
                         "count": counts, "proportion": counts / len(values)})


def total_variation(p, q) -> float:
    """Half the L1 distance of two probability vectors on the same bins."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if p.ndim != 1 or q.ndim != 1 or not p.size or p.shape != q.shape:
        raise ValueError("Probability vectors must have the same nonempty shape.")
    if not np.isfinite(p).all() or not np.isfinite(q).all() or (p < 0).any() or (q < 0).any() or not np.isclose(p.sum(), 1) or not np.isclose(q.sum(), 1):
        raise ValueError("Both vectors must be valid probability distributions.")
    return float(0.5 * np.abs(p - q).sum())


def composition_summary(train, validation, edges):
    """Compare manufacturer composition and each manufacturer's bin contributions."""
    rows = []
    for partition, frame in (("train", train), ("validation", validation)):
        for name, group in frame.groupby("manufacturer", sort=True):
            binned = bin_counts(group["price"], edges, partition)
            binned["manufacturer"] = name
            binned["manufacturer_rows"] = len(group)
            binned["partition_rows"] = len(frame)
            binned["manufacturer_share"] = len(group) / len(frame)
            binned["share_of_all_partition_rows"] = binned["count"] / len(frame)
            rows.append(binned)
    return pd.concat(rows, ignore_index=True)


def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_descriptive_plots(train, histogram):
    """Save training-only figures and the fixed train/validation comparison."""
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    currency = StrMethodFormatter("GBP {x:,.0f}")
    for log in (False, True):
        fig, ax = plt.subplots(figsize=(9, 4.6))
        prices = np.log10(train["price"]) if log else train["price"]
        ax.hist(prices, bins=45, color="#285e8e", edgecolor="white", linewidth=0.5)
        ax.set(title=f"Training asking-price distribution (n={len(train):,})", xlabel="log10(asking price in GBP)" if log else "Asking price (GBP)", ylabel="Listings")
        if not log:
            ax.xaxis.set_major_formatter(currency)
        save_plot(fig, "price_histogram_log.png" if log else "price_histogram.png")
    for column in GROUP_COLUMNS:
        groups = [(str(label) if not pd.isna(label) else "Missing", group["price"].to_numpy()) for label, group in train.groupby(column, dropna=False, sort=True)]
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.boxplot([values for _, values in groups], tick_labels=[f"{label}\n(n={len(values):,})" for label, values in groups], showfliers=True, flierprops={"markersize": 2, "alpha": 0.25})
        ax.tick_params(axis="x", labelrotation=25)
        ax.set(title=f"Training asking prices by {column}", ylabel="Asking price (GBP)")
        ax.yaxis.set_major_formatter(currency)
        save_plot(fig, f"price_by_{column}.png")
    for column in ("year", "mileage"):
        subset = train[[column, "price"]].dropna()
        fig, ax = plt.subplots(figsize=(9, 5))
        image = ax.hexbin(subset[column], subset["price"], gridsize=50, bins="log", mincnt=1, cmap="Blues")
        fig.colorbar(image, ax=ax, label="Listings per hexagon (log color scale)")
        ax.set(title=f"Training price vs {column} (n={len(subset):,})", xlabel="Model year" if column == "year" else "Mileage (miles)", ylabel="Asking price (GBP)")
        ax.yaxis.set_major_formatter(currency)
        if column == "mileage":
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        save_plot(fig, f"price_vs_{column}.png")
    fig, ax = plt.subplots(figsize=(11, 5))
    for offset, partition in ((-0.19, "train"), (0.19, "validation")):
        block = histogram[histogram["partition"].eq(partition)]
        ax.bar(block["bin_id"] + offset, block["proportion"], width=0.38, label=partition.title())
    first = histogram[histogram["partition"].eq("train")]
    labels = [f"<{upper:,.0f}" if np.isneginf(lower) else f">={lower:,.0f}" if np.isposinf(upper) else f"{lower:,.0f}–\n<{upper:,.0f}" for lower, upper in zip(first["lower_gbp"], first["upper_gbp"])]
    ax.set_xticks(first["bin_id"], labels, rotation=35, ha="right")
    ax.set(title="Fixed training-derived price bins", xlabel="Price band (GBP)", ylabel="Proportion of listings")
    ax.legend()
    save_plot(fig, "price_distribution_comparison.png")


def prepare_descriptive_analysis():
    """Save training descriptions and validation comparison without test prices."""
    columns = (*NUMERIC_COLUMNS, *GROUP_COLUMNS)
    train = load_partition("train", columns=columns)
    validation = load_partition("validation", columns=("price", "manufacturer"))
    edges = fit_price_bins(train["price"])
    training_bins = bin_counts(train["price"], edges, "train")
    validation_bins = bin_counts(validation["price"], edges, "validation")
    histogram = pd.concat([training_bins, validation_bins], ignore_index=True)
    p, q = training_bins["proportion"], validation_bins["proportion"]
    tv = total_variation(p, q)
    comparisons = training_bins[["bin_id", "lower_gbp", "upper_gbp", "count", "proportion"]].rename(columns={"count": "train_count", "proportion": "train_proportion"})
    comparisons["validation_count"] = validation_bins["count"]
    comparisons["validation_proportion"] = q
    comparisons["validation_minus_train"] = q - p
    comparisons["absolute_difference"] = (q - p).abs()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    describe_numeric(train).to_csv(config.RESULTS_DIR / "descriptive_statistics.csv", index=False)
    describe_groups(train).to_csv(config.RESULTS_DIR / "price_group_summary.csv", index=False)
    histogram.to_csv(config.RESULTS_DIR / "price_bin_counts.csv", index=False)
    comparisons.to_csv(config.RESULTS_DIR / "price_bin_comparison.csv", index=False)
    composition_summary(train, validation, edges).to_csv(config.RESULTS_DIR / "price_bin_manufacturer_composition.csv", index=False)
    pd.DataFrame([{"partition_a": "train", "partition_b": "validation", "n_train": len(train), "n_validation": len(validation), "n_bins": len(edges)-1, "total_variation": tv}]).to_csv(config.RESULTS_DIR / "total_variation.csv", index=False)
    settings = {"price_bin_quantiles": list(PRICE_BIN_QUANTILES), "price_bin_edges_gbp": ["-inf", *edges[1:-1].tolist(), "+inf"],
                "bin_rule": "Left-closed and right-open; unique internal training quantiles and infinite outer bounds.",
                "summary_quantiles": list(PRICE_QUANTILES), "fit_partition": "train", "comparison_partition": "validation",
                "test_price_distribution": "Deferred until the final-test evaluation; reuse these frozen edges.",
                "std_ddof": 1, "total_variation": tv}
    DESCRIPTIVE_CONFIG_PATH.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_descriptive_plots(train, histogram)
    print("\nDESCRIPTIVE SUMMARY")
    print(describe_numeric(train).round(3).to_string(index=False))
    print("\nTRAINING VS VALIDATION PRICE BINS")
    print(comparisons.round(6).to_string(index=False))
    print(f"Total variation: {tv:.8f}")
    print("Test prices were not requested.")
    return settings


def append_test_price_bins(test_prices):
    """Use frozen edges at final evaluation; never refit bins on test prices."""
    settings = json.loads(DESCRIPTIVE_CONFIG_PATH.read_text(encoding="utf-8"))
    edges = np.array([float(value) for value in settings["price_bin_edges_gbp"]])
    path = config.RESULTS_DIR / "price_bin_counts.csv"
    prior = pd.read_csv(path)
    prior = prior[prior["partition"].ne("test")]
    final = pd.concat([prior, bin_counts(test_prices, edges, "test")], ignore_index=True)
    final.to_csv(path, index=False)
    return final


if __name__ == "__main__":
    prepare_descriptive_analysis()
