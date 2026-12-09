"""Prepare group partitions, feature transformations and descriptive statistics without accessing test outcomes."""

from src.splitting import prepare_splits
from src.features import prepare_features
from src.descriptive_analysis import prepare_descriptive_analysis


def main():
    prepare_splits()
    prepare_features()
    prepare_descriptive_analysis()
    print("\nData partitions, feature transformations and descriptive statistics prepared.")


if __name__ == "__main__":
    main()
