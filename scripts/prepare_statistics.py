"""Prepare training inference and validation-selected latent structure without accessing test outcomes."""
from src.statistical_analysis import prepare_statistical_analysis
from src.latent_structure import prepare_latent_structure


def main():
    prepare_statistical_analysis()
    prepare_latent_structure()
    print('\nTraining inference and validation latent-structure preparation completed.')
    print('Final-test inference and polynomial comparison are handled by model training and frozen evaluation.')


if __name__ == '__main__':
    main()
