"""Run final-test evaluation and error analysis after model selection is frozen."""
from src.final_evaluation import evaluate_frozen_models

if __name__ == '__main__':
    evaluate_frozen_models()
