"""Run all model families and controlled experiments; freeze before final test."""
from src.train_evaluate import train_and_freeze, verify_freeze

if __name__ == '__main__':
    train_and_freeze()
    verify_freeze()
    print('Freeze integrity verified.')
