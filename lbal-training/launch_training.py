"""Lightweight Windows spawn entry point; CPU workers need not import PyTorch."""
import os

if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    from train import main
    main()
