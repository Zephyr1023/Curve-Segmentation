"""Compatibility wrapper for PolyStrokeGraph-Net v2 training.

Prefer running ``python train_polystrokegraph_v2.py ...``.  This wrapper keeps
old commands working while still using the v2 model, v2 targets, and v2 loss.
"""
from train_polystrokegraph_v2 import parse_args, train

if __name__ == "__main__":
    train(parse_args())
