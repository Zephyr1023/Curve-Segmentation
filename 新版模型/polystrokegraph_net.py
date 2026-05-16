"""Compatibility wrapper: this repository now uses PolyStrokeGraph-Net v2.

Importing from ``polystrokegraph_net`` is redirected to ``polystrokegraph_net_v2``
so old scripts do not accidentally instantiate the v1 model.
"""
from polystrokegraph_net_v2 import *  # noqa: F401,F403
