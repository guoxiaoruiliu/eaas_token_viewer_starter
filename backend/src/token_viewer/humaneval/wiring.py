"""Which controller the comparison uses: the one place to plug in your own.

The token viewer keeps its own wiring.py. This module does the same for the
comparison, so that adding the comparison changes no line of the other one.
"""

from token_viewer.humaneval.controller import ComparisonController
from token_viewer.humaneval.store_controller import StoreComparisonController


def build_comparison_controller() -> ComparisonController:
    """Return a new controller for the comparison, with its model."""
    # Importing api.py creates the controller in route tests too: construction
    # stays offline, and each command reads the store afresh.
    return StoreComparisonController()
