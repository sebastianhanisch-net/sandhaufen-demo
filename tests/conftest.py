"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def mini():
    """Handbeispiel A: 3×3, Mitte 3, Ecken 3, Kanten 3, dazu ein Korn in der Mitte (Handrechnung in tests/test_kern.py)."""
    return np.full((3, 3), 3, dtype=np.int16)
