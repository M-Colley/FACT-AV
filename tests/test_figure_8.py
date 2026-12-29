"""The individual fits of Figure 8 must hold in 64-bit precision.

In 32-bit precision, PySR can fit rounding errors of terms such as ``sin(x^4)``.
The reported loss is then low, but the exported equation does not reproduce it.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sympy

from main_personalized_pysr_trust_calibration import FIGURE_8_SESSIONS

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURE_8 = REPO_ROOT / "results" / "PySR" / "figure_8"


@pytest.fixture(scope="module")
def ratings():
    return pd.read_excel(REPO_ROOT / "data" / "all_combined_prepared.xlsx")


@pytest.mark.parametrize("session", FIGURE_8_SESSIONS)
def test_equation_reproduces_its_reported_loss(session, ratings):
    stem = f"{session}_all_combined_prepared"
    text = (FIGURE_8 / f"model_info_{stem}.txt").read_text(encoding="utf-8")
    assert (FIGURE_8 / f"relationship_pysr_{stem}.png").exists()
    assert "precision: 64" in text and "reproducible: yes" in text

    rows = ratings[ratings["ProlificID"] == session]
    assert len(rows) == 20
    equation = sympy.sympify(re.search(r"^SYMPY\s*\n(.+)$", text, re.M).group(1))
    predict = sympy.lambdify(sympy.Symbol("x0"), equation, "numpy")
    loss = np.mean((rows["trust"] - predict(rows["mIoU"].to_numpy(dtype=float))) ** 2)

    reported = [float(v) for v in re.findall(r"& \$\d+\$ & \$([\d.]+)\$ &", text)]
    assert reported, "No losses found in the LaTeX table"
    assert min(abs(loss - value) / value for value in reported) < 0.01
