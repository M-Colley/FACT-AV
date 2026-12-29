"""The network table of the segmentation code must match the mIoU levels in the data."""

import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_network_table_matches_the_miou_levels_in_the_data():
    text = (REPO_ROOT / "segmentation" / "README.md").read_text(encoding="utf-8")
    listed = sorted(float(v) for v in re.findall(r"^\|[^|]+\|\s*(\d\d\.\d+)\s*\|", text, re.M))
    data = pd.read_excel(REPO_ROOT / "data" / "all_combined_prepared.xlsx", usecols=["mIoU"])
    assert listed == sorted(data["mIoU"].unique())
