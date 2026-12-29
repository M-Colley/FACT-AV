import re
import subprocess
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# name: (rows, trials per session, required columns)
DATA_FILES = {
    "all_combined_prepared.xlsx": (
        2600,
        20,
        {"mIoU", "Trust1", "SCENARIO", "INTRODUCTION", "ProlificID", "HumanID"},
    ),
    "all_combined_prepared_removed_REI.xlsx": (
        2310,
        None,  # the REI filter removes single trials
        {"mIoU", "Trust1", "SCENARIO", "INTRODUCTION", "ProlificID", "HumanID"},
    ),
    "all_combined_prepared_with_demographics.xlsx": (
        2600,
        20,
        {"mIoU", "Trust1", "SCENARIO", "INTRODUCTION", "Age", "Gender", "ProlificID", "HumanID"},
    ),
    "all_combined_prepared_with_demographics_with_baseline.xlsx": (
        2730,
        21,
        {"mIoU", "Trust1", "SCENARIO", "INTRODUCTION", "Age", "Gender", "ProlificID", "HumanID"},
    ),
}

# A Prolific ID has exactly 24 hexadecimal characters. Longer hashes (MD5, SHA) do not match.
PROLIFIC_ID = re.compile(r"(?<![0-9a-f])[0-9a-f]{24}(?![0-9a-f])|@email\.prolific\.co")
TEXT_SUFFIXES = {".csv", ".json", ".md", ".py", ".R", ".toml", ".txt", ".yml"}


@pytest.mark.parametrize("name", sorted(DATA_FILES))
def test_data_file_is_complete_and_uses_neutral_ids(name):
    expected_rows, trials_per_session, required_columns = DATA_FILES[name]
    df = pd.read_excel(REPO_ROOT / "data" / name)

    assert len(df) == expected_rows
    missing_columns = required_columns - set(df.columns)
    assert not missing_columns, f"missing columns: {sorted(missing_columns)}"
    assert df["ProlificID"].nunique() == 130, "expected 130 sessions"
    assert df["HumanID"].nunique() == 118, "expected 118 unique participants"
    if trials_per_session is not None:
        assert (df.groupby("ProlificID").size() == trials_per_session).all()

    assert df["HumanID"].str.fullmatch(r"participant_\d{3}").all()
    assert (df["ProlificID"].str.removesuffix("_a") == df["HumanID"]).all()


def test_repository_contains_no_prolific_ids():
    """Covers tracked file names and the content of tracked text files."""
    listing = subprocess.run(["git", "ls-files", "-z"], cwd=REPO_ROOT, capture_output=True)
    if listing.returncode != 0:
        pytest.skip("not a git checkout")

    hits = []
    for name in listing.stdout.decode("utf-8").split("\0"):
        path = REPO_ROOT / name
        if PROLIFIC_ID.search(name):
            hits.append(name)
        elif path.suffix in TEXT_SUFFIXES and path.is_file():
            if PROLIFIC_ID.search(path.read_text(encoding="utf-8", errors="ignore")):
                hits.append(name)
    assert not hits, f"{len(hits)} files contain Prolific IDs, e.g. {hits[:3]}"
