"""The Random Forest behind Figure 6 must reproduce the published scores."""

import json

import pytest
import sklearn

from rf_importance import FEATURE_LABELS, ML_RESULTS_DIR, fit_random_forest, load_features

PUBLISHED = json.loads((ML_RESULTS_DIR / "ml_pysr_results.json").read_text(encoding="utf-8"))
PUBLISHED_WITH = PUBLISHED["versions"]["scikit_learn"]


def test_every_feature_has_a_label():
    features, _, _ = load_features()
    assert set(features.columns) == set(FEATURE_LABELS)


@pytest.mark.skipif(
    sklearn.__version__ != PUBLISHED_WITH,
    reason=f"published scores were computed with scikit-learn {PUBLISHED_WITH}",
)
def test_random_forest_reproduces_published_scores():
    _, _, _, scores = fit_random_forest(*load_features())
    published = {name: PUBLISHED["random_forest"][f"heldout_{name}"] for name in scores}
    assert scores == pytest.approx(published, abs=1e-4)
