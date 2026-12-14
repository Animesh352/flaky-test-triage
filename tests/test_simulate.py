import pandas as pd
import pytest

from flaky_triage.simulate import expected_costs

DF = pd.DataFrame({
    "repo": ["a", "a", "b", "b"],
    "flaky": [1, 0, 1, 0],
    "fail_rate": [0.5, 0.0, 0.1, 0.0],
    "score": [0.9, 0.2, 0.3, 0.7],
})


def run(policy, k=1):
    return expected_costs(DF, "score", policy, 0.5, flaky_share=0.3, k=k)


def test_fix_all_wastes_every_flaky_failure():
    assert run("fix_all")["wasted_fixes"] == pytest.approx(300)
    assert run("fix_all")["reruns"] == 0


def test_oracle_matches_rerun_all_waste_with_fewer_reruns():
    assert run("oracle")["wasted_fixes"] == pytest.approx(run("rerun_all")["wasted_fixes"])
    assert run("oracle")["reruns"] < run("rerun_all")["reruns"]


def test_rerun_all_waste_from_failure_rates():
    # Flaky failures come 5:1 from the two tests; a fix is wasted if the one rerun fails too.
    expected = 300 * (5 / 6 * 0.5 + 1 / 6 * 0.1)
    assert run("rerun_all")["wasted_fixes"] == pytest.approx(expected)


def test_model_sits_between():
    m = run("model")
    assert run("rerun_all")["wasted_fixes"] <= m["wasted_fixes"] <= 300
    assert m["reruns"] <= run("rerun_all")["reruns"]


def test_model_top_flags_top_share_of_each_project():
    df = pd.DataFrame({
        "repo": ["a"] * 10 + ["b"] * 10,
        "flaky": [1] + [0] * 9 + [1] + [0] * 9,
        "fail_rate": [0.5] + [0.0] * 9 + [0.5] + [0.0] * 9,
        # project b scores everything low, but its flaky test is still its top score
        "s": [0.9] + [0.1] * 9 + [0.2] + [0.01] * 9,
    })
    c = expected_costs(df, "s", "model_top", threshold=0.5, flaky_share=1.0, k=1, top=0.1)
    fixed = expected_costs(df, "s", "model", threshold=0.5, flaky_share=1.0, k=1)
    assert c["wasted_fixes"] < fixed["wasted_fixes"]


def test_top_share_recall_counts_flaky_tests_in_each_projects_top():
    import numpy as np

    from flaky_triage.cross_dataset import top_share_recall
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0] * 2)
    s = np.r_[np.linspace(1, 0, 10), np.linspace(0, 1, 10)]
    g = np.array(["a"] * 10 + ["b"] * 10)
    assert top_share_recall(y, s, g, top=0.1) == 0.5
