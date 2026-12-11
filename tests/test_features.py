import pandas as pd

from flaky_triage.features import code_model, code_stats, tokenize

FLAKY_LIKE = """public void testTimeout() {
  server.start();
  Thread.sleep(500);
  assertEquals(200, client.get("http://localhost:" + port).status());
}"""

PLAIN = """public void testAdd() {
  assertEquals(4, Calculator.add(2, 2));
}"""


def test_tokenize_splits_camel_case():
    tokens = tokenize("assertEquals(httpClient)")
    assert "assertequals" in tokens
    assert {"assert", "equals", "http", "client"} <= set(tokens)


def test_code_stats_counts_signals():
    stats = code_stats(pd.Series([FLAKY_LIKE, PLAIN]))
    assert stats.loc[0, "sleep"] > 0 and stats.loc[1, "sleep"] == 0
    assert stats.loc[0, "network"] > 0 and stats.loc[1, "network"] == 0
    assert (stats.loc[:, "asserts"] > 0).all()


def test_code_model_fits_and_scores():
    df = pd.DataFrame({"source": [FLAKY_LIKE, PLAIN] * 10})
    y = [1, 0] * 10
    model = code_model().fit(df, y)
    p = model.predict_proba(df)[:, 1]
    assert p[0] > p[1]
