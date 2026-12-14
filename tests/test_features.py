import pandas as pd

from flaky_triage.features import code_model, code_stats, setup_model, tokenize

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


def test_shared_tokens_drop_names_used_by_one_project():
    from flaky_triage.features import SharedTokens
    df = pd.DataFrame({
        "repo": ["a", "b", "c"],
        "source": ["void t() { Thread.sleep(1); fooWidget(); }",
                   "void t() { Thread.sleep(2); }",
                   "void t() { Thread.sleep(3); }"],
    })
    vocab = SharedTokens(min_projects=2).fit(df).vectorizer_.vocabulary_
    assert "sleep" in vocab and "foowidget" not in vocab


def test_project_rank_is_within_project():
    from flaky_triage.features import ProjectRank
    df = pd.DataFrame({"repo": ["a", "a", "b", "b"],
                       "source": ["x", "x\nx\nx", "x\nx\nx\nx\nx", "x\nx\nx\nx\nx\nx\nx"]})
    out = ProjectRank(metrics=False).fit_transform(df)
    half = out.shape[1] // 2
    # "lines" is the first stat; its rank is 0.5 then 1.0 in each project
    assert list(out[:, half]) == [0.5, 1.0, 0.5, 1.0]


def test_setup_model_handles_missing_setup_code():
    df = pd.DataFrame({
        "source": ["void a() { Thread.sleep(50); }", "void b() { assertEquals(1, 1); }"] * 6,
        "context": ["server = new Server(port);", None] * 6,
        "flaky": [1, 0] * 6,
    })
    model = setup_model().fit(df, df["flaky"])
    p = model.predict_proba(df.drop(columns="flaky"))[:, 1]
    assert p[0] > p[1]
