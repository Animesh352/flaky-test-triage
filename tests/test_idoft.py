from flaky_triage.idoft import find_test_methods, strip_comments

JAVA = """
package a;
public class FooTest {
    // helper, not a test
    private void setUp() { int x = 1; }

    @Test
    public void connects() throws Exception {
        String s = "{ not a brace } // not a comment";
        Thread.sleep(10); /* wait */
        if (s.isEmpty()) { fail(); }
    }

    @org.junit.Test(timeout = 100)
    public void other() { assertTrue(true); }
}
"""


def test_strip_comments_keeps_strings():
    out = strip_comments(JAVA)
    assert "helper" not in out and "wait" not in out
    assert '"{ not a brace } // not a comment"' in out


def test_test_methods_finds_annotated_methods_only():
    methods = find_test_methods(JAVA)
    assert set(methods) == {"connects", "other"}
    assert methods["connects"].startswith("@Test")
    assert methods["connects"].rstrip().endswith("}")
    assert "fail();" in methods["connects"]
