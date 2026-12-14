from flaky_triage.context import parse_class

JAVA = """
package a.b;
import x.y.BaseIT;

@RunWith(Foo.class)
public class FooTest extends BaseIT {
    @Rule public Timeout timeout = new Timeout(10);
    private static Server server;
    static { System.setProperty("a", "b"); }

    @BeforeClass
    public static void start() { server = new Server(8080); server.start(); }

    @Test(expected = IllegalStateException.class)
    public void fails() { server.fail(); }

    private void helper() { int z = 1; }

    @After
    public void tearDown() { server.stop(); }
}
"""


def test_parse_class_keeps_setup_and_fields_only():
    info = parse_class(JAVA)
    for kept in ("@RunWith", "new Timeout(10)", "private static Server server;",
                 "System.setProperty", "server.start()", "server.stop()"):
        assert kept in info.context
    assert "server.fail()" not in info.context
    assert "helper" not in info.context


def test_parse_class_resolves_superclass_import():
    info = parse_class(JAVA)
    assert info.superclass == "BaseIT"
    assert info.imports["BaseIT"] == "x.y.BaseIT"
    assert info.package == "a.b"


def test_local_context_follows_base_class_in_checkout(tmp_path):
    from flaky_triage.context import local_context

    (tmp_path / ".git").mkdir()
    pkg = tmp_path / "core/src/test/java/a/b"
    pkg.mkdir(parents=True)
    (pkg / "FooTest.java").write_text(
        "package a.b;\npublic class FooTest extends BaseIT {\n"
        "  @Before public void up() { client = connect(); }\n"
        "  @Test public void t() { client.get(); }\n}\n")
    (pkg / "BaseIT.java").write_text(
        "package a.b;\npublic abstract class BaseIT {\n"
        "  @BeforeClass public static void start() { redis = new RedisServer(6379); }\n}\n")
    ctx = local_context(pkg / "FooTest.java")
    assert "client = connect()" in ctx and "new RedisServer(6379)" in ctx
    assert "client.get()" not in ctx
