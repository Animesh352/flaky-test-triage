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
