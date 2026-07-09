# Gate evidence (annotated diff) — gate soft

First lap (E-000/T-000.1): added a trivial greeting(name) function and a genuine red-then-green pytest test, purely to walk the Yantra TDD loop end-to-end. All four review lenses (architecture, correctness, security, test-quality) and the deterministic pre-pr audit floor returned zero findings. Suite is green (2/2 tests). No files touched outside the declared ownership set.

```diff
diff --git a/src/first_lap.py b/src/first_lap.py
new file mode 100644
index 0000000..f9a1852
--- /dev/null
+++ b/src/first_lap.py
@@ -0,0 +1,2 @@
+def greeting(name: str) -> str:
+    return f"Hello, {name}! This is your first Yantra lap."
diff --git a/tests/test_first_lap.py b/tests/test_first_lap.py
new file mode 100644
index 0000000..da2b05e
--- /dev/null
+++ b/tests/test_first_lap.py
@@ -0,0 +1,15 @@
+import sys
+from pathlib import Path
+
+# The repo has no pytest config / conftest.py yet, and `yantra test run` invokes
+# the `pytest` executable directly (not `python -m pytest`), so the repo root is
+# not automatically on sys.path. Insert it here (within this test file's own
+# ownership) so `src` resolves as a namespace package, rather than adding a
+# shared conftest.py outside this task's declared ownership.
+sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
+
+from src.first_lap import greeting
+
+
+def test_smoke():
+    assert greeting("Yantra") == "Hello, Yantra! This is your first Yantra lap."

```
