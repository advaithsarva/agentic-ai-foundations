"""Minimal smoke test created by the engineering loop (--scaffold).

It only checks that every Python file in this project parses. It does not run the
code and does not prove behaviour. Replace it with real tests as the project grows.
Run: python -m pytest -q   (or: python test_smoke_syntax.py)
"""
import os

SKIP = {"node_modules", ".git", ".venv", "venv", "env", "__pycache__", "dist", "build", "site-packages", ".tox"}
ROOT = os.path.dirname(os.path.abspath(__file__))


def _py_files():
    for r, ds, fs in os.walk(ROOT):
        ds[:] = [d for d in ds if d not in SKIP]
        for f in fs:
            if f.endswith(".py"):
                yield os.path.join(r, f)


def test_all_python_files_parse():
    bad = []
    for f in _py_files():
        try:
            compile(open(f, encoding="utf-8", errors="replace").read(), f, "exec")
        except SyntaxError as e:
            bad.append("%s:%s %s" % (os.path.relpath(f, ROOT), e.lineno, e.msg))
    assert not bad, bad


if __name__ == "__main__":
    test_all_python_files_parse()
    print("smoke ok")
