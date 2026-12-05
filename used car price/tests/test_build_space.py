import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("build_space", Path("scripts/build_space.py"))
build_space = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_space)


def test_build_copies_app_and_skips_secrets_and_caches(tmp_path):
    root = tmp_path / "proj"
    (root / "app" / "__pycache__").mkdir(parents=True)
    (root / "app" / "streamlit_app.py").write_text("x")
    (root / "app" / "__pycache__" / "a.pyc").write_text("x")
    (root / "src").mkdir()
    (root / "src" / ".env").write_text("TOKEN=1")
    (root / "models").mkdir()
    (root / "models" / "metrics.json").write_text("{}")
    (root / "data" / "reference" / "gazettes").mkdir(parents=True)
    (root / "data" / "reference" / "tax_table.csv").write_text("a")
    (root / "data" / "reference" / "gazettes" / "g.pdf").write_text("a")
    (root / "requirements.txt").write_text("streamlit")

    files = build_space.build(root, tmp_path / "out")

    assert {"app/streamlit_app.py", "models/metrics.json", "data/reference/tax_table.csv", "requirements.txt",
            "Dockerfile", "README.md"} <= set(files)
    assert not any("__pycache__" in f or f.endswith(".env") or "gazettes" in f for f in files)
    assert "app_port: 7860" in (tmp_path / "out" / "README.md").read_text()
