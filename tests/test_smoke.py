"""Smoke test — proves the package imports. Replace with real per-story tests.
Dev/test uses SHORT clips (2-3 min) in tests/fixtures/, never full interviews."""

def test_package_imports():
    import mockmate  # noqa: F401


def test_sample_questions_valid():
    import json
    import pathlib
    p = pathlib.Path("data/questions/sample_senior_backend.json")
    data = json.loads(p.read_text())
    assert isinstance(data, list) and data
    for q in data:
        assert {"id", "role", "prompt", "reference_points", "depth_notes"} <= q.keys()
