"""--rules-off switches the front end's text rules off for one run, to show their tests fail
without them (each check needs a negative control): pytest tests/test_text_rules.py --rules-off=all,
or --rules-off=dates,names. The names are frontend.TEXT_RULES' and RAW_RULES', plus number_s,
case_split and ranges."""
import pytest


def pytest_addoption(parser):
    parser.addoption("--rules-off", default="", help="front end text rules to switch off, comma-separated, or all")


@pytest.fixture(autouse=True)
def _rules_off(request, monkeypatch):
    names = request.config.getoption("--rules-off")
    if not names:
        return
    from clawed_voice import frontend
    every = {n for n, _ in frontend.TEXT_RULES + frontend.RAW_RULES} | {"number_s", "case_split", "vowelless_piece", "ranges"}
    off = every if names == "all" else set(names.split(","))
    unknown = off - every
    if unknown:
        raise pytest.UsageError(f"no such rule: {', '.join(sorted(unknown))}")
    monkeypatch.setattr(frontend, "RULES_OFF", off)
