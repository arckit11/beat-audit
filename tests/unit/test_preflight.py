"""The preflight table must report failures, not hide them."""

import pytest

from scripts import preflight
from scripts.preflight import Row


def test_judge_passes_at_the_minimum() -> None:
    assert preflight.judge("Disk", 30.0, 30.0, "GB", "free space", True).status == "OK"


@pytest.mark.parametrize(("required", "status"), [(True, "MISSING"), (False, "WARN")])
def test_judge_below_the_minimum(required: bool, status: str) -> None:
    row = preflight.judge("Disk", 29.9, 30.0, "GB", "free space", required)
    assert (row.status, row.fix) == (status, "free space")


def test_absent_tool_is_missing_with_a_fix() -> None:
    row = preflight.check_tool("no-such-tool-here", "install it")
    assert (row.status, row.fix) == ("MISSING", "install it")


def test_unreachable_address_is_missing() -> None:
    assert preflight.check_address("closed port", "http://127.0.0.1:1/").status == "MISSING"


@pytest.mark.parametrize(("status", "code"), [("OK", 0), ("WARN", 0), ("MISSING", 1)])
def test_exit_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], status: str, code: int
) -> None:
    monkeypatch.setattr(preflight, "collect", lambda: [Row("Tool", status, "detail", "the fix")])
    assert preflight.main() == code
    assert status in capsys.readouterr().out


def test_api_key_is_named_but_never_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOME_API_KEY", "secret-value")
    row = preflight.check_api_key()
    assert row.status == "WARN" and "SOME_API_KEY" in row.detail
    assert "secret-value" not in preflight.render([row])
