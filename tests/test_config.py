import pytest

from refcheck_mcp.config import DEFAULT_TIMEOUT, Settings


def test_defaults_when_env_is_empty():
    s = Settings.from_env({})
    assert s.crossref_mailto is None
    assert s.timeout == DEFAULT_TIMEOUT


def test_reads_values():
    s = Settings.from_env({"CROSSREF_MAILTO": " me@example.org ", "REFCHECK_TIMEOUT": "5"})
    assert s.crossref_mailto == "me@example.org"
    assert s.timeout == 5.0


def test_blank_mailto_is_none():
    assert Settings.from_env({"CROSSREF_MAILTO": "   "}).crossref_mailto is None


@pytest.mark.parametrize("bad", ["abc", "0", "-1"])
def test_bad_timeout_raises(bad):
    with pytest.raises(ValueError):
        Settings.from_env({"REFCHECK_TIMEOUT": bad})
