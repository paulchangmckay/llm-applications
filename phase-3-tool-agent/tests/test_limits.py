import pytest

from agent.limits import (
    Budget, LimitError, check_host, fetch_pdf, pdf_url, truncate, validate_arxiv_id,
)


@pytest.mark.parametrize("good", ["2401.01234", "2401.01234v2", "1706.03762", "2601.00183v10"])
def test_valid_arxiv_ids(good):
    assert validate_arxiv_id(good) == good


@pytest.mark.parametrize("bad", ["", "abc", "../etc/passwd", "2401.01234.pdf", "2401.1", "http://evil.com/x", "2401.01234; rm -rf /"])
def test_invalid_arxiv_ids_are_refused(bad):
    with pytest.raises(LimitError):
        validate_arxiv_id(bad)


def test_pdf_url_is_built_only_from_a_valid_id():
    assert pdf_url("2401.01234") == "https://arxiv.org/pdf/2401.01234"
    with pytest.raises(LimitError):
        pdf_url("../../x")


def test_only_arxiv_hosts_are_allowed():
    check_host("https://arxiv.org/pdf/2401.01234")
    for url in ("https://evil.example/x.pdf", "https://arxiv.org.evil.example/x", "file:///etc/passwd"):
        with pytest.raises(LimitError):
            check_host(url)


def test_download_budget_runs_out():
    budget = Budget(max_downloads=2)
    budget.use_download()
    budget.use_download()
    with pytest.raises(LimitError):
        budget.use_download()


def test_truncate_marks_cut_text():
    assert truncate("short", 10) == "short"
    cut = truncate("x" * 50, 10)
    assert cut.startswith("x" * 10) and "40 more characters" in cut


def test_fetch_refuses_a_disallowed_host_before_any_network_call():
    with pytest.raises(LimitError):
        fetch_pdf("https://evil.example/a.pdf")
