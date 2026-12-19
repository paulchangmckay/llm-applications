"""Hard limits that hold in every mode, including --auto.

The model chooses which tools to call. These rules decide what it may never do.
"""

import re
import urllib.error
import urllib.request
from urllib.parse import urlparse

MAX_STEPS = 10
MAX_DOWNLOADS = 3
MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_RESULT_CHARS = 8000
ALLOWED_HOSTS = {"arxiv.org"}
ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")


class LimitError(Exception):
    """A tool call that a hard limit refuses."""


def validate_arxiv_id(value: str) -> str:
    value = str(value).strip()
    if not ARXIV_ID.match(value):
        raise LimitError(f"'{value}' is not a valid arXiv id (expected like 2401.01234)")
    return value


def pdf_url(arxiv_id: str) -> str:
    return f"https://arxiv.org/pdf/{validate_arxiv_id(arxiv_id)}"


def check_host(url: str) -> None:
    host = urlparse(url).hostname or ""
    if host not in ALLOWED_HOSTS:
        raise LimitError(f"downloads are only allowed from {sorted(ALLOWED_HOSTS)}, not '{host}'")


def truncate(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    """Cap a tool result so one call cannot flood the model's context."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[truncated: {len(text) - limit} more characters]"


class Budget:
    """Counts what one run has used."""

    def __init__(self, max_downloads: int = MAX_DOWNLOADS):
        self.max_downloads = max_downloads
        self.downloads = 0

    def use_download(self) -> None:
        if self.downloads >= self.max_downloads:
            raise LimitError(f"download limit reached ({self.max_downloads} per run)")
        self.downloads += 1


class _SameHostRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_host(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_pdf(url: str, max_bytes: int = MAX_PDF_BYTES) -> bytes:
    """Download at most max_bytes from an allowed host. Refuses anything larger."""
    check_host(url)
    opener = urllib.request.build_opener(_SameHostRedirect)
    request = urllib.request.Request(url, headers={"User-Agent": "research-agent-learning-project"})
    try:
        with opener.open(request, timeout=30) as response:
            data = response.read(max_bytes + 1)
    except urllib.error.HTTPError as error:
        raise LimitError(f"download failed: HTTP {error.code}") from error
    if len(data) > max_bytes:
        raise LimitError(f"PDF is larger than {max_bytes // (1024 * 1024)} MB")
    if not data.startswith(b"%PDF"):
        raise LimitError("the download is not a PDF")
    return data
