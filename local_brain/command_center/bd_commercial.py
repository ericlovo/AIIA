"""One bounded, configured public source per commercial-site research run."""

import asyncio
import hashlib
import ipaddress
import os
import re
import socket
import ssl
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from http.client import HTTPSConnection
from queue import Empty, Queue
from threading import BoundedSemaphore, Thread
from urllib.parse import urlsplit

from local_brain.egress import authorize_egress

MAX_SOURCE_BYTES = 256 * 1024
MAX_EXCERPT_BYTES = 550
MAX_SOURCE_URLS = 8
SOURCE_DEADLINE_SECONDS = 15
_SOURCE_SLOTS = BoundedSemaphore(2)


def validate_source_urls(urls, allowed_hosts):
    if (
        not isinstance(urls, list)
        or not 1 <= len(urls) <= MAX_SOURCE_URLS
        or not isinstance(allowed_hosts, list)
        or not allowed_hosts
    ):
        raise ValueError("commercial_primary_sources_required")
    for url in urls:
        if not isinstance(url, str) or len(url) > 2048 or any(ord(c) < 33 for c in url):
            raise ValueError("commercial_source_url_invalid")
        try:
            parsed = urlsplit(url)
            host = parsed.hostname or ""
            if (
                parsed.scheme != "https"
                or parsed.username
                or parsed.password
                or parsed.port not in (None, 443)
                or parsed.fragment
                or "\\" in url
                or host not in allowed_hosts
                or "." not in host
                or host.endswith((".localhost", ".local", ".internal"))
                or not all(
                    re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", part)
                    for part in host.split(".")
                )
            ):
                raise ValueError("commercial_source_url_outside_allowlist")
            try:
                ipaddress.ip_address(host)
            except ValueError:
                pass
            else:
                raise ValueError("commercial_source_ip_forbidden")
        except (ValueError, TypeError) as exc:
            raise ValueError("commercial_source_url_invalid") from exc
    return urls


class _VisibleText(HTMLParser):
    _ignored = {"script", "style", "nav", "header", "footer", "aside", "svg", "noscript"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ignored = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in self._ignored:
            self.ignored.append(tag)

    def handle_endtag(self, tag):
        if self.ignored and tag == self.ignored[-1]:
            self.ignored.pop()

    def handle_data(self, data):
        if not self.ignored and data.strip():
            self.parts.append(data.strip())


def public_excerpt(body, content_type):
    text = body.decode("utf-8", errors="replace")
    if "html" in content_type:
        parser = _VisibleText()
        parser.feed(text)
        text = " ".join(parser.parts)
    text = re.sub(r"\s+", " ", text).strip()
    # Keep one contiguous excerpt, with context before the first site-event mention.
    # Never splice unrelated page fragments into a claimed quote.
    match = re.search(r"\b(open|opening|opens|opened|relocat\w*|expan\w*)\b", text, re.I)
    if match:
        start = max(0, match.start() - 120)
        # On location FAQs the street address can precede the opening date.
        preceding = text[: match.start()]
        addresses = list(
            re.finditer(
                r"\b\d{1,6}\s+(?:[\w.-]+\s+){1,4}(?:avenue|street|road|boulevard|lane|drive)\b",
                preceding,
                re.I,
            )
        )
        if addresses:
            site_start = max(0, addresses[-1].start() - 16)
            if len(text[site_start : match.end() + 22].encode("utf-8")) <= MAX_EXCERPT_BYTES:
                start = min(start, site_start)
        text = text[start:]
    return text.encode("utf-8")[:MAX_EXCERPT_BYTES].decode("utf-8", errors="ignore").strip()


class _PinnedHTTPS(HTTPSConnection):
    def __init__(self, host, address, timeout):
        super().__init__(host, port=443, timeout=timeout, context=ssl.create_default_context())
        self.address = address

    def connect(self):
        sock = socket.socket(
            socket.AF_INET6 if ":" in self.address else socket.AF_INET, socket.SOCK_STREAM
        )
        try:
            sock.settimeout(self.timeout)
            sock.connect((self.address, 443))
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            sock.close()
            raise


def _remaining(deadline):
    from .bd_pipeline import DataUnavailable

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise DataUnavailable("commercial_primary_source_timeout")
    return remaining


def _fetch(url, deadline):
    from .bd_pipeline import DataUnavailable

    parsed = urlsplit(url)
    _remaining(deadline)
    addresses = socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM)
    _remaining(deadline)
    if not addresses:
        raise DataUnavailable("commercial_primary_source_dns_unavailable")
    for item in addresses:
        address = ipaddress.ip_address(item[4][0])
        if (
            not address.is_global
            or address.is_multicast
            or address.is_reserved
            or getattr(address, "ipv4_mapped", None)
        ):
            raise DataUnavailable("commercial_primary_source_not_public")
    conn = _PinnedHTTPS(parsed.hostname, addresses[0][4][0], _remaining(deadline))
    try:
        path = (parsed.path or "/") + ("?" + parsed.query if parsed.query else "")
        conn.request(
            "GET",
            path,
            headers={
                "Accept": "text/html,text/plain,text/markdown",
                "Accept-Encoding": "identity",
                "Connection": "close",
                "User-Agent": "AIIA-PublicResearch/1.0",
            },
        )
        response = conn.getresponse()
        _remaining(deadline)
        if response.status != 200:
            raise DataUnavailable("commercial_primary_source_unavailable")
        content_type = (response.getheader("Content-Type") or "").lower()
        encoding = (response.getheader("Content-Encoding") or "identity").strip().lower()
        if (
            content_type.split(";", 1)[0] not in {"text/html", "text/plain", "text/markdown"}
            or encoding != "identity"
        ):
            raise DataUnavailable("commercial_primary_source_type_invalid")
        body = bytearray()
        while len(body) <= MAX_SOURCE_BYTES:
            remaining = _remaining(deadline)
            if conn.sock:
                conn.sock.settimeout(remaining)
            chunk = response.read1(min(16384, MAX_SOURCE_BYTES + 1 - len(body)))
            if not chunk:
                break
            body.extend(chunk)
        _remaining(deadline)
        if len(body) > MAX_SOURCE_BYTES:
            raise DataUnavailable("source_too_large")
        return bytes(body), content_type
    finally:
        conn.close()


def _bounded_fetch(url):
    from .bd_pipeline import DataUnavailable

    if not _SOURCE_SLOTS.acquire(blocking=False):
        raise DataUnavailable("commercial_primary_source_busy")
    result = Queue(maxsize=1)
    deadline = time.monotonic() + SOURCE_DEADLINE_SECONDS

    def run():
        try:
            result.put((True, _fetch(url, deadline)))
        except Exception as exc:
            result.put((False, exc))
        finally:
            _SOURCE_SLOTS.release()

    Thread(target=run, daemon=True).start()
    try:
        ok, value = result.get(timeout=_remaining(deadline))
    except Empty as exc:
        raise DataUnavailable("commercial_primary_source_timeout") from exc
    if not ok:
        if isinstance(value, DataUnavailable):
            raise value
        raise DataUnavailable("commercial_primary_source_unavailable") from None
    return value


async def retrieve_primary_source(urls, allowed_hosts, *, source_index=0):
    from .bd_pipeline import DataUnavailable

    try:
        validate_source_urls(urls, allowed_hosts)
    except ValueError as exc:
        raise DataUnavailable("commercial_primary_sources_invalid") from exc
    if os.getenv("AIIA_NEWS_ENABLED") != "1":
        raise DataUnavailable("public_retrieval_disabled")
    if type(source_index) is not int or source_index < 0:
        raise DataUnavailable("commercial_source_index_invalid")
    # The scheduler persists the per-bot cadence ordinal, avoiding roster/source aliasing.
    # Exactly one HTTP call; no crawl, redirects or hidden retries.
    url = urls[source_index % len(urls)]
    host = urlsplit(url).hostname
    decision = await authorize_egress("news.fetch", server=host)
    if not decision.allowed:
        raise DataUnavailable("public_retrieval_egress_denied")
    body, content_type = await asyncio.to_thread(_bounded_fetch, url)
    text = public_excerpt(body, content_type)
    if not text:
        raise DataUnavailable("source_evidence_missing")
    return [
        {
            "title": text[:160],
            "text": text,
            "url": url,
            "publisher": host,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "source_hash": hashlib.sha256(text.encode()).hexdigest(),
            "source_kind": "configured_public_page",
            "verification": "fetched_public_excerpt_event_unverified",
        }
    ]
