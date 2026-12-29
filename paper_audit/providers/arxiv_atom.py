"""arXiv Atom API client and streaming byte-capped e-print/PDF downloader.

arXiv requires single-connection spacing of at least 3.0 seconds on its legacy
Atom API. Source tarballs (``/e-print/<id>``) and PDFs are streamed with hard
byte caps so multi-dozen-megabyte figure archives never exhaust memory.
"""

from __future__ import annotations

import asyncio
import time
import xml.etree.ElementTree as ET

from paper_audit.base import PaperAuditError
from paper_audit.providers.base import (
    ArxivEntry,
    EprintPayload,
    HttpClientProtocol,
    check_response,
    normalize_arxiv_id,
    normalize_doi,
    safe_get,
    safe_stream,
)

_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_ARXIV_NS = "{http://arxiv.org/schemas/atom}"
_STREAM_CHUNK_BYTES = 65_536


def _collapse_ws(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(text.split())


def _parse_atom_feed(xml_text: str) -> tuple[ArxivEntry, ...]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise PaperAuditError(f"Malformed XML returned by arXiv Atom API: {exc}") from exc

    entries: list[ArxivEntry] = []
    for node in root.findall(f"{_ATOM_NS}entry"):
        raw_id = _collapse_ws(node.findtext(f"{_ATOM_NS}id"))
        base_id = normalize_arxiv_id(raw_id)
        versioned = normalize_arxiv_id(raw_id, keep_version=True)
        title = _collapse_ws(node.findtext(f"{_ATOM_NS}title"))
        if not base_id or not title or title.lower() == "error":
            continue
        summary = _collapse_ws(node.findtext(f"{_ATOM_NS}summary"))
        comment = _collapse_ws(node.findtext(f"{_ARXIV_NS}comment")) or None
        journal_ref = _collapse_ws(node.findtext(f"{_ARXIV_NS}journal_ref")) or None
        doi = normalize_doi(node.findtext(f"{_ARXIV_NS}doi"))
        authors = tuple(
            name
            for author_el in node.findall(f"{_ATOM_NS}author")
            if (name := _collapse_ws(author_el.findtext(f"{_ATOM_NS}name")))
        )
        published = _collapse_ws(node.findtext(f"{_ATOM_NS}published"))
        pub_year: int | None = None
        if len(published) >= 4 and published[:4].isdigit():
            pub_year = int(published[:4])

        entries.append(
            ArxivEntry(
                arxiv_id=base_id,
                versioned_id=versioned or base_id,
                title=title,
                summary=summary,
                comment=comment,
                journal_ref=journal_ref,
                doi=doi,
                authors=authors,
                published_year=pub_year,
            )
        )
    return tuple(entries)


class ArxivAtomClient:
    """Throttled async client for arXiv Atom metadata, e-prints, and PDFs.

    Example::

        import asyncio
        import httpx

        ATOM_SAMPLE = '''<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
          <entry>
            <id>http://arxiv.org/abs/2403.19926v2</id>
            <published>2024-03-29T00:00:00Z</published>
            <title>Video-Based Human Pose Regression</title>
            <summary>Project page: https://github.com/zgspose/DSTA.</summary>
            <author><name>Jijie He</name></author>
            <arxiv:comment>12 pages, 3 figures</arxiv:comment>
          </entry>
        </feed>'''

        async def main() -> None:
            transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200, text=ATOM_SAMPLE, headers={"content-type": "application/atom+xml"}
                )
            )
            async with httpx.AsyncClient(transport=transport) as http:
                client = ArxivAtomClient(
                    client=http,
                    api_base_url="https://export.arxiv.org/api/query",
                    eprint_base_url="https://arxiv.org/e-print",
                    pdf_base_url="https://arxiv.org/pdf",
                    min_interval_s=3.0,
                )
                entry = await client.get_entry("2403.19926")
                assert entry is not None and entry.versioned_id == "2403.19926v2"

        asyncio.run(main())
    """

    def __init__(
        self,
        *,
        client: HttpClientProtocol,
        api_base_url: str,
        eprint_base_url: str,
        pdf_base_url: str,
        min_interval_s: float = 3.1,
        max_eprint_bytes: int = 20_971_520,
        max_pdf_bytes: int = 15_728_640,
    ) -> None:
        if not api_base_url or not eprint_base_url or not pdf_base_url:
            raise ValueError("arXiv API, e-print, and PDF base URLs are required")
        if min_interval_s < 0:
            raise ValueError("min_interval_s must be non-negative")
        if max_eprint_bytes < 1024 or max_pdf_bytes < 1024:
            raise ValueError("byte caps must be at least 1024 bytes")
        self._client = client
        self._api_base_url = api_base_url
        self._eprint_base_url = eprint_base_url.rstrip("/")
        self._pdf_base_url = pdf_base_url.rstrip("/")
        self._min_interval_s = min_interval_s
        self._max_eprint_bytes = max_eprint_bytes
        self._max_pdf_bytes = max_pdf_bytes
        self._api_lock = asyncio.Lock()
        self._last_api_ts: float | None = None

    async def _throttled_query(self, params: dict[str, str]) -> tuple[ArxivEntry, ...]:
        async with self._api_lock:
            if self._last_api_ts is not None and self._min_interval_s > 0:
                elapsed = time.monotonic() - self._last_api_ts
                remaining = self._min_interval_s - elapsed
                if remaining > 0:
                    await asyncio.sleep(remaining)
            response = await safe_get(
                self._client,
                self._api_base_url,
                provider="arXiv Atom API",
                params=params,
                headers={"User-Agent": "paper-audit/0.1", "Accept": "application/atom+xml"},
                max_attempts=1,
            )
            self._last_api_ts = time.monotonic()
        check_response(
            response,
            provider="arXiv Atom API",
            expected_mimes=("application/atom+xml", "text/xml", "application/xml"),
        )
        return _parse_atom_feed(response.text)

    async def get_entry(self, arxiv_id: str) -> ArxivEntry | None:
        clean_id = normalize_arxiv_id(arxiv_id)
        if not clean_id:
            raise ValueError(f"Invalid arXiv identifier: {arxiv_id!r}")
        entries = await self._throttled_query({"id_list": clean_id, "max_results": "1"})
        return entries[0] if entries else None

    async def search_title(
        self,
        title: str,
        *,
        max_results: int = 3,
    ) -> tuple[ArxivEntry, ...]:
        clean_title = title.replace('"', " ").strip()
        if not clean_title:
            return ()
        return await self._throttled_query(
            {
                "search_query": f'ti:"{clean_title}"',
                "start": "0",
                "max_results": str(min(max(max_results, 1), 10)),
            }
        )

    async def fetch_eprint_archive(self, arxiv_id: str) -> EprintPayload | None:
        clean_id = normalize_arxiv_id(arxiv_id)
        if not clean_id:
            raise ValueError(f"Invalid arXiv identifier: {arxiv_id!r}")
        url = f"{self._eprint_base_url}/{clean_id}"
        async with safe_stream(
            self._client,
            url,
            provider="arXiv e-print",
            headers={"User-Agent": "paper-audit/0.1"},
        ) as response:
            if response.status_code == 404:
                return None
            if response.status_code >= 400 or response.status_code == 202:
                await response.aread()
                check_response(response, provider="arXiv e-print", expected_mimes=())
            content_type = response.headers.get("content-type", "").lower()
            if "text/html" in content_type:
                return None
            declared_len = response.headers.get("content-length")
            if declared_len and declared_len.isdigit():
                if int(declared_len) > self._max_eprint_bytes:
                    return EprintPayload(
                        arxiv_id=clean_id,
                        raw_bytes=b"",
                        truncated=True,
                        content_type=content_type,
                    )
            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes(_STREAM_CHUNK_BYTES):
                total += len(chunk)
                if total > self._max_eprint_bytes:
                    return EprintPayload(
                        arxiv_id=clean_id,
                        raw_bytes=b"",
                        truncated=True,
                        content_type=content_type,
                    )
                chunks.append(chunk)
            return EprintPayload(
                arxiv_id=clean_id,
                raw_bytes=b"".join(chunks),
                truncated=False,
                content_type=content_type,
            )

    async def fetch_pdf_bytes(self, arxiv_id_or_url: str) -> bytes | None:
        raw = arxiv_id_or_url.strip()
        if raw.startswith("http://") or raw.startswith("https://"):
            url = raw
        else:
            clean_id = normalize_arxiv_id(raw)
            if not clean_id:
                raise ValueError(f"Invalid arXiv ID or PDF URL: {arxiv_id_or_url!r}")
            url = f"{self._pdf_base_url}/{clean_id}"

        async with safe_stream(
            self._client,
            url,
            provider="PDF Fetch",
            headers={"User-Agent": "paper-audit/0.1"},
        ) as response:
            if response.status_code in {403, 404}:
                return None
            if response.status_code >= 400 or response.status_code == 202:
                await response.aread()
                check_response(response, provider="PDF Fetch", expected_mimes=())
            declared_len = response.headers.get("content-length")
            if declared_len and declared_len.isdigit():
                if int(declared_len) > self._max_pdf_bytes:
                    return None
            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes(_STREAM_CHUNK_BYTES):
                total += len(chunk)
                if total > self._max_pdf_bytes:
                    return None
                chunks.append(chunk)
            payload = b"".join(chunks)
            if not payload.startswith(b"%PDF-"):
                return None
            return payload
