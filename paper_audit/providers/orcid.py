"""ORCID v3.0 Public API adapter for researcher-published emails and homepages.

Queries ``GET {base_url}/{orcid}/person`` with ``Accept: application/orcid+json``.
Only contact addresses that the researcher explicitly marked ``PUBLIC`` on ORCID
are returned by this unauthenticated endpoint.
"""

from __future__ import annotations

from paper_audit.providers.base import (
    HttpClientProtocol,
    OrcidPublicProfile,
    as_dict,
    as_list,
    as_str,
    check_response,
    normalize_orcid,
    safe_get,
)


class OrcidPublicClient:
    """Async client for ORCID v3.0 public person records.

    Example::

        import asyncio
        import httpx

        async def main() -> None:
            transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "name": {
                            "given-names": {"value": "Wenwu"},
                            "family-name": {"value": "Yang"},
                        },
                        "emails": {"email": [{"email": "wwyang@zjgsu.edu.cn"}]},
                        "researcher-urls": {"researcher-url": []},
                    },
                    headers={"content-type": "application/orcid+json"},
                )
            )
            async with httpx.AsyncClient(transport=transport) as http:
                client = OrcidPublicClient(
                    client=http,
                    base_url="https://pub.orcid.org/v3.0",
                )
                profile = await client.get_public_contacts("0000-0002-9840-1974")
                assert profile is not None and profile.emails == ("wwyang@zjgsu.edu.cn",)

        asyncio.run(main())
    """

    def __init__(
        self,
        *,
        client: HttpClientProtocol,
        base_url: str,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        self._client = client
        self._base_url = base_url.rstrip("/")

    async def get_public_contacts(self, orcid_id: str) -> OrcidPublicProfile | None:
        clean_orcid = normalize_orcid(orcid_id)
        if not clean_orcid:
            return None

        response = await safe_get(
            self._client,
            f"{self._base_url}/{clean_orcid}/person",
            provider="ORCID Public API",
            headers={
                "User-Agent": "paper-audit/0.1",
                "Accept": "application/orcid+json, application/json",
            },
        )
        if response.status_code == 404:
            return None
        check_response(
            response,
            provider="ORCID Public API",
            expected_mimes=("application/orcid+json", "application/json"),
        )
        body = as_dict(response.json())
        name_block = as_dict(body.get("name"))
        given = as_str(as_dict(name_block.get("given-names")).get("value")) or ""
        family = as_str(as_dict(name_block.get("family-name")).get("value")) or ""
        credit = as_str(as_dict(name_block.get("credit-name")).get("value"))
        display_name = credit or (" ".join(p for p in (given, family) if p) or None)

        emails: list[str] = []
        for item in as_list(as_dict(body.get("emails")).get("email")):
            addr = as_str(as_dict(item).get("email"))
            if addr and "@" in addr and "*" not in addr and addr not in emails:
                emails.append(addr)

        urls: list[str] = []
        for item in as_list(as_dict(body.get("researcher-urls")).get("researcher-url")):
            uval = as_str(as_dict(as_dict(item).get("url")).get("value"))
            if uval and uval not in urls:
                urls.append(uval)

        return OrcidPublicProfile(
            orcid=clean_orcid,
            display_name=display_name,
            emails=tuple(emails),
            urls=tuple(urls),
        )
