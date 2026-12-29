"""Boundary configuration loading and validation for paper_audit.

All external URLs, proxy settings, timeouts, concurrency thresholds, byte caps,
and optional authentication tokens are read once at the process boundary. No
default proxy ports are ever assumed in code.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path

from paper_audit.base import ConfigurationError

_DEFAULT_OPENALEX_URL = "https://api.openalex.org"
_DEFAULT_CROSSREF_URL = "https://api.crossref.org"
_DEFAULT_DATACITE_URL = "https://api.datacite.org"
_DEFAULT_ARXIV_API_URL = "https://export.arxiv.org/api/query"
_DEFAULT_ARXIV_EPRINT_URL = "https://arxiv.org/e-print"
_DEFAULT_ARXIV_PDF_URL = "https://arxiv.org/pdf"
_DEFAULT_HUGGINGFACE_URL = "https://huggingface.co"
_DEFAULT_GITHUB_API_URL = "https://api.github.com"
_DEFAULT_ORCID_PUBLIC_URL = "https://pub.orcid.org/v3.0"
_DEFAULT_S2_URL = "https://api.semanticscholar.org"
_DEFAULT_CONTACT_EMAIL = "paper-audit@localhost.invalid"
_DEFAULT_TIMEOUT_S = 25.0
_DEFAULT_CROSSREF_CONCURRENCY = 3
_DEFAULT_ARXIV_INTERVAL_S = 3.1
_DEFAULT_MAX_EPRINT_BYTES = 20_971_520
_DEFAULT_MAX_PDF_BYTES = 15_728_640


def _parse_dotenv(dotenv_path: Path) -> dict[str, str]:
    if not dotenv_path.is_file():
        return {}
    loaded: dict[str, str] = {}
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        clean_key = key.strip()
        clean_val = value.strip().strip("'\"")
        if clean_key and clean_val:
            loaded[clean_key] = clean_val
    return loaded


def _pick(
    key: str,
    env: Mapping[str, str],
    dotenv_values: Mapping[str, str],
    fallback: str | None = None,
) -> str | None:
    for candidate in (key, key.lower()):
        val = env.get(candidate)
        if val is not None and val.strip():
            return val.strip()
    val = dotenv_values.get(key)
    if val is not None and val.strip():
        return val.strip()
    return fallback


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditSettings:
    """Validated runtime settings loaded at the application boundary.

    Example::

        env = {
            "HTTPS_PROXY": "http://127.0.0.1:8080",
            "SCHOLARLY_CONTACT_EMAIL": "lab@example.edu",
        }
        cfg = AuditSettings.from_mapping(
            env,
            venues_path=Path("config/venues.json"),
            require_proxy=True,
        )
        assert cfg.proxy_url == "http://127.0.0.1:8080"
    """

    venues_path: Path
    proxy_url: str | None
    contact_email: str
    openalex_base_url: str = _DEFAULT_OPENALEX_URL
    crossref_base_url: str = _DEFAULT_CROSSREF_URL
    datacite_base_url: str = _DEFAULT_DATACITE_URL
    arxiv_api_base_url: str = _DEFAULT_ARXIV_API_URL
    arxiv_eprint_base_url: str = _DEFAULT_ARXIV_EPRINT_URL
    arxiv_pdf_base_url: str = _DEFAULT_ARXIV_PDF_URL
    huggingface_base_url: str = _DEFAULT_HUGGINGFACE_URL
    github_api_base_url: str = _DEFAULT_GITHUB_API_URL
    orcid_public_base_url: str = _DEFAULT_ORCID_PUBLIC_URL
    semantic_scholar_base_url: str = _DEFAULT_S2_URL
    request_timeout_s: float = _DEFAULT_TIMEOUT_S
    crossref_max_concurrency: int = _DEFAULT_CROSSREF_CONCURRENCY
    arxiv_min_interval_s: float = _DEFAULT_ARXIV_INTERVAL_S
    max_eprint_bytes: int = _DEFAULT_MAX_EPRINT_BYTES
    max_pdf_bytes: int = _DEFAULT_MAX_PDF_BYTES
    openalex_api_key: str | None = None
    semantic_scholar_api_key: str | None = None
    github_token: str | None = None
    hf_token: str | None = None

    def __post_init__(self) -> None:
        if self.request_timeout_s <= 0:
            raise ConfigurationError("request_timeout_s must be positive")
        if self.crossref_max_concurrency < 1 or self.crossref_max_concurrency > 3:
            raise ConfigurationError("crossref_max_concurrency must be between 1 and 3")
        if self.arxiv_min_interval_s < 3.0:
            raise ConfigurationError("arxiv_min_interval_s must be >= 3.0 seconds")
        if self.max_eprint_bytes < 65_536:
            raise ConfigurationError("max_eprint_bytes must be >= 65536")
        if self.max_pdf_bytes < 65_536:
            raise ConfigurationError("max_pdf_bytes must be >= 65536")
        if "@" not in self.contact_email:
            raise ConfigurationError("contact_email must contain '@'")
        if self.proxy_url is not None and not (
            self.proxy_url.startswith("http://")
            or self.proxy_url.startswith("https://")
            or self.proxy_url.startswith("socks5://")
        ):
            raise ConfigurationError(
                "proxy_url must start with http://, https://, or socks5://"
            )

    @classmethod
    def from_env(
        cls,
        *,
        venues_path: Path | None = None,
        dotenv_path: Path | None = None,
        require_proxy: bool = True,
    ) -> AuditSettings:
        package_root = Path(__file__).resolve().parent.parent
        resolved_venues = venues_path or (package_root / "config" / "venues.json")
        resolved_dotenv = dotenv_path or (package_root / ".env")
        return cls.from_mapping(
            os.environ,
            venues_path=resolved_venues,
            dotenv_path=resolved_dotenv,
            require_proxy=require_proxy,
        )

    @classmethod
    def from_mapping(
        cls,
        env: Mapping[str, str],
        *,
        venues_path: Path,
        dotenv_path: Path | None = None,
        require_proxy: bool = True,
    ) -> AuditSettings:
        if not venues_path.is_file():
            raise ConfigurationError(f"venues registry not found at {venues_path}")
        dotenv_vals = _parse_dotenv(dotenv_path) if dotenv_path is not None else {}
        proxy_url = (
            _pick("HTTPS_PROXY", env, dotenv_vals)
            or _pick("HTTP_PROXY", env, dotenv_vals)
            or _pick("ALL_PROXY", env, dotenv_vals)
        )
        if require_proxy and not proxy_url:
            raise ConfigurationError(
                "No outbound HTTP proxy configured in HTTPS_PROXY/HTTP_PROXY/ALL_PROXY. "
                "Sniff the active local proxy port and pass it via environment variables."
            )
        try:
            timeout_s = float(
                _pick("REQUEST_TIMEOUT_S", env, dotenv_vals, str(_DEFAULT_TIMEOUT_S))
                or _DEFAULT_TIMEOUT_S
            )
            crossref_conc = int(
                _pick(
                    "CROSSREF_MAX_CONCURRENCY",
                    env,
                    dotenv_vals,
                    str(_DEFAULT_CROSSREF_CONCURRENCY),
                )
                or _DEFAULT_CROSSREF_CONCURRENCY
            )
            arxiv_interval = float(
                _pick("ARXIV_MIN_INTERVAL_S", env, dotenv_vals, str(_DEFAULT_ARXIV_INTERVAL_S))
                or _DEFAULT_ARXIV_INTERVAL_S
            )
            max_eprint = int(
                _pick("MAX_EPRINT_BYTES", env, dotenv_vals, str(_DEFAULT_MAX_EPRINT_BYTES))
                or _DEFAULT_MAX_EPRINT_BYTES
            )
            max_pdf = int(
                _pick("MAX_PDF_BYTES", env, dotenv_vals, str(_DEFAULT_MAX_PDF_BYTES))
                or _DEFAULT_MAX_PDF_BYTES
            )
        except ValueError as exc:
            raise ConfigurationError(f"Invalid numeric setting: {exc}") from exc

        return cls(
            venues_path=venues_path,
            proxy_url=proxy_url,
            contact_email=_pick(
                "SCHOLARLY_CONTACT_EMAIL", env, dotenv_vals, _DEFAULT_CONTACT_EMAIL
            )
            or _DEFAULT_CONTACT_EMAIL,
            openalex_base_url=(
                _pick("OPENALEX_BASE_URL", env, dotenv_vals, _DEFAULT_OPENALEX_URL)
                or _DEFAULT_OPENALEX_URL
            ).rstrip("/"),
            crossref_base_url=(
                _pick("CROSSREF_BASE_URL", env, dotenv_vals, _DEFAULT_CROSSREF_URL)
                or _DEFAULT_CROSSREF_URL
            ).rstrip("/"),
            datacite_base_url=(
                _pick("DATACITE_BASE_URL", env, dotenv_vals, _DEFAULT_DATACITE_URL)
                or _DEFAULT_DATACITE_URL
            ).rstrip("/"),
            arxiv_api_base_url=(
                _pick("ARXIV_API_BASE_URL", env, dotenv_vals, _DEFAULT_ARXIV_API_URL)
                or _DEFAULT_ARXIV_API_URL
            ),
            arxiv_eprint_base_url=(
                _pick("ARXIV_EPRINT_BASE_URL", env, dotenv_vals, _DEFAULT_ARXIV_EPRINT_URL)
                or _DEFAULT_ARXIV_EPRINT_URL
            ).rstrip("/"),
            arxiv_pdf_base_url=(
                _pick("ARXIV_PDF_BASE_URL", env, dotenv_vals, _DEFAULT_ARXIV_PDF_URL)
                or _DEFAULT_ARXIV_PDF_URL
            ).rstrip("/"),
            huggingface_base_url=(
                _pick("HUGGINGFACE_BASE_URL", env, dotenv_vals, _DEFAULT_HUGGINGFACE_URL)
                or _DEFAULT_HUGGINGFACE_URL
            ).rstrip("/"),
            github_api_base_url=(
                _pick("GITHUB_API_BASE_URL", env, dotenv_vals, _DEFAULT_GITHUB_API_URL)
                or _DEFAULT_GITHUB_API_URL
            ).rstrip("/"),
            orcid_public_base_url=(
                _pick("ORCID_PUBLIC_BASE_URL", env, dotenv_vals, _DEFAULT_ORCID_PUBLIC_URL)
                or _DEFAULT_ORCID_PUBLIC_URL
            ).rstrip("/"),
            semantic_scholar_base_url=(
                _pick("SEMANTIC_SCHOLAR_BASE_URL", env, dotenv_vals, _DEFAULT_S2_URL)
                or _DEFAULT_S2_URL
            ).rstrip("/"),
            request_timeout_s=timeout_s,
            crossref_max_concurrency=crossref_conc,
            arxiv_min_interval_s=arxiv_interval,
            max_eprint_bytes=max_eprint,
            max_pdf_bytes=max_pdf,
            openalex_api_key=_pick("OPENALEX_API_KEY", env, dotenv_vals),
            semantic_scholar_api_key=_pick("SEMANTIC_SCHOLAR_API_KEY", env, dotenv_vals),
            github_token=_pick("GITHUB_TOKEN", env, dotenv_vals),
            hf_token=_pick("HF_TOKEN", env, dotenv_vals),
        )
