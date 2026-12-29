"""Unit and boundary tests for AuditSettings boundary configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from paper_audit.base import ConfigurationError
from paper_audit.settings import AuditSettings


def _make_venues_file(tmp_path: Path) -> Path:
    venues = tmp_path / "venues.json"
    venues.write_text('{"venues": []}\n', encoding="utf-8")
    return venues


def test_settings_from_mapping_valid_proxy_and_defaults(tmp_path: Path) -> None:
    venues_path = _make_venues_file(tmp_path)
    settings = AuditSettings.from_mapping(
        {
            "HTTPS_PROXY": "http://127.0.0.1:8888",
            "SCHOLARLY_CONTACT_EMAIL": "repro-team@zjgsu.edu.cn",
            "OPENALEX_BASE_URL": "https://api.openalex.org/",
        },
        venues_path=venues_path,
        require_proxy=True,
    )
    assert settings.proxy_url == "http://127.0.0.1:8888"
    assert settings.contact_email == "repro-team@zjgsu.edu.cn"
    assert settings.openalex_base_url == "https://api.openalex.org"
    assert settings.crossref_max_concurrency == 3
    assert settings.arxiv_min_interval_s == pytest.approx(3.1)


@pytest.mark.parametrize(
    "proxy_value",
    [
        "http://127.0.0.1:8080",
        "https://proxy.internal.edu:8443",
        "socks5://127.0.0.1:1080",
    ],
)
def test_settings_accepts_supported_proxy_schemes(
    tmp_path: Path,
    proxy_value: str,
) -> None:
    venues_path = _make_venues_file(tmp_path)
    cfg = AuditSettings.from_mapping(
        {"ALL_PROXY": proxy_value},
        venues_path=venues_path,
        require_proxy=True,
    )
    assert cfg.proxy_url == proxy_value


def test_settings_rejects_missing_proxy_when_required(tmp_path: Path) -> None:
    venues_path = _make_venues_file(tmp_path)
    with pytest.raises(ConfigurationError, match="No outbound HTTP proxy configured"):
        AuditSettings.from_mapping(
            {},
            venues_path=venues_path,
            require_proxy=True,
        )


def test_settings_allows_absent_proxy_when_not_required(tmp_path: Path) -> None:
    venues_path = _make_venues_file(tmp_path)
    cfg = AuditSettings.from_mapping(
        {},
        venues_path=venues_path,
        require_proxy=False,
    )
    assert cfg.proxy_url is None


@pytest.mark.parametrize(
    "bad_proxy",
    [
        "127.0.0.1:8080",
        "ftp://127.0.0.1:21",
        "socks4://127.0.0.1:1080",
    ],
)
def test_settings_rejects_invalid_proxy_scheme(
    tmp_path: Path,
    bad_proxy: str,
) -> None:
    venues_path = _make_venues_file(tmp_path)
    with pytest.raises(ConfigurationError, match="proxy_url must start with"):
        AuditSettings.from_mapping(
            {"HTTPS_PROXY": bad_proxy},
            venues_path=venues_path,
            require_proxy=True,
        )


def test_settings_rejects_missing_venues_registry(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.json"
    with pytest.raises(ConfigurationError, match="venues registry not found"):
        AuditSettings.from_mapping(
            {"HTTPS_PROXY": "http://127.0.0.1:8080"},
            venues_path=missing_path,
            require_proxy=True,
        )


@pytest.mark.parametrize(
    ("overrides", "error_fragment"),
    [
        ({"REQUEST_TIMEOUT_S": "0"}, "request_timeout_s must be positive"),
        ({"REQUEST_TIMEOUT_S": "-5"}, "request_timeout_s must be positive"),
        ({"CROSSREF_MAX_CONCURRENCY": "0"}, "crossref_max_concurrency must be between 1 and 3"),
        ({"CROSSREF_MAX_CONCURRENCY": "4"}, "crossref_max_concurrency must be between 1 and 3"),
        ({"ARXIV_MIN_INTERVAL_S": "2.5"}, "arxiv_min_interval_s must be >= 3.0"),
        ({"MAX_EPRINT_BYTES": "1024"}, "max_eprint_bytes must be >= 65536"),
        ({"MAX_PDF_BYTES": "4096"}, "max_pdf_bytes must be >= 65536"),
        ({"REQUEST_TIMEOUT_S": "not-a-float"}, "Invalid numeric setting"),
        ({"SCHOLARLY_CONTACT_EMAIL": "invalid_email_no_at"}, "contact_email must contain '@'"),
    ],
)
def test_settings_enforces_numeric_and_email_bounds(
    tmp_path: Path,
    overrides: dict[str, str],
    error_fragment: str,
) -> None:
    venues_path = _make_venues_file(tmp_path)
    env = {"HTTPS_PROXY": "http://127.0.0.1:8080", **overrides}
    with pytest.raises(ConfigurationError, match=error_fragment):
        AuditSettings.from_mapping(env, venues_path=venues_path, require_proxy=True)


def test_settings_parses_dotenv_and_env_precedence(tmp_path: Path) -> None:
    venues_path = _make_venues_file(tmp_path)
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "\n".join(
            [
                "# Boundary dotenv fixture",
                "",
                "HTTP_PROXY='http://127.0.0.1:9000'",
                'SCHOLARLY_CONTACT_EMAIL="dotenv-lab@univ.ac.uk"',
                "CROSSREF_MAX_CONCURRENCY=2",
                "ARXIV_MIN_INTERVAL_S=3.5",
                "OPENALEX_API_KEY='oa_secret_token'",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    from_dotenv = AuditSettings.from_mapping(
        {},
        venues_path=venues_path,
        dotenv_path=dotenv_file,
        require_proxy=True,
    )
    assert from_dotenv.proxy_url == "http://127.0.0.1:9000"
    assert from_dotenv.contact_email == "dotenv-lab@univ.ac.uk"
    assert from_dotenv.crossref_max_concurrency == 2
    assert from_dotenv.arxiv_min_interval_s == pytest.approx(3.5)
    assert from_dotenv.openalex_api_key == "oa_secret_token"

    overridden = AuditSettings.from_mapping(
        {"https_proxy": "http://127.0.0.1:9999"},
        venues_path=venues_path,
        dotenv_path=dotenv_file,
        require_proxy=True,
    )
    assert overridden.proxy_url == "http://127.0.0.1:9999"
