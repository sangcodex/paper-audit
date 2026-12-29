"""Deterministic Gate A (thesis exclusion) and Gate B (top-venue main-track) engine.

Implements three-layer thesis/dissertation rejection (structured API types,
repository URLs/DOIs, and PDF first-3-pages bilingual cover checks) followed by
workshop/companion/findings separation and positive top-venue main-track or
journal-hosted conference track verification loaded from ``config/venues.json``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import io
import json
from pathlib import Path
import re

from pypdf import PdfReader

from paper_audit.base import (
    ConfigurationError,
    GateDecision,
    GateSignal,
    GateVerdict,
    WorkLocation,
    WorkRecord,
)
from paper_audit.providers.base import (
    as_dict,
    as_list,
    as_str,
    normalize_doi,
    normalize_openalex_id,
)

# Layer 1 & Layer 3 bilingual thesis phrase patterns.
# Chinese phrases are encoded via \uXXXX escapes so Python source remains 100% ASCII:
# - \u672c\u79d1\u6bd5\u4e1a\u8bba\u6587 : Undergraduate graduation thesis
# - \u672c\u79d1\u6bd5\u4e1a\u8bbe\u8ba1 : Undergraduate graduation design/project
# - \u672c\u79d1\u751f\u6bd5\u4e1a\u8bba\u6587 / \u8bbe\u8ba1 : Undergraduate student thesis/project
# - \u5b66\u58eb\u5b66\u4f4d\u8bba\u6587 : Bachelor's degree thesis
# - \u6bd5\u4e1a\u8bbe\u8ba1(\u8bba\u6587) / \u6bd5\u4e1a\u8bba\u6587(\u8bbe\u8ba1) : Graduation project (thesis)
# - \u7855\u58eb\u5b66\u4f4d\u8bba\u6587 : Master's degree thesis
# - \u7855\u58eb\u4e13\u4e1a\u5b66\u4f4d\u8bba\u6587 : Professional Master's degree thesis
# - \u5de5\u7a0b\u7855\u58eb\u5b66\u4f4d\u8bba\u6587 : Master of Engineering thesis
# - \u7855\u58eb\u7814\u7a76\u751f\u5b66\u4f4d\u8bba\u6587 : Master graduate degree thesis
# - \u7855\u58eb\u6bd5\u4e1a\u8bba\u6587 : Master's graduation thesis
# - \u535a\u58eb\u5b66\u4f4d\u8bba\u6587 : Doctoral degree thesis
# - \u535a\u58eb\u7814\u7a76\u751f\u5b66\u4f4d\u8bba\u6587 : Doctoral graduate degree thesis
# - \u535a\u58eb\u4e13\u4e1a\u5b66\u4f4d\u8bba\u6587 : Professional Doctoral thesis
# - \u535a\u58eb\u6bd5\u4e1a\u8bba\u6587 : Doctoral graduation thesis
# - \u535a\u58eb\u540e\u51fa\u7ad9\u62a5\u544a : Postdoctoral exit report
# - \u5b66\u4f4d\u8bba\u6587\u72ec\u521b\u6027\u58f0\u660e / \u539f\u521b\u6027\u58f0\u660e : Thesis originality statement
# - \u5b66\u4f4d\u8bba\u6587\u7248\u6743\u4f7f\u7528\u6388\u6743\u4e66 : Thesis copyright authorization
_ZH_THESIS_PHRASES = (
    "\u672c\u79d1\u6bd5\u4e1a\u8bba\u6587",
    "\u672c\u79d1\u6bd5\u4e1a\u8bbe\u8ba1",
    "\u672c\u79d1\u751f\u6bd5\u4e1a\u8bba\u6587",
    "\u672c\u79d1\u751f\u6bd5\u4e1a\u8bbe\u8ba1",
    "\u5b66\u58eb\u5b66\u4f4d\u8bba\u6587",
    "\u6bd5\u4e1a\u8bbe\u8ba1\uff08\u8bba\u6587\uff09",
    "\u6bd5\u4e1a\u8bbe\u8ba1(\u8bba\u6587)",
    "\u6bd5\u4e1a\u8bba\u6587\uff08\u8bbe\u8ba1\uff09",
    "\u6bd5\u4e1a\u8bba\u6587(\u8bbe\u8ba1)",
    "\u7855\u58eb\u5b66\u4f4d\u8bba\u6587",
    "\u7855\u58eb\u4e13\u4e1a\u5b66\u4f4d\u8bba\u6587",
    "\u5de5\u7a0b\u7855\u58eb\u5b66\u4f4d\u8bba\u6587",
    "\u7855\u58eb\u7814\u7a76\u751f\u5b66\u4f4d\u8bba\u6587",
    "\u7855\u58eb\u6bd5\u4e1a\u8bba\u6587",
    "\u535a\u58eb\u5b66\u4f4d\u8bba\u6587",
    "\u535a\u58eb\u7814\u7a76\u751f\u5b66\u4f4d\u8bba\u6587",
    "\u535a\u58eb\u4e13\u4e1a\u5b66\u4f4d\u8bba\u6587",
    "\u535a\u58eb\u6bd5\u4e1a\u8bba\u6587",
    "\u535a\u58eb\u540e\u51fa\u7ad9\u62a5\u544a",
    "\u5b66\u4f4d\u8bba\u6587\u72ec\u521b\u6027\u58f0\u660e",
    "\u5b66\u4f4d\u8bba\u6587\u539f\u521b\u6027\u58f0\u660e",
    "\u5b66\u4f4d\u8bba\u6587\u7248\u6743\u4f7f\u7528\u6388\u6743\u4e66",
)

# Chinese thesis cover metadata table slots (>= 3 co-occurring on pages 1-3):
# school code, classification number, security level, student ID, thesis advisor,
# degree level applied, academic major, professional degree category, training unit,
# submission date, defense date, degree-granting institution, defense chair.
_ZH_COVER_SLOTS = (
    "\u5b66\u6821\u4ee3\u7801",
    "\u5206\u7c7b\u53f7",
    "\u5bc6\u7ea7",
    "\u5b66\u53f7",
    "\u6307\u5bfc\u6559\u5e08",
    "\u7533\u8bf7\u5b66\u4f4d\u7ea7\u522b",
    "\u5b66\u79d1\u4e13\u4e1a",
    "\u4e13\u4e1a\u5b66\u4f4d\u7c7b\u522b",
    "\u57f9\u517b\u5355\u4f4d",
    "\u8bba\u6587\u63d0\u4ea4\u65e5\u671f",
    "\u8bba\u6587\u7b54\u8fa9\u65e5\u671f",
    "\u5b66\u4f4d\u6388\u4e88\u5355\u4f4d",
    "\u7b54\u8fa9\u59d4\u5458\u4f1a\u4e3b\u5e2d",
)

_EN_THESIS_METADATA_RE = re.compile(
    r"(?i)\b("
    r"ph\.?d\.?\s*(?:thesis|dissertation)|"
    r"doctoral\s+(?:thesis|dissertation)|"
    r"master'?s?\s+(?:thesis|dissertation)|"
    r"m\.?s\.?c?\.?\s+thesis|"
    r"m\.?eng\.?\s+thesis|"
    r"m\.?phil\.?\s+thesis|"
    r"bachelor'?s?\s+(?:thesis|dissertation)|"
    r"b\.?s\.?c?\.?\s+thesis|"
    r"b\.?eng\.?\s+thesis|"
    r"undergraduate\s+(?:thesis|dissertation)|"
    r"senior\s+honors\s+thesis|"
    r"diploma\s+thesis|"
    r"licentiate\s+thesis|"
    r"habilitationsschrift"
    r")\b"
)

_EN_COVER_THESIS_RE = re.compile(
    r"(?i)("
    r"submitted\s+in\s+partial\s+fulfill?ment\s+of\s+the\s+requirements\s+for\s+the\s+degree\s+of|"
    r"a\s+(?:dissertation|thesis)\s+submitted\s+to\s+the\s+(?:faculty|graduate|department|school)|"
    r"(?:thesis|dissertation)\s+committee\s*:|"
    r"approved\s+by\s+supervisory\s+committee"
    r")"
)

_THESIS_URL_OR_DOI_RE = re.compile(
    r"(?i)("
    r"(?:dbcode|dbname)=(?:cmfd|cdfd|cdmd)[a-z0-9_]*\b|"
    r"cnki\.net/.*/cdmd/|"
    r"\.nh(?:$|[?#])|"
    r"wanfangdata\.com\.cn/thesis/|"
    r"_type=degree\b|"
    r"proquest\.com/(?:openview|docview)/.*(?:pqdt|dissertation|thesis)|"
    r"pqdtopen\.proquest\.com|"
    r"ethos\.bl\.uk|"
    r"theses\.fr/|"
    r"tel\.archives-ouvertes\.fr/|"
    r"dumas\.ccsd\.cnrs\.fr/|"
    r"oatd\.org/|"
    r"ndltd\.ncl\.edu\.tw|"
    r"/(?:etd|dissertations)/|"
    r"^10\.\d+/.*\b(?:chula\.the|ddlp)\b"
    r")"
)

_WORKSHOP_OR_COMPANION_RE = re.compile(
    r"(?i)("
    r"\bworkshops?\b|"
    r"\b(?:cvprw|iccvw|eccvw|iclrw|neuripsw|nips\s*workshop|aaaiw|aclw)\b|"
    r"\bcompanion\b|"
    r"\badjunct\b|"
    r"\btutorials?\b|"
    r"\btutorial\s+abstracts?\b|"
    r"\bsystem\s+demonstrations?\b|"
    r"\bdemo(?:nstration)?s?\s+track\b|"
    r"\bvolume\s+4\s*:\s*student\s+research\s+workshop\b|"
    r"\bstudent\s+research\s+workshop\b|"
    r"\bstudent\s+abstract(?:s)?\b|"
    r"\bdoctoral\s+consortium\b|"
    r"\bextended\s+abstracts?\b|"
    r"\blate[- ]breaking\b|"
    r"\btiny\s+papers?\b"
    r")"
)

_WORKSHOP_DOI_URL_RE = re.compile(
    r"(?i)("
    r"^10\.1109/(?:cvprw|iccvw)\d*\.|"
    r"^10\.18653/v1/\d{4}\.[a-z0-9-]+-(?:srw|demos?|tutorials?|workshop)\.\d+$|"
    r"aclanthology\.org/\d{4}\.[a-z0-9-]+-(?:srw|demos?|tutorials?|workshop)\.\d+|"
    r"openaccess\.thecvf\.com/content/[^/]+/workshops/"
    r")"
)

_FINDINGS_RE = re.compile(
    r"(?i)("
    r"^10\.18653/v1/\d{4}\.findings-[a-z0-9]+\.\d+$|"
    r"aclanthology\.org/\d{4}\.findings-[a-z0-9]+\.\d+|"
    r"\bfindings\s+of\s+the\s+association\s+for\s+computational\s+linguistics\b"
    r")"
)

_PREPRINT_VENUE_RE = re.compile(
    r"(?i)^("
    r"arxiv(?:\s*\(cornell\s+university\))?|"
    r"corr|"
    r"biorxiv|"
    r"medrxiv|"
    r"chemrxiv|"
    r"ssrn(?:\s+electronic\s+journal)?|"
    r"research\s+square|"
    r"hal|"
    r"preprints?(?:\.org)?|"
    r"submitted\s+to\b.*|"
    r"under\s+review\b.*"
    r")$"
)

_REFERENCES_HEADING_RE = re.compile(
    r"(?im)^\s*(?:\d+\.?\s*|[ivx]+\.?\s*)?(?:references|bibliography|author\s+biographies)\s*$"
)
_PAPER_BODY_START_RE = re.compile(
    r"(?im)^\s*(?:abstract|1\.?\s+introduction)\s*$"
)
_CJK_INTERSPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])[ \t]+(?=[\u4e00-\u9fff])")

# Lookalike lower-tier conference source IDs that must return REJECT_NON_TOP_VENUE
# rather than REJECT_WORKSHOP_OR_COMPANION (ICMLA and AIIDE).
_LOOKALIKE_NON_TOP_SOURCE_IDS = frozenset({"S4306419645", "S4387284112"})


@dataclass(frozen=True, slots=True, kw_only=True)
class _JournalTrackRule:
    openalex_source_ids: frozenset[str]
    issns: frozenset[str]
    container_names: frozenset[str]
    issues: frozenset[str]


@dataclass(frozen=True, slots=True, kw_only=True)
class _VenueRule:
    canonical: str
    domain: str
    openalex_source_ids: frozenset[str]
    exact_names: frozenset[str]
    doi_patterns: tuple[re.Pattern[str], ...]
    url_patterns: tuple[re.Pattern[str], ...]
    dblp_prefixes: tuple[str, ...]
    journal_track: _JournalTrackRule | None = None


def _normalize_venue_string(raw: str | None) -> str:
    if not raw:
        return ""
    text = raw.lower().strip()
    if "/" in text and "proceedings" in text:
        # OpenAlex CVPR display_name repeats ".../Proceedings - ..."
        text = text.split("/", 1)[0].strip()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"\b(?:19|20)\d{2}\b", " ", text)
    text = re.sub(r"\b\d+(?:st|nd|rd|th)\b", " ", text)
    text = re.sub(r"[^a-z0-9&+\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    for prefix in (
        "proceedings of the conference ",
        "proceedings of the ",
        "proceedings ",
        "annual ",
    ):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    if text.endswith(" meeting"):
        text = text[: -len(" meeting")].strip()
    if text.endswith(" conference proceedings"):
        text = text[: -len(" proceedings")].strip()
    text = re.sub(r"\b\d+\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _collapse_cjk_spaces(text: str) -> str:
    prev = text
    while True:
        updated = _CJK_INTERSPACE_RE.sub("", prev)
        if updated == prev:
            return updated
        prev = updated


def _extract_cover_region(
    page_text: str,
    *,
    page_index: int,
    page1_has_article_body: bool,
) -> str:
    if page_index >= 1 and page1_has_article_body:
        # Coverless conference/journal paper whose body already began on page 1:
        # pages 2-3 are Related Work / Method prose, not thesis cover/title pages.
        return ""
    truncated = page_text
    ref_match = _REFERENCES_HEADING_RE.search(truncated)
    if ref_match:
        truncated = truncated[: ref_match.start()]
    if page_index == 0:
        body_match = _PAPER_BODY_START_RE.search(truncated)
        if body_match:
            truncated = truncated[: body_match.start()]
    return _collapse_cjk_spaces(truncated)


def merge_work_records(primary: WorkRecord, secondary: WorkRecord) -> WorkRecord:
    """Combine complementary fields from two WorkRecord objects for the same paper."""
    merged_locs = list(primary.locations)
    for loc in secondary.locations:
        if loc not in merged_locs:
            merged_locs.append(loc)
    work_type = primary.work_type
    if (not work_type or work_type in {"preprint", "posted-content", "other"}) and secondary.work_type:
        work_type = secondary.work_type
    elif secondary.work_type == "dissertation":
        work_type = "dissertation"

    venue_name = primary.venue_name
    if (not venue_name or _PREPRINT_VENUE_RE.match(venue_name)) and secondary.venue_name:
        venue_name = secondary.venue_name

    return WorkRecord(
        title=primary.title if primary.title and primary.title != primary.doi else secondary.title,
        openalex_id=primary.openalex_id or secondary.openalex_id,
        doi=primary.doi or secondary.doi,
        arxiv_id=primary.arxiv_id or secondary.arxiv_id,
        dblp_key=primary.dblp_key or secondary.dblp_key,
        s2_paper_id=primary.s2_paper_id or secondary.s2_paper_id,
        publication_year=primary.publication_year or secondary.publication_year,
        work_type=work_type,
        bibtex_type=primary.bibtex_type or secondary.bibtex_type,
        venue_name=venue_name,
        volume=primary.volume or secondary.volume,
        issue=primary.issue or secondary.issue,
        arxiv_comment=primary.arxiv_comment or secondary.arxiv_comment,
        abstract_text=primary.abstract_text or secondary.abstract_text,
        cited_by_count=max(primary.cited_by_count, secondary.cited_by_count),
        authors=primary.authors or secondary.authors,
        locations=tuple(merged_locs),
        referenced_work_ids=primary.referenced_work_ids or secondary.referenced_work_ids,
        related_work_ids=primary.related_work_ids or secondary.related_work_ids,
        cited_by_api_url=primary.cited_by_api_url or secondary.cited_by_api_url,
    )


class VenueThesisGate:
    """Multi-signal thesis rejection and top-venue main-track admissibility gate.

    Example::

        from pathlib import Path
        from paper_audit.base import GateVerdict, WorkLocation, WorkRecord
        from paper_audit.gate import VenueThesisGate

        gate = VenueThesisGate.from_json(Path("config/venues.json"))
        cvpr_paper = WorkRecord(
            title="Video-Based Human Pose Regression via Decoupled Space-Time Aggregation",
            doi="10.1109/cvpr52733.2024.00103",
            publication_year=2024,
            work_type="conference-paper",
            locations=(WorkLocation(source_id="S4210176548", source_name="CVPR"),),
        )
        decision = gate.evaluate(cvpr_paper)
        assert decision.verdict is GateVerdict.ACCEPT_TOP_VENUE
        assert decision.canonical_venue == "CVPR"
    """

    def __init__(
        self,
        *,
        venues: Sequence[_VenueRule],
        negative_workshop_source_ids: frozenset[str],
        findings_source_ids: frozenset[str],
        allow_workshops: bool = False,
        allow_findings: bool = False,
        allow_journal_hosted_conference_tracks: bool = True,
    ) -> None:
        if not venues:
            raise ConfigurationError("VenueThesisGate requires at least one venue rule")
        self._venues = tuple(venues)
        self._negative_workshop_source_ids = negative_workshop_source_ids
        self._findings_source_ids = findings_source_ids
        self._allow_workshops = allow_workshops
        self._allow_findings = allow_findings
        self._allow_journal_tracks = allow_journal_hosted_conference_tracks

    @classmethod
    def from_json(
        cls,
        venues_path: Path,
        *,
        allow_workshops: bool | None = None,
        allow_findings: bool | None = None,
    ) -> VenueThesisGate:
        if not venues_path.is_file():
            raise ConfigurationError(f"Venues configuration file not found: {venues_path}")
        try:
            raw = json.loads(venues_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"Failed to parse {venues_path}: {exc}") from exc

        root = as_dict(raw)
        policy = as_dict(root.get("policy"))
        parsed_venues: list[_VenueRule] = []
        for item in as_list(root.get("venues")):
            vd = as_dict(item)
            canonical = as_str(vd.get("canonical"))
            if not canonical:
                continue
            jt_dict = as_dict(vd.get("journal_track"))
            jt_rule: _JournalTrackRule | None = None
            if jt_dict:
                jt_rule = _JournalTrackRule(
                    openalex_source_ids=frozenset(
                        sid
                        for s in as_list(jt_dict.get("openalex_source_ids"))
                        if (sid := normalize_openalex_id(as_str(s))) is not None
                    ),
                    issns=frozenset(
                        issn.upper()
                        for s in as_list(jt_dict.get("issns"))
                        if (issn := as_str(s)) is not None
                    ),
                    container_names=frozenset(
                        _normalize_venue_string(cname)
                        for s in as_list(jt_dict.get("container_names"))
                        if (cname := as_str(s)) is not None
                    ),
                    issues=frozenset(
                        iss.upper()
                        for s in as_list(jt_dict.get("issues"))
                        if (iss := as_str(s)) is not None
                    ),
                )
            parsed_venues.append(
                _VenueRule(
                    canonical=canonical,
                    domain=as_str(vd.get("domain")) or "Computer Science",
                    openalex_source_ids=frozenset(
                        sid
                        for s in as_list(vd.get("openalex_source_ids"))
                        if (sid := normalize_openalex_id(as_str(s))) is not None
                    ),
                    exact_names=frozenset(
                        _normalize_venue_string(ename)
                        for s in as_list(vd.get("exact_names"))
                        if (ename := as_str(s)) is not None
                    ),
                    doi_patterns=tuple(
                        re.compile(pat, re.IGNORECASE)
                        for s in as_list(vd.get("doi_patterns"))
                        if (pat := as_str(s)) is not None
                    ),
                    url_patterns=tuple(
                        re.compile(pat, re.IGNORECASE)
                        for s in as_list(vd.get("url_patterns"))
                        if (pat := as_str(s)) is not None
                    ),
                    dblp_prefixes=tuple(
                        pref.lower()
                        for s in as_list(vd.get("dblp_prefixes"))
                        if (pref := as_str(s)) is not None
                    ),
                    journal_track=jt_rule,
                )
            )

        neg_ids = frozenset(
            sid
            for s in as_list(root.get("negative_workshop_source_ids"))
            if (sid := normalize_openalex_id(as_str(s))) is not None
        )
        findings_ids = frozenset(
            sid
            for s in as_list(root.get("findings_source_ids"))
            if (sid := normalize_openalex_id(as_str(s))) is not None
        )
        return cls(
            venues=parsed_venues,
            negative_workshop_source_ids=neg_ids,
            findings_source_ids=findings_ids,
            allow_workshops=(
                bool(policy.get("allow_workshops", False))
                if allow_workshops is None
                else allow_workshops
            ),
            allow_findings=(
                bool(policy.get("allow_findings", False))
                if allow_findings is None
                else allow_findings
            ),
            allow_journal_hosted_conference_tracks=bool(
                policy.get("allow_journal_hosted_conference_tracks", True)
            ),
        )

    @staticmethod
    def extract_pdf_first_pages(
        pdf_source: bytes | Path,
        *,
        max_pages: int = 3,
    ) -> tuple[str, ...]:
        stream: io.BytesIO | Path
        if isinstance(pdf_source, (bytes, bytearray)):
            stream = io.BytesIO(pdf_source)
        else:
            stream = pdf_source
        reader = PdfReader(stream)
        pages: list[str] = []
        for page in reader.pages[: max(max_pages, 1)]:
            pages.append(page.extract_text() or "")
        return tuple(pages)

    def evaluate(
        self,
        work: WorkRecord,
        *,
        pdf_pages_text: Sequence[str] = (),
        raw_url: str | None = None,
        allow_workshops: bool | None = None,
        allow_findings: bool | None = None,
    ) -> GateDecision:
        eff_workshops = (
            self._allow_workshops if allow_workshops is None else allow_workshops
        )
        eff_findings = self._allow_findings if allow_findings is None else allow_findings
        clean_doi = normalize_doi(work.doi)

        # --- Step 1: Gate A (Strict Bachelor / Master / PhD Thesis Exclusion) ---
        thesis_signals = self._detect_thesis_signals(
            work,
            clean_doi=clean_doi,
            pdf_pages_text=pdf_pages_text,
            raw_url=raw_url,
        )
        if thesis_signals:
            return GateDecision(
                verdict=GateVerdict.REJECT_THESIS,
                publication_year=work.publication_year,
                signals=thesis_signals,
            )

        # --- Step 2: Workshop / Companion / Demo / Tutorial / SRW Separation ---
        workshop_signals = self._detect_workshop_signals(
            work,
            clean_doi=clean_doi,
            raw_url=raw_url,
        )
        if workshop_signals and not eff_workshops:
            return GateDecision(
                verdict=GateVerdict.REJECT_WORKSHOP_OR_COMPANION,
                publication_year=work.publication_year,
                track="workshop_or_companion",
                signals=workshop_signals,
            )

        # --- Step 3: Findings Track Separation (ACL / EMNLP / NAACL) ---
        findings_signals = self._detect_findings_signals(
            work,
            clean_doi=clean_doi,
            raw_url=raw_url,
        )
        if findings_signals:
            if not eff_findings:
                return GateDecision(
                    verdict=GateVerdict.REJECT_FINDINGS_TRACK,
                    publication_year=work.publication_year,
                    track="findings",
                    signals=findings_signals,
                )
            return GateDecision(
                verdict=GateVerdict.ACCEPT_TOP_VENUE,
                canonical_venue="Findings (ACL/EMNLP/NAACL)",
                publication_year=work.publication_year,
                track="findings",
                signals=findings_signals,
            )

        # --- Step 4: Positive Top-Venue Main-Track & Journal-Track Verification ---
        positive = self._match_top_venue(
            work,
            clean_doi=clean_doi,
            raw_url=raw_url,
            has_workshop_signal=bool(workshop_signals),
        )
        if positive is not None:
            return positive

        # --- Step 5: Unaccepted Preprint vs Non-Top-Venue Rejection ---
        preprint_signals = self._detect_unaccepted_preprint(work, clean_doi=clean_doi)
        if preprint_signals:
            return GateDecision(
                verdict=GateVerdict.REJECT_UNACCEPTED_PREPRINT,
                publication_year=work.publication_year,
                track="preprint",
                signals=preprint_signals,
            )

        return GateDecision(
            verdict=GateVerdict.REJECT_NON_TOP_VENUE,
            publication_year=work.publication_year,
            signals=(
                GateSignal(
                    source="gate",
                    field_name="venue_name",
                    matched_value=work.venue_name or "unknown",
                    rule_id="gate_b.not_in_top_venue_allowlist",
                ),
            ),
        )

    def _detect_thesis_signals(
        self,
        work: WorkRecord,
        *,
        clean_doi: str | None,
        pdf_pages_text: Sequence[str],
        raw_url: str | None,
    ) -> tuple[GateSignal, ...]:
        signals: list[GateSignal] = []
        thesis_types = {
            "dissertation",
            "thesis",
            "phdthesis",
            "mastersthesis",
            "bachelorsthesis",
        }
        if work.work_type and work.work_type.lower() in thesis_types:
            signals.append(
                GateSignal(
                    source="metadata",
                    field_name="work_type",
                    matched_value=work.work_type,
                    rule_id="gate_a.work_type_dissertation",
                )
            )
        for loc in work.locations:
            for field_name, val in (("raw_type", loc.raw_type), ("source_type", loc.source_type)):
                if val and val.lower() in thesis_types:
                    signals.append(
                        GateSignal(
                            source="location",
                            field_name=field_name,
                            matched_value=val,
                            rule_id="gate_a.location_dissertation",
                        )
                    )
        if work.bibtex_type and work.bibtex_type.lower().lstrip("@") in thesis_types:
            signals.append(
                GateSignal(
                    source="bibtex",
                    field_name="bibtex_type",
                    matched_value=work.bibtex_type,
                    rule_id="gate_a.bibtex_thesis",
                )
            )
        if work.dblp_key and work.dblp_key.lower().startswith(("phd/", "ms/")):
            signals.append(
                GateSignal(
                    source="dblp",
                    field_name="dblp_key",
                    matched_value=work.dblp_key,
                    rule_id="gate_a.dblp_thesis_prefix",
                )
            )

        for fname, text_val in (
            ("arxiv_comment", work.arxiv_comment),
            ("venue_name", work.venue_name),
            ("title", work.title),
        ):
            if not text_val:
                continue
            collapsed = _collapse_cjk_spaces(text_val)
            en_match = _EN_THESIS_METADATA_RE.search(collapsed)
            if en_match:
                signals.append(
                    GateSignal(
                        source="metadata",
                        field_name=fname,
                        matched_value=en_match.group(0),
                        rule_id="gate_a.metadata_thesis_phrase",
                    )
                )
            for zh_phrase in _ZH_THESIS_PHRASES:
                if zh_phrase in collapsed:
                    signals.append(
                        GateSignal(
                            source="metadata",
                            field_name=fname,
                            matched_value=zh_phrase,
                            rule_id="gate_a.metadata_zh_thesis_phrase",
                        )
                    )
                    break

        candidate_urls: list[tuple[str, str]] = []
        if raw_url:
            candidate_urls.append(("raw_url", raw_url))
        if clean_doi:
            candidate_urls.append(("doi", clean_doi))
        for loc in work.locations:
            if loc.landing_page_url:
                candidate_urls.append(("landing_page_url", loc.landing_page_url))
            if loc.pdf_url:
                candidate_urls.append(("pdf_url", loc.pdf_url))
        for fname, uval in candidate_urls:
            m = _THESIS_URL_OR_DOI_RE.search(uval)
            if m:
                signals.append(
                    GateSignal(
                        source="identifier",
                        field_name=fname,
                        matched_value=m.group(0),
                        rule_id="gate_a.thesis_repository_url_or_doi",
                    )
                )

        # Layer 3: PDF cover / first-3-pages inspection (isolated from References/Bios).
        matched_slots: set[str] = set()
        page1_has_body = bool(
            pdf_pages_text and _PAPER_BODY_START_RE.search(pdf_pages_text[0])
        )
        for idx, page_raw in enumerate(pdf_pages_text[:3]):
            if not page_raw:
                continue
            region = _extract_cover_region(
                page_raw,
                page_index=idx,
                page1_has_article_body=page1_has_body,
            )
            if not region:
                continue
            en_cov = _EN_COVER_THESIS_RE.search(region) or _EN_THESIS_METADATA_RE.search(region)
            if en_cov:
                signals.append(
                    GateSignal(
                        source="pdf_cover",
                        field_name=f"page_{idx + 1}",
                        matched_value=en_cov.group(0),
                        rule_id="gate_a.pdf_cover_en_thesis",
                    )
                )
            for zh_phrase in _ZH_THESIS_PHRASES:
                if zh_phrase in region:
                    signals.append(
                        GateSignal(
                            source="pdf_cover",
                            field_name=f"page_{idx + 1}",
                            matched_value=zh_phrase,
                            rule_id="gate_a.pdf_cover_zh_thesis",
                        )
                    )
                    break
            for slot in _ZH_COVER_SLOTS:
                if slot in region:
                    matched_slots.add(slot)
            if re.search(r"\bUDC\b", region):
                matched_slots.add("UDC")

        if len(matched_slots) >= 3:
            signals.append(
                GateSignal(
                    source="pdf_cover",
                    field_name="pages_1_to_3_slots",
                    matched_value=",".join(sorted(matched_slots)),
                    rule_id="gate_a.pdf_cover_slot_cooccurrence",
                )
            )
        return tuple(signals)

    def _detect_workshop_signals(
        self,
        work: WorkRecord,
        *,
        clean_doi: str | None,
        raw_url: str | None,
    ) -> tuple[GateSignal, ...]:
        signals: list[GateSignal] = []
        workshop_source_ids = (
            self._negative_workshop_source_ids - _LOOKALIKE_NON_TOP_SOURCE_IDS
        )
        for loc in work.locations:
            sid = normalize_openalex_id(loc.source_id)
            if sid and sid in workshop_source_ids:
                signals.append(
                    GateSignal(
                        source="openalex",
                        field_name="source_id",
                        matched_value=sid,
                        rule_id="gate_b.negative_workshop_source_id",
                    )
                )
            if loc.source_name:
                wm = _WORKSHOP_OR_COMPANION_RE.search(loc.source_name)
                if wm:
                    signals.append(
                        GateSignal(
                            source="location",
                            field_name="source_name",
                            matched_value=wm.group(0),
                            rule_id="gate_b.workshop_or_companion_token",
                        )
                    )
            for ufield, uval in (
                ("landing_page_url", loc.landing_page_url),
                ("pdf_url", loc.pdf_url),
            ):
                if uval and (um := _WORKSHOP_DOI_URL_RE.search(uval)):
                    signals.append(
                        GateSignal(
                            source="location",
                            field_name=ufield,
                            matched_value=um.group(0),
                            rule_id="gate_b.workshop_url_pattern",
                        )
                    )

        if work.venue_name:
            wm = _WORKSHOP_OR_COMPANION_RE.search(work.venue_name)
            if wm:
                signals.append(
                    GateSignal(
                        source="metadata",
                        field_name="venue_name",
                        matched_value=wm.group(0),
                        rule_id="gate_b.workshop_venue_token",
                    )
                )
        if clean_doi and (dm := _WORKSHOP_DOI_URL_RE.search(clean_doi)):
            signals.append(
                GateSignal(
                    source="metadata",
                    field_name="doi",
                    matched_value=dm.group(0),
                    rule_id="gate_b.workshop_doi_pattern",
                )
            )
        if raw_url and (rm := _WORKSHOP_DOI_URL_RE.search(raw_url)):
            signals.append(
                GateSignal(
                    source="input",
                    field_name="raw_url",
                    matched_value=rm.group(0),
                    rule_id="gate_b.workshop_url_pattern",
                )
            )
        return tuple(signals)

    def _detect_findings_signals(
        self,
        work: WorkRecord,
        *,
        clean_doi: str | None,
        raw_url: str | None,
    ) -> tuple[GateSignal, ...]:
        signals: list[GateSignal] = []
        for loc in work.locations:
            sid = normalize_openalex_id(loc.source_id)
            if sid and sid in self._findings_source_ids:
                signals.append(
                    GateSignal(
                        source="openalex",
                        field_name="source_id",
                        matched_value=sid,
                        rule_id="gate_b.findings_source_id",
                    )
                )
            if loc.source_name and (fm := _FINDINGS_RE.search(loc.source_name)):
                signals.append(
                    GateSignal(
                        source="location",
                        field_name="source_name",
                        matched_value=fm.group(0),
                        rule_id="gate_b.findings_name",
                    )
                )
            if loc.landing_page_url and (um := _FINDINGS_RE.search(loc.landing_page_url)):
                signals.append(
                    GateSignal(
                        source="location",
                        field_name="landing_page_url",
                        matched_value=um.group(0),
                        rule_id="gate_b.findings_url",
                    )
                )
        if clean_doi and (dm := _FINDINGS_RE.search(clean_doi)):
            signals.append(
                GateSignal(
                    source="metadata",
                    field_name="doi",
                    matched_value=dm.group(0),
                    rule_id="gate_b.findings_doi",
                )
            )
        if work.venue_name and (vm := _FINDINGS_RE.search(work.venue_name)):
            signals.append(
                GateSignal(
                    source="metadata",
                    field_name="venue_name",
                    matched_value=vm.group(0),
                    rule_id="gate_b.findings_venue",
                )
            )
        if raw_url and (rm := _FINDINGS_RE.search(raw_url)):
            signals.append(
                GateSignal(
                    source="input",
                    field_name="raw_url",
                    matched_value=rm.group(0),
                    rule_id="gate_b.findings_url",
                )
            )
        return tuple(signals)

    def _match_top_venue(
        self,
        work: WorkRecord,
        *,
        clean_doi: str | None,
        raw_url: str | None,
        has_workshop_signal: bool,
    ) -> GateDecision | None:
        blocked_sids = self._negative_workshop_source_ids | self._findings_source_ids
        loc_sids = {
            sid
            for loc in work.locations
            if (sid := normalize_openalex_id(loc.source_id)) is not None
        }
        if loc_sids & _LOOKALIKE_NON_TOP_SOURCE_IDS:
            return None

        is_under_review = bool(
            work.venue_name
            and re.search(r"(?i)\b(?:submitted\s+to|under\s+review|rejected|withdrawn)\b", work.venue_name)
        )

        candidate_urls = [u for u in (raw_url,) if u]
        for loc in work.locations:
            if loc.landing_page_url:
                candidate_urls.append(loc.landing_page_url)
            if loc.pdf_url:
                candidate_urls.append(loc.pdf_url)

        norm_names: set[str] = set()
        if work.venue_name and not is_under_review and not _PREPRINT_VENUE_RE.match(work.venue_name):
            norm = _normalize_venue_string(work.venue_name)
            if norm:
                norm_names.add(norm)
        for loc in work.locations:
            if loc.source_name and not _PREPRINT_VENUE_RE.match(loc.source_name):
                if normalize_openalex_id(loc.source_id) not in blocked_sids:
                    norm = _normalize_venue_string(loc.source_name)
                    if norm:
                        norm_names.add(norm)

        loc_issns = {
            loc.issn_l.upper() for loc in work.locations if loc.issn_l
        }
        track_label = "workshop_allowed" if has_workshop_signal else "main"

        for rule in self._venues:
            signals: list[GateSignal] = []

            # ACL Anthology guardrail: if DOI is 10.18653/v1/* and rule has doi_patterns,
            # require the DOI pattern itself to match so non-main volumes sharing S4393915740
            # cannot slip through by source_id alone.
            acl_doi_mismatch = bool(
                clean_doi
                and clean_doi.startswith("10.18653/v1/")
                and rule.doi_patterns
                and not any(p.search(clean_doi) for p in rule.doi_patterns)
            )

            if not acl_doi_mismatch:
                matched_sids = (loc_sids - blocked_sids) & rule.openalex_source_ids
                for sid in sorted(matched_sids):
                    signals.append(
                        GateSignal(
                            source="openalex",
                            field_name="source_id",
                            matched_value=sid,
                            rule_id="gate_b.openalex_source_id",
                        )
                    )

            if clean_doi:
                for pat in rule.doi_patterns:
                    if pat.search(clean_doi):
                        # PACMPL has generic ^10.1145/ pattern; only fire DOI signal when
                        # accompanied by journal_track or DBLP/name match.
                        if pat.pattern != r"^10\.1145/":
                            signals.append(
                                GateSignal(
                                    source="doi",
                                    field_name="doi",
                                    matched_value=clean_doi,
                                    rule_id="gate_b.doi_pattern",
                                )
                            )

            for uval in candidate_urls:
                for upat in rule.url_patterns:
                    if upat.search(uval):
                        signals.append(
                            GateSignal(
                                source="url",
                                field_name="proceedings_url",
                                matched_value=uval,
                                rule_id="gate_b.proceedings_url_pattern",
                            )
                        )

            if not acl_doi_mismatch:
                matched_names = norm_names & rule.exact_names
                for mname in sorted(matched_names):
                    signals.append(
                        GateSignal(
                            source="venue_name",
                            field_name="normalized_venue",
                            matched_value=mname,
                            rule_id="gate_b.exact_venue_name",
                        )
                    )

            if (
                work.dblp_key
                and not has_workshop_signal
                and not is_under_review
                and any(work.dblp_key.lower().startswith(pref) for pref in rule.dblp_prefixes)
            ):
                signals.append(
                    GateSignal(
                        source="dblp",
                        field_name="dblp_key",
                        matched_value=work.dblp_key,
                        rule_id="gate_b.dblp_main_prefix",
                    )
                )

            if signals:
                return GateDecision(
                    verdict=GateVerdict.ACCEPT_TOP_VENUE,
                    canonical_venue=rule.canonical,
                    publication_year=work.publication_year,
                    track=track_label,
                    signals=tuple(signals),
                )

            # Journal-hosted conference proceedings check (SIGGRAPH/TOG, PVLDB, PACMPL, FSE).
            if self._allow_journal_tracks and rule.journal_track is not None:
                jt = rule.journal_track
                jt_container_match = bool(
                    (loc_sids & jt.openalex_source_ids)
                    or (loc_issns & jt.issns)
                    or (norm_names & jt.container_names)
                )
                if jt_container_match:
                    if not jt.issues:
                        return GateDecision(
                            verdict=GateVerdict.ACCEPT_TOP_VENUE,
                            canonical_venue=rule.canonical,
                            publication_year=work.publication_year,
                            track="journal-track",
                            signals=(
                                GateSignal(
                                    source="journal_track",
                                    field_name="container",
                                    matched_value=work.venue_name or rule.canonical,
                                    rule_id="gate_b.journal_hosted_conference_track",
                                ),
                            ),
                        )
                    work_issue = (work.issue or "").strip().upper()
                    if work_issue and work_issue in jt.issues:
                        return GateDecision(
                            verdict=GateVerdict.ACCEPT_TOP_VENUE,
                            canonical_venue=rule.canonical,
                            publication_year=work.publication_year,
                            track="journal-track",
                            signals=(
                                GateSignal(
                                    source="journal_track",
                                    field_name="issue",
                                    matched_value=f"{work.venue_name or rule.canonical} issue={work_issue}",
                                    rule_id="gate_b.journal_hosted_conference_issue",
                                ),
                            ),
                        )
        return None

    def _detect_unaccepted_preprint(
        self,
        work: WorkRecord,
        *,
        clean_doi: str | None,
    ) -> tuple[GateSignal, ...]:
        signals: list[GateSignal] = []
        if work.work_type and work.work_type.lower() in {"preprint", "posted-content"}:
            signals.append(
                GateSignal(
                    source="metadata",
                    field_name="work_type",
                    matched_value=work.work_type,
                    rule_id="gate_b.preprint_work_type",
                )
            )
        if clean_doi and clean_doi.startswith("10.48550/"):
            signals.append(
                GateSignal(
                    source="doi",
                    field_name="doi",
                    matched_value=clean_doi,
                    rule_id="gate_b.datacite_arxiv_preprint_doi",
                )
            )
        if work.venue_name and _PREPRINT_VENUE_RE.match(work.venue_name.strip()):
            signals.append(
                GateSignal(
                    source="metadata",
                    field_name="venue_name",
                    matched_value=work.venue_name,
                    rule_id="gate_b.preprint_or_submitted_venue",
                )
            )
        if work.dblp_key and work.dblp_key.lower().startswith("journals/corr/"):
            has_published_loc = any(
                loc.source_type in {"conference", "journal"}
                and not (loc.source_name and _PREPRINT_VENUE_RE.match(loc.source_name))
                for loc in work.locations
            )
            if not has_published_loc:
                signals.append(
                    GateSignal(
                        source="dblp",
                        field_name="dblp_key",
                        matched_value=work.dblp_key,
                        rule_id="gate_b.corr_preprint_only",
                    )
                )
        if work.arxiv_id and not signals:
            has_non_arxiv_loc = any(
                loc.source_name
                and not _PREPRINT_VENUE_RE.match(loc.source_name.strip())
                and loc.source_type != "repository"
                for loc in work.locations
            )
            if not has_non_arxiv_loc and (
                not work.venue_name or _PREPRINT_VENUE_RE.match(work.venue_name.strip())
            ):
                signals.append(
                    GateSignal(
                        source="arxiv",
                        field_name="arxiv_id",
                        matched_value=work.arxiv_id,
                        rule_id="gate_b.arxiv_without_published_venue",
                    )
                )
        return tuple(signals)
