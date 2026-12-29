"""First + Corresponding Author contact extraction with zero email fabrication.

Combines OpenAlex authorship metadata, arXiv TeX e-print source tarballs (with
strict unescaped ``%`` comment stripping and ``{a,b}@domain`` expansion), PDF
page-1/page-2/last-page text scanning (capturing two-column footnotes rendered
mid-Introduction), ORCID public profiles, and verified-name GitHub commits.
Never guesses or interpolates missing email addresses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import gzip
import io
from pathlib import Path
import re
import tarfile

from pypdf import PdfReader

from paper_audit.base import (
    AuthorContact,
    ContactLedger,
    PaperAuditError,
    ProviderChallengeError,
    RateLimitExceededError,
    WorkAuthorEntry,
    WorkRecord,
)
from paper_audit.gate import merge_work_records
from paper_audit.providers.arxiv_atom import ArxivAtomClient
from paper_audit.providers.base import (
    normalize_arxiv_id,
    normalize_doi,
    normalize_orcid,
    parse_github_owner_repo,
)
from paper_audit.providers.crossref import CrossrefClient
from paper_audit.providers.github_meta import GitHubRepoClient
from paper_audit.providers.openalex import OpenAlexClient
from paper_audit.providers.orcid import OrcidPublicClient

_UNESCAPED_PERCENT_COMMENT_RE = re.compile(r"(?<!\\)%.*")
_CURLY_EMAIL_RE = re.compile(
    r"\\?\{([A-Za-z0-9._%+,\s|-]+)\\?\}@([A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_WRAPPED_PDF_EMAIL_RE = re.compile(
    r"([A-Za-z0-9._%+-]+@)\s*\n\s*([A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)
_EQUAL_CONTRIB_RE = re.compile(
    r"(?i)(?:equal\s+contribution|contributed\s+equally|co-first\s+authors?)"
)
_CORRESPONDING_RE = re.compile(
    r"(?i)(?:correspond(?:ing|ence)\s+authors?|correspondence\s+to)"
)

_BLACKLISTED_EMAIL_DOMAINS = frozenset(
    {
        "i1.org",
        "i2.org",
        "example.com",
        "example.org",
        "example.edu",
        "example.net",
        "domain.com",
        "email.com",
        "xxx.edu",
        "xxx.com",
        "university.edu",
        "institute.edu",
        "affiliation.org",
        "users.noreply.github.com",
        "arxiv.org",
        "overleaf.com",
        "localhost.invalid",
    }
)
_BLACKLISTED_LOCAL_PARTS = frozenset(
    {
        "firstauthor",
        "secondauthor",
        "thirdauthor",
        "author",
        "author1",
        "author2",
        "permissions",
        "pubs-permissions",
        "copyrights",
        "noreply",
        "no-reply",
    }
)


def strip_latex_comments(tex_source: str) -> str:
    """Remove unescaped LaTeX ``%`` comments line-by-line before regex scanning."""
    return "\n".join(
        _UNESCAPED_PERCENT_COMMENT_RE.sub("", line)
        for line in tex_source.splitlines()
    )


def expand_grouped_emails(text: str) -> str:
    """Expand ``{alice, bob}@domain.edu`` or ``\\{a|b\\}@domain.edu`` macros."""

    def _replacer(match: re.Match[str]) -> str:
        raw_locals = match.group(1)
        domain = match.group(2)
        parts = [
            re.sub(r"[^A-Za-z0-9._%+-]", "", item.strip())
            for item in re.split(r"[,|]", raw_locals)
        ]
        valid = [ f"{local}@{domain}" for local in parts if local ]
        return ", ".join(valid) if valid else match.group(0)

    return _CURLY_EMAIL_RE.sub(_replacer, text)


def _is_valid_author_email(email: str) -> bool:
    if "*" in email or "[" in email or "<" in email or "@" not in email:
        return False
    local, domain = email.lower().rsplit("@", 1)
    if domain in _BLACKLISTED_EMAIL_DOMAINS:
        return False
    if any(domain.endswith(f".{bad}") for bad in _BLACKLISTED_EMAIL_DOMAINS):
        return False
    if local in _BLACKLISTED_LOCAL_PARTS:
        return False
    return True


def _extract_valid_emails(text: str) -> list[str]:
    expanded = expand_grouped_emails(text)
    found: list[str] = []
    for match in _EMAIL_RE.finditer(expanded):
        addr = f"{match.group(1)}@{match.group(2)}"
        if _is_valid_author_email(addr) and addr not in found:
            found.append(addr)
    return found


def unpack_eprint_tex_files(raw_bytes: bytes) -> dict[str, str]:
    """Unpack ``.tex`` files in memory from an arXiv tar.gz or single-file gzip."""
    if not raw_bytes:
        return {}
    tex_map: dict[str, str] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as archive:
            for member in archive.getmembers():
                if not member.isfile() or member.size > 4_194_304:
                    continue
                clean_name = member.name.lstrip("./")
                if ".." in clean_name.split("/"):
                    continue
                if clean_name.lower().endswith(".tex"):
                    extracted = archive.extractfile(member)
                    if extracted is not None:
                        tex_map[clean_name] = extracted.read().decode(
                            "utf-8", errors="replace"
                        )
        if tex_map:
            return tex_map
    except tarfile.TarError:
        pass

    try:
        decompressed = gzip.decompress(raw_bytes).decode("utf-8", errors="replace")
        if "\\" in decompressed:
            return {"main.tex": decompressed}
    except OSError:
        pass

    decoded = raw_bytes.decode("utf-8", errors="replace")
    if "\\documentclass" in decoded or "\\author" in decoded:
        return {"main.tex": decoded}
    return {}


def _normalize_person_tokens(name: str) -> tuple[str, ...]:
    cleaned = re.sub(r"[^A-Za-z\s-]", " ", name.lower())
    return tuple(tok for tok in re.split(r"[\s-]+", cleaned) if tok)


def _candidate_handles_for_name(name: str) -> set[str]:
    tokens = _normalize_person_tokens(name)
    if not tokens:
        return set()
    if len(tokens) == 1:
        return {tokens[0]}
    given_parts = tokens[:-1]
    family = tokens[-1]
    given_joined = "".join(given_parts)
    given_initials = "".join(p[0] for p in given_parts if p)
    handles = {
        f"{given_joined}{family}",
        f"{family}{given_joined}",
        f"{given_joined}.{family}",
        f"{family}.{given_joined}",
        f"{given_joined}_{family}",
        f"{given_initials}{family}",
        f"{family}{given_initials}",
        f"{given_initials}.{family}",
        f"{tokens[0][0]}{family}",
        f"{tokens[0]}.{family}",
    }
    if len(given_joined) >= 4:
        handles.add(given_joined)
    return {h.lower() for h in handles if len(h) >= 3}


def _names_match_strictly(name_a: str, name_b: str) -> bool:
    toks_a = _normalize_person_tokens(name_a)
    toks_b = _normalize_person_tokens(name_b)
    if len(toks_a) < 2 or len(toks_b) < 2:
        return False
    return toks_a == toks_b or (
        toks_a[0] == toks_b[-1] and toks_a[-1] == toks_b[0] and len(toks_a) == 2
    )


def _extract_balanced_braces(text: str, open_brace_idx: int) -> tuple[str, int]:
    depth = 0
    idx = open_brace_idx
    while idx < len(text):
        ch = text[idx]
        if ch == "\\" and idx + 1 < len(text):
            idx += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : idx], idx + 1
        idx += 1
    return text[open_brace_idx + 1 :], len(text)


def _clean_tex_author_name(fragment: str) -> str:
    cleaned = re.sub(r"\\(?:thanks|authornote|footnote)\s*\{[^{}]*\}", " ", fragment)
    cleaned = re.sub(r"\\textsuperscript\s*\{[^{}]*\}", " ", cleaned)
    cleaned = re.sub(r"\$[^$]*\$", " ", cleaned)
    cleaned = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", cleaned)
    cleaned = re.sub(r"[{}\\~^]", " ", cleaned)
    cleaned = re.sub(r"\b\d+\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:-")
    return cleaned


def _parse_tex_header_region(tex_files: Mapping[str, str]) -> tuple[str, str]:
    if not tex_files:
        return "main.tex", ""
    ordered_names = sorted(
        tex_files.keys(),
        key=lambda n: (
            0
            if n.lower().endswith("main.tex")
            else (1 if "\\author" in tex_files[n] else 2),
            len(n),
        ),
    )
    primary_name = ordered_names[0]
    for name in ordered_names:
        stripped = strip_latex_comments(tex_files[name])
        if "\\author" in stripped:
            primary_name = name
            break

    combined_parts: list[str] = []
    for name in ordered_names:
        stripped = strip_latex_comments(tex_files[name])
        if any(k in stripped for k in ("\\author", "\\email", "\\affil", "\\thanks")):
            cutoff = len(stripped)
            for marker in ("\\begin{abstract}", "\\section{", "\\section*{"):
                pos = stripped.find(marker)
                if pos != -1:
                    cutoff = min(cutoff, pos)
            combined_parts.append(stripped[:cutoff])
    return primary_name, "\n".join(combined_parts)


def _match_author_index(raw_name: str, authors: Sequence[str]) -> int | None:
    clean_cand = _clean_tex_author_name(raw_name)
    if not clean_cand:
        return None
    cand_toks = _normalize_person_tokens(clean_cand)
    if not cand_toks:
        return None
    for idx, target in enumerate(authors):
        t_toks = _normalize_person_tokens(target)
        if cand_toks == t_toks:
            return idx
        if len(cand_toks) >= 2 and len(t_toks) >= 2:
            if cand_toks[-1] == t_toks[-1] and cand_toks[0] == t_toks[0]:
                return idx
    return None


class ContactExtractor:
    """Multi-tier deterministic extractor for First and Corresponding Author contacts.

    Example::

        from paper_audit.base import WorkAuthorEntry
        from paper_audit.contacts import ContactExtractor

        TEX = r'''
        \\author{Jijie He, Wenwu Yang\\thanks{Correspondence Author (wwyang@zjgsu.edu.cn)}\\\\
        Zhejiang Gongshang University
        %{\\tt\\small firstauthor@i1.org}
        }
        '''
        extractor = ContactExtractor()
        ledger = extractor.extract_from_sources(
            paper_id="arXiv:2403.19926",
            authors=(
                WorkAuthorEntry(name="Jijie He", position="first"),
                WorkAuthorEntry(name="Wenwu Yang", position="last", is_corresponding=True),
            ),
            tex_files={"main.tex": TEX},
        )
        assert ledger.first_authors[0].email is None
        assert ledger.corresponding_authors[0].email == "wwyang@zjgsu.edu.cn"
    """

    def __init__(
        self,
        *,
        openalex: OpenAlexClient | None = None,
        arxiv: ArxivAtomClient | None = None,
        crossref: CrossrefClient | None = None,
        github: GitHubRepoClient | None = None,
        orcid: OrcidPublicClient | None = None,
    ) -> None:
        self._openalex = openalex
        self._arxiv = arxiv
        self._crossref = crossref
        self._github = github
        self._orcid = orcid

    @staticmethod
    def extract_pdf_contact_pages(pdf_source: bytes | Path) -> tuple[tuple[int, str], ...]:
        stream: io.BytesIO | Path = (
            io.BytesIO(pdf_source)
            if isinstance(pdf_source, (bytes, bytearray))
            else pdf_source
        )
        reader = PdfReader(stream)
        total = len(reader.pages)
        indices: list[int] = []
        for idx in (0, 1, total - 1):
            if 0 <= idx < total and idx not in indices:
                indices.append(idx)
        extracted: list[tuple[int, str]] = []
        for idx in indices:
            raw_text = reader.pages[idx].extract_text() or ""
            repaired = _WRAPPED_PDF_EMAIL_RE.sub(r"\1\2", raw_text)
            extracted.append((idx + 1, repaired))
        return tuple(extracted)

    def extract_from_sources(
        self,
        *,
        paper_id: str,
        authors: Sequence[WorkAuthorEntry] = (),
        tex_files: Mapping[str, str] | None = None,
        pdf_pages: Sequence[tuple[int, str]] = (),
    ) -> ContactLedger:
        trace: list[str] = []
        author_entries = list(authors)

        tex_name, tex_header = _parse_tex_header_region(tex_files or {})
        if not author_entries and tex_header:
            inferred_names = self._extract_author_names_from_tex(tex_header)
            for idx, nm in enumerate(inferred_names):
                pos = (
                    "first"
                    if idx == 0
                    else ("last" if idx == len(inferred_names) - 1 else "middle")
                )
                author_entries.append(WorkAuthorEntry(name=nm, position=pos))

        names = [a.name for a in author_entries]
        first_indices: set[int] = {0} if names else set()
        corr_indices: set[int] = {
            idx for idx, a in enumerate(author_entries) if a.is_corresponding
        }
        bound_emails: dict[int, tuple[str, str]] = {}
        unassigned: list[str] = []

        # --- Tier 1: arXiv TeX e-print source parsing ---
        if tex_header:
            trace.append(f"scanned_tex_header:{tex_name}")
            self._bind_from_tex(
                tex_header=tex_header,
                tex_filename=tex_name,
                names=names,
                first_indices=first_indices,
                corr_indices=corr_indices,
                bound_emails=bound_emails,
                unassigned=unassigned,
            )

        # --- Tier 2: PDF Page 1, Page 2, and Last Page text scanning ---
        for page_num, page_text in pdf_pages:
            if not page_text.strip():
                continue
            trace.append(f"scanned_pdf_page:{page_num}")
            self._bind_from_pdf_page(
                page_text=page_text,
                page_num=page_num,
                names=names,
                first_indices=first_indices,
                corr_indices=corr_indices,
                bound_emails=bound_emails,
                unassigned=unassigned,
            )

        if names and not corr_indices:
            # Single-author or unmarked senior/corresponding convention fallback
            # so ContactLedger always carries both First and Corresponding slots.
            corr_indices.add(len(names) - 1)
            trace.append("corresponding_role_defaulted_to_terminal_author")

        first_contacts: list[AuthorContact] = []
        corr_contacts: list[AuthorContact] = []
        for idx in sorted(first_indices):
            if idx >= len(author_entries):
                continue
            entry = author_entries[idx]
            roles = ("first", "corresponding") if idx in corr_indices else ("first",)
            email_prov = bound_emails.get(idx)
            first_contacts.append(
                AuthorContact(
                    name=entry.name,
                    roles=roles,
                    email=email_prov[0] if email_prov else None,
                    provenance=email_prov[1] if email_prov else "not_found",
                    missing_reason=(
                        None if email_prov else "not_published_in_primary_sources"
                    ),
                    orcid=entry.orcid,
                )
            )
        for idx in sorted(corr_indices):
            if idx >= len(author_entries):
                continue
            entry = author_entries[idx]
            roles = ("first", "corresponding") if idx in first_indices else ("corresponding",)
            email_prov = bound_emails.get(idx)
            corr_contacts.append(
                AuthorContact(
                    name=entry.name,
                    roles=roles,
                    email=email_prov[0] if email_prov else None,
                    provenance=email_prov[1] if email_prov else "not_found",
                    missing_reason=(
                        None if email_prov else "not_published_in_primary_sources"
                    ),
                    orcid=entry.orcid,
                )
            )

        assigned_set = {ep[0].lower() for ep in bound_emails.values()}
        clean_unassigned = tuple(
            addr for addr in unassigned if addr.lower() not in assigned_set
        )
        return ContactLedger(
            paper_id=paper_id,
            first_authors=tuple(first_contacts),
            corresponding_authors=tuple(corr_contacts),
            unassigned_paper_emails=clean_unassigned,
            extraction_trace=tuple(trace),
        )

    async def extract_contacts(
        self,
        *,
        arxiv_id: str | None = None,
        doi: str | None = None,
        work: WorkRecord | None = None,
        pdf_path: Path | None = None,
        pdf_bytes: bytes | None = None,
        tex_files: Mapping[str, str] | None = None,
        repo_url: str | None = None,
    ) -> ContactLedger:
        clean_arxiv = normalize_arxiv_id(arxiv_id or (work.arxiv_id if work else None))
        clean_doi = normalize_doi(doi or (work.doi if work else None))
        resolved_work = work
        extra_trace: list[str] = []

        if self._openalex is not None:
            try:
                oa_work: WorkRecord | None = None
                if clean_doi:
                    oa_work = await self._openalex.get_work(clean_doi)
                if oa_work is None and clean_arxiv:
                    fallback_title = resolved_work.title if resolved_work else None
                    if fallback_title is None and self._arxiv is not None:
                        entry = await self._arxiv.get_entry(clean_arxiv)
                        if entry is not None:
                            fallback_title = entry.title
                            clean_doi = clean_doi or entry.doi
                    oa_work = await self._openalex.find_work_by_arxiv(
                        clean_arxiv, fallback_title=fallback_title
                    )
                if oa_work is not None:
                    resolved_work = (
                        merge_work_records(oa_work, resolved_work)
                        if resolved_work is not None
                        else oa_work
                    )
                    clean_arxiv = clean_arxiv or resolved_work.arxiv_id
                    clean_doi = clean_doi or resolved_work.doi
            except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                extra_trace.append(f"openalex_warning:{exc}")

        if resolved_work is None and clean_doi and self._crossref is not None:
            try:
                resolved_work = await self._crossref.get_work_by_doi(clean_doi)
            except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                extra_trace.append(f"crossref_warning:{exc}")

        if resolved_work is None and clean_arxiv and self._arxiv is not None:
            try:
                entry = await self._arxiv.get_entry(clean_arxiv)
                if entry is not None:
                    authors = tuple(
                        WorkAuthorEntry(
                            name=nm,
                            position=(
                                "first"
                                if i == 0
                                else ("last" if i == len(entry.authors) - 1 else "middle")
                            ),
                        )
                        for i, nm in enumerate(entry.authors)
                    )
                    resolved_work = WorkRecord(
                        title=entry.title,
                        arxiv_id=entry.arxiv_id,
                        doi=entry.doi,
                        publication_year=entry.published_year,
                        arxiv_comment=entry.comment,
                        abstract_text=entry.summary,
                        authors=authors,
                    )
            except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                extra_trace.append(f"arxiv_atom_warning:{exc}")

        loaded_tex = dict(tex_files) if tex_files else {}
        if not loaded_tex and clean_arxiv and self._arxiv is not None:
            try:
                eprint = await self._arxiv.fetch_eprint_archive(clean_arxiv)
                if eprint is not None:
                    if eprint.truncated:
                        extra_trace.append("arxiv_eprint_truncated_byte_cap_fallback_pdf")
                    else:
                        loaded_tex = unpack_eprint_tex_files(eprint.raw_bytes)
            except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                extra_trace.append(f"arxiv_eprint_warning:{exc}")

        pdf_pages: tuple[tuple[int, str], ...] = ()
        if pdf_path is not None:
            pdf_pages = self.extract_pdf_contact_pages(pdf_path)
        elif pdf_bytes is not None:
            pdf_pages = self.extract_pdf_contact_pages(pdf_bytes)
        elif clean_arxiv and self._arxiv is not None and not loaded_tex:
            try:
                fetched_pdf = await self._arxiv.fetch_pdf_bytes(clean_arxiv)
                if fetched_pdf:
                    pdf_pages = self.extract_pdf_contact_pages(fetched_pdf)
            except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                extra_trace.append(f"arxiv_pdf_warning:{exc}")

        paper_label = (
            (f"arXiv:{clean_arxiv}" if clean_arxiv else None)
            or (f"DOI:{clean_doi}" if clean_doi else None)
            or (resolved_work.title if resolved_work else None)
            or (str(pdf_path) if pdf_path else "unknown_paper")
        )
        base_ledger = self.extract_from_sources(
            paper_id=paper_label,
            authors=resolved_work.authors if resolved_work else (),
            tex_files=loaded_tex or None,
            pdf_pages=pdf_pages,
        )

        # If TeX missed an author's email and we haven't scanned the arXiv PDF yet, try PDF too.
        needs_more = any(
            c.email is None
            for c in (*base_ledger.first_authors, *base_ledger.corresponding_authors)
        )
        if needs_more and not pdf_pages and clean_arxiv and self._arxiv is not None:
            try:
                fetched_pdf = await self._arxiv.fetch_pdf_bytes(clean_arxiv)
                if fetched_pdf:
                    pdf_pages = self.extract_pdf_contact_pages(fetched_pdf)
                    base_ledger = self.extract_from_sources(
                        paper_id=paper_label,
                        authors=resolved_work.authors if resolved_work else (),
                        tex_files=loaded_tex or None,
                        pdf_pages=pdf_pages,
                    )
            except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                extra_trace.append(f"arxiv_pdf_fallback_warning:{exc}")

        # --- Tier 3/4: ORCID public profile & strictly gated GitHub commits ---
        first_list = list(base_ledger.first_authors)
        corr_list = list(base_ledger.corresponding_authors)
        repo_maintainers: list[str] = []

        if self._orcid is not None:
            first_list = await self._enrich_with_orcid(first_list, extra_trace)
            corr_list = await self._enrich_with_orcid(corr_list, extra_trace)

        effective_repo = repo_url
        if not effective_repo and resolved_work and resolved_work.abstract_text:
            gh_m = re.search(
                r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",
                resolved_work.abstract_text,
            )
            if gh_m:
                effective_repo = gh_m.group(0)

        if effective_repo and self._github is not None:
            parsed_gh = parse_github_owner_repo(effective_repo)
            if parsed_gh is not None:
                owner, repo_name = parsed_gh
                try:
                    commits = await self._github.list_recent_commits(owner, repo_name)
                    extra_trace.append(f"scanned_github_commits:{owner}/{repo_name}")
                    first_list, corr_list, repo_maintainers = self._apply_github_commits(
                        first_list=first_list,
                        corr_list=corr_list,
                        commits=commits,
                        repo_slug=f"{owner}/{repo_name}",
                    )
                except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                    extra_trace.append(f"github_commits_warning:{exc}")

        return ContactLedger(
            paper_id=base_ledger.paper_id,
            first_authors=tuple(first_list),
            corresponding_authors=tuple(corr_list),
            unassigned_paper_emails=base_ledger.unassigned_paper_emails,
            repo_maintainer_contacts=tuple(repo_maintainers),
            extraction_trace=(*base_ledger.extraction_trace, *extra_trace),
        )

    async def _enrich_with_orcid(
        self,
        contacts: list[AuthorContact],
        trace: list[str],
    ) -> list[AuthorContact]:
        if self._orcid is None:
            return contacts
        updated: list[AuthorContact] = []
        for contact in contacts:
            clean_orc = normalize_orcid(contact.orcid)
            if contact.email is None and clean_orc:
                try:
                    prof = await self._orcid.get_public_contacts(clean_orc)
                    if prof and prof.emails:
                        valid = [e for e in prof.emails if _is_valid_author_email(e)]
                        if valid:
                            trace.append(f"orcid_email_found:{clean_orc}")
                            updated.append(
                                AuthorContact(
                                    name=contact.name,
                                    roles=contact.roles,
                                    email=valid[0],
                                    provenance=f"orcid_public:{clean_orc}",
                                    missing_reason=None,
                                    orcid=clean_orc,
                                )
                            )
                            continue
                except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                    trace.append(f"orcid_warning:{exc}")
            updated.append(contact)
        return updated

    @staticmethod
    def _apply_github_commits(
        *,
        first_list: list[AuthorContact],
        corr_list: list[AuthorContact],
        commits: Sequence[object],
        repo_slug: str,
    ) -> tuple[list[AuthorContact], list[AuthorContact], list[str]]:
        from paper_audit.providers.base import GitHubCommitAuthor

        maintainers: list[str] = []
        valid_commits = [
            c
            for c in commits
            if isinstance(c, GitHubCommitAuthor) and _is_valid_author_email(c.email)
        ]

        def _try_fill(items: list[AuthorContact]) -> tuple[list[AuthorContact], set[str]]:
            out: list[AuthorContact] = []
            matched_emails: set[str] = set()
            for item in items:
                if item.email is not None:
                    out.append(item)
                    continue
                filled: AuthorContact | None = None
                for commit in valid_commits:
                    if _names_match_strictly(item.name, commit.name):
                        filled = AuthorContact(
                            name=item.name,
                            roles=item.roles,
                            email=commit.email,
                            provenance=f"github_commit_verified_name:{repo_slug}",
                            missing_reason=None,
                            orcid=item.orcid,
                        )
                        matched_emails.add(commit.email.lower())
                        break
                out.append(filled or item)
            return out, matched_emails

        new_first, m1 = _try_fill(first_list)
        new_corr, m2 = _try_fill(corr_list)
        bound_all = m1 | m2
        for commit in valid_commits:
            if commit.email.lower() not in bound_all:
                formatted = f"{commit.name} <{commit.email}>"
                if formatted not in maintainers:
                    maintainers.append(formatted)
        return new_first, new_corr, maintainers

    @staticmethod
    def _extract_author_names_from_tex(tex_header: str) -> list[str]:
        extracted: list[str] = []
        # 1. acmart / authblk multi-\author declarations: \author[...]{Name}
        multi_matches = list(re.finditer(r"\\author(?:\[[^\]]*\])?\s*\{", tex_header))
        if len(multi_matches) >= 2:
            for m in multi_matches:
                content, _ = _extract_balanced_braces(tex_header, m.end() - 1)
                clean = _clean_tex_author_name(content)
                if clean and len(_normalize_person_tokens(clean)) >= 2:
                    extracted.append(clean)
            if extracted:
                return extracted

        # 2. Single \author{Name1, Name2 \and Name3 \\ Affiliation ...}
        if multi_matches:
            block, _ = _extract_balanced_braces(tex_header, multi_matches[0].end() - 1)
            first_line = re.split(r"\\\\|\\affil|\\affiliation", block)[0]
            parts = re.split(r"\\and\b|,|\band\b", first_line)
            for part in parts:
                clean = _clean_tex_author_name(part)
                if clean and len(_normalize_person_tokens(clean)) >= 2:
                    extracted.append(clean)
        return extracted

    def _bind_from_tex(
        self,
        *,
        tex_header: str,
        tex_filename: str,
        names: Sequence[str],
        first_indices: set[int],
        corr_indices: set[int],
        bound_emails: dict[int, tuple[str, str]],
        unassigned: list[str],
    ) -> None:
        # 1. acmart per-author blocks: \author{Name} ... \email{addr}
        author_tags = list(re.finditer(r"\\author(?:\[[^\]]*\])?\s*\{", tex_header))
        if len(author_tags) >= 2 and "\\email" in tex_header:
            for pos_idx, match in enumerate(author_tags):
                block, end_pos = _extract_balanced_braces(tex_header, match.end() - 1)
                next_pos = (
                    author_tags[pos_idx + 1].start()
                    if pos_idx + 1 < len(author_tags)
                    else len(tex_header)
                )
                segment = tex_header[match.start() : next_pos]
                a_idx = _match_author_index(block, names)
                if a_idx is None and pos_idx < len(names):
                    a_idx = pos_idx
                if a_idx is not None:
                    if _EQUAL_CONTRIB_RE.search(segment):
                        first_indices.add(a_idx)
                    if _CORRESPONDING_RE.search(segment):
                        corr_indices.add(a_idx)
                    for em_m in re.finditer(r"\\email\s*\{([^{}]*)\}", segment):
                        for addr in _extract_valid_emails(em_m.group(1)):
                            bound_emails.setdefault(
                                a_idx, (addr, f"arxiv_eprint_tex:{tex_filename}:acmart_email")
                            )

        # 2. Inline \thanks / \authornote / \footnote bindings attached right after an author
        for note_m in re.finditer(
            r"([A-Z][A-Za-z.\s~'-]{2,45}?)"
            r"(?:\$[^$]*\$|\\textsuperscript\{[^{}]*\})*\s*"
            r"\\(?:thanks|authornote|footnote)\s*\{",
            tex_header,
        ):
            author_frag = note_m.group(1).split(",")[-1].split("\\and")[-1].strip()
            note_body, _ = _extract_balanced_braces(tex_header, note_m.end() - 1)
            a_idx = _match_author_index(author_frag, names)
            if a_idx is not None:
                if _EQUAL_CONTRIB_RE.search(note_body):
                    first_indices.add(a_idx)
                if _CORRESPONDING_RE.search(note_body):
                    corr_indices.add(a_idx)
                for addr in _extract_valid_emails(note_body):
                    bound_emails.setdefault(
                        a_idx, (addr, f"arxiv_eprint_tex:{tex_filename}:thanks_note")
                    )

        # 3. Superscript legend detection (\dag equal contribution, \ddag / * corresponding)
        for sym_token in (r"\ddag", r"\ddagger", r"\dag", r"\dagger", r"\Envelope", r"\Letter", "*"):
            if sym_token in tex_header:
                escaped_sym = re.escape(sym_token)
                legend_re = re.compile(
                    rf"{escaped_sym}[^{{\n]{{0,30}}"
                    r"(correspond(?:ing|ence)\s+authors?|equal\s+contribution|contributed\s+equally)",
                    re.IGNORECASE,
                )
                lm = legend_re.search(tex_header)
                if lm:
                    meaning = lm.group(1).lower()
                    for idx, target_name in enumerate(names):
                        last_tok = _normalize_person_tokens(target_name)[-1:]
                        if last_tok and re.search(
                            rf"\b{re.escape(last_tok[0])}\b[^\n,\\]{{0,35}}{escaped_sym}",
                            tex_header,
                            re.IGNORECASE,
                        ):
                            if "correspond" in meaning:
                                corr_indices.add(idx)
                            else:
                                first_indices.add(idx)

        # 4. Collect all valid header emails and perform positional bijection or handle match
        all_emails = _extract_valid_emails(tex_header)
        already_bound = {ep[0].lower() for ep in bound_emails.values()}
        remaining = [e for e in all_emails if e.lower() not in already_bound]

        if names and len(all_emails) == len(names) and not bound_emails:
            for idx, addr in enumerate(all_emails):
                bound_emails[idx] = (
                    addr,
                    f"arxiv_eprint_tex:{tex_filename}:positional_bijection",
                )
            return

        self._bind_by_unique_handle(
            emails=remaining,
            names=names,
            provenance=f"arxiv_eprint_tex:{tex_filename}:handle_match",
            bound_emails=bound_emails,
            unassigned=unassigned,
        )

    def _bind_from_pdf_page(
        self,
        *,
        page_text: str,
        page_num: int,
        names: Sequence[str],
        first_indices: set[int],
        corr_indices: set[int],
        bound_emails: dict[int, tuple[str, str]],
        unassigned: list[str],
    ) -> None:
        # Check footnote lines like "*Correspondence Author (wwyang@zjgsu.edu.cn)"
        for line in page_text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if _CORRESPONDING_RE.search(stripped):
                line_emails = _extract_valid_emails(stripped)
                sym_match = re.match(r"^([*\u2020\u2021\u00a7\u2709])\s*", stripped)
                matched_corr_idxs: list[int] = []
                if sym_match and page_num == 1:
                    sym = sym_match.group(1)
                    header_top = "\n".join(page_text.splitlines()[:12])
                    for idx, target_name in enumerate(names):
                        toks = _normalize_person_tokens(target_name)
                        if toks and re.search(
                            rf"\b{re.escape(toks[-1])}\s*[^\w\n]{{0,4}}{re.escape(sym)}",
                            header_top,
                            re.IGNORECASE,
                        ):
                            corr_indices.add(idx)
                            matched_corr_idxs.append(idx)
                for idx, target_name in enumerate(names):
                    toks = _normalize_person_tokens(target_name)
                    if len(toks) >= 2 and re.search(
                        rf"\b{re.escape(toks[0])}\s+{re.escape(toks[-1])}\b",
                        stripped,
                        re.IGNORECASE,
                    ):
                        corr_indices.add(idx)
                        if idx not in matched_corr_idxs:
                            matched_corr_idxs.append(idx)
                if len(line_emails) == 1 and len(matched_corr_idxs) == 1:
                    bound_emails.setdefault(
                        matched_corr_idxs[0],
                        (line_emails[0], f"pdf_text:page_{page_num}:corresponding_footnote"),
                    )
                elif len(line_emails) == 1 and len(corr_indices) == 1:
                    only_corr = next(iter(corr_indices))
                    bound_emails.setdefault(
                        only_corr,
                        (line_emails[0], f"pdf_text:page_{page_num}:corresponding_footnote"),
                    )

        page_emails = _extract_valid_emails(page_text)
        if page_num == 1 and names and len(page_emails) == len(names) and not bound_emails:
            for idx, addr in enumerate(page_emails):
                bound_emails[idx] = (addr, "pdf_text:page_1:positional_bijection")
            return

        already_bound = {ep[0].lower() for ep in bound_emails.values()}
        remaining = [e for e in page_emails if e.lower() not in already_bound]
        self._bind_by_unique_handle(
            emails=remaining,
            names=names,
            provenance=f"pdf_text:page_{page_num}:handle_match",
            bound_emails=bound_emails,
            unassigned=unassigned,
        )

    @staticmethod
    def _bind_by_unique_handle(
        *,
        emails: Sequence[str],
        names: Sequence[str],
        provenance: str,
        bound_emails: dict[int, tuple[str, str]],
        unassigned: list[str],
    ) -> None:
        handle_sets = [_candidate_handles_for_name(nm) for nm in names]
        for addr in emails:
            local_clean = re.sub(r"\d+$", "", addr.split("@", 1)[0].lower())
            local_exact = addr.split("@", 1)[0].lower()
            matching_indices = [
                idx
                for idx, hset in enumerate(handle_sets)
                if local_exact in hset or local_clean in hset
            ]
            if len(matching_indices) == 1:
                bound_emails.setdefault(matching_indices[0], (addr, provenance))
            elif addr not in unassigned:
                unassigned.append(addr)
