"""Scholar disambiguation, full bibliography audit, and related-paper graph engine.

Resolves homonymous scholar profiles using institution, topic, and ORCID hints
(raising ``AmbiguousAuthorError`` with scored candidates instead of silently
picking ``results[0]`` when multiple homonyms tie), evaluates every paper
through ``VenueThesisGate``, expands upstream/downstream/related works via
credit-aware OpenAlex batching + optional Semantic Scholar recommendations, and
ranks top-venue works by reproduction readiness.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import re

from paper_audit.artifacts import ArtifactDiscoverer
from paper_audit.base import (
    AmbiguousAuthorError,
    ArtifactBundle,
    AuthorCandidate,
    EvaluatedWork,
    GateDecision,
    GateVerdict,
    PaperAuditError,
    ProviderChallengeError,
    RateLimitExceededError,
    ScholarDossier,
    WorkRecord,
)
from paper_audit.gate import VenueThesisGate, merge_work_records
from paper_audit.providers.arxiv_atom import ArxivAtomClient
from paper_audit.providers.base import normalize_orcid
from paper_audit.providers.crossref import CrossrefClient
from paper_audit.providers.datacite import DataCiteClient
from paper_audit.providers.github_meta import GitHubRepoClient
from paper_audit.providers.huggingface import HuggingFaceClient
from paper_audit.providers.openalex import OpenAlexClient
from paper_audit.providers.semantic_scholar import SemanticScholarClient

_AMBIGUITY_SCORE_MARGIN = 5.0


def _norm_tokens(text: str) -> tuple[str, ...]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return tuple(tok for tok in cleaned.split() if len(tok) >= 2)


def compute_readiness_score(
    *,
    work: WorkRecord,
    gate: GateDecision,
    artifacts: ArtifactBundle,
) -> float:
    """Compute deterministic reproduction readiness score in ``[0.0, 100.0]``."""
    score = 0.0
    if gate.verdict is GateVerdict.ACCEPT_TOP_VENUE:
        score += 40.0

    if artifacts.official_repo_url:
        if artifacts.repo_authority == "official_author_declared":
            score += 30.0
        elif artifacts.repo_authority == "official_hf_verified":
            score += 27.0
        else:
            score += 22.0

    official_ckpts = [
        c for c in artifacts.checkpoints if c.authority == "official_checkpoint"
    ]
    if official_ckpts:
        if any(not c.requires_manual_download for c in official_ckpts):
            score += 20.0
        else:
            score += 15.0

    if work.arxiv_id:
        score += 5.0
    if work.publication_year and work.publication_year >= 2022:
        score += 5.0
    return round(min(score, 100.0), 2)


def _work_dedup_key(work: WorkRecord) -> str:
    if work.openalex_id:
        return f"oa:{work.openalex_id}"
    if work.doi:
        return f"doi:{work.doi.lower()}"
    if work.arxiv_id:
        return f"arxiv:{work.arxiv_id.lower()}"
    norm_title = re.sub(r"[^a-z0-9]", "", work.title.lower())
    return f"title:{norm_title}"


class ScholarDiscoveryService:
    """Disambiguate a scholar and build an audited top-venue & related-paper dossier.

    Example::

        import asyncio
        from pathlib import Path
        import httpx
        from paper_audit.discovery import ScholarDiscoveryService
        from paper_audit.gate import VenueThesisGate
        from paper_audit.providers.openalex import OpenAlexClient

        async def main() -> None:
            def handler(req: httpx.Request) -> httpx.Response:
                if "/authors/A5102009341" in str(req.url):
                    return httpx.Response(
                        200,
                        json={"id": "https://openalex.org/A5102009341", "display_name": "Wenwu Yang"},
                    )
                return httpx.Response(200, json={"results": []})

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                oa = OpenAlexClient(
                    client=http,
                    base_url="https://api.openalex.org",
                    contact_email="audit@example.edu",
                )
                gate = VenueThesisGate.from_json(Path("config/venues.json"))
                svc = ScholarDiscoveryService(openalex=oa, gate=gate)
                dossier = await svc.build_scholar_dossier(
                    author_id="A5102009341",
                    enrich_artifacts=False,
                )
                assert dossier.author.openalex_id == "A5102009341"

        asyncio.run(main())
    """

    def __init__(
        self,
        *,
        openalex: OpenAlexClient,
        gate: VenueThesisGate,
        huggingface: HuggingFaceClient | None = None,
        github: GitHubRepoClient | None = None,
        crossref: CrossrefClient | None = None,
        datacite: DataCiteClient | None = None,
        semantic_scholar: SemanticScholarClient | None = None,
        arxiv: ArxivAtomClient | None = None,
    ) -> None:
        self._openalex = openalex
        self._gate = gate
        self._huggingface = huggingface
        self._github = github
        self._crossref = crossref
        self._datacite = datacite
        self._semantic_scholar = semantic_scholar
        self._arxiv = arxiv
        self._artifacts = ArtifactDiscoverer(
            huggingface=huggingface,
            github=github,
        )

    async def build_scholar_dossier(
        self,
        *,
        author_query: str | None = None,
        author_id: str | None = None,
        institution_hint: str | None = None,
        topic_hint: str | None = None,
        orcid_hint: str | None = None,
        max_works: int = 200,
        related_limit: int = 10,
        enrich_artifacts: bool = True,
        artifact_limit: int = 5,
    ) -> ScholarDossier:
        warnings: list[str] = []
        selected, ties = await self._resolve_author(
            author_query=author_query,
            author_id=author_id,
            institution_hint=institution_hint,
            topic_hint=topic_hint,
            orcid_hint=orcid_hint,
        )

        raw_works = await self._openalex.list_author_works(
            selected.openalex_id,
            max_works=max_works,
        )
        authored_eval = await self._evaluate_works(
            raw_works,
            relation="authored",
            warnings=warnings,
        )

        accepted = [ev for ev in authored_eval if ev.gate.accepted]
        rejected = [ev for ev in authored_eval if not ev.gate.accepted]

        if enrich_artifacts and accepted:
            accepted = await self._enrich_top_works(
                accepted,
                limit=max(artifact_limit, 1),
            )
        else:
            accepted.sort(
                key=lambda ev: (
                    -ev.readiness_score,
                    -(ev.work.publication_year or 0),
                    -ev.work.cited_by_count,
                )
            )

        # Anchor graph expansion on top accepted top-venue works (or top cited works if none).
        anchors = (
            [ev.work for ev in accepted[:3]]
            if accepted
            else sorted(raw_works, key=lambda w: -w.cited_by_count)[:2]
        )

        upstream_eval: tuple[EvaluatedWork, ...] = ()
        downstream_eval: tuple[EvaluatedWork, ...] = ()
        related_eval: tuple[EvaluatedWork, ...] = ()

        if anchors and related_limit > 0:
            authored_keys = {_work_dedup_key(ev.work) for ev in authored_eval}
            upstream_eval, downstream_eval, related_eval = await self._expand_related_graph(
                anchors=anchors,
                exclude_keys=authored_keys,
                related_limit=related_limit,
                warnings=warnings,
            )

        # Rebuild authored_works preserving updated accepted entries
        accepted_by_key = {_work_dedup_key(ev.work): ev for ev in accepted}
        final_authored = tuple(
            accepted_by_key.get(_work_dedup_key(ev.work), ev) for ev in authored_eval
        )

        return ScholarDossier(
            author=selected,
            candidate_ties=ties,
            authored_works=final_authored,
            accepted_top_venue_works=tuple(accepted),
            rejected_works=tuple(rejected),
            upstream_foundations=upstream_eval,
            downstream_followups=downstream_eval,
            related_neighbors=related_eval,
            provider_warnings=tuple(warnings),
        )

    async def _resolve_author(
        self,
        *,
        author_query: str | None,
        author_id: str | None,
        institution_hint: str | None,
        topic_hint: str | None,
        orcid_hint: str | None,
    ) -> tuple[AuthorCandidate, tuple[AuthorCandidate, ...]]:
        if author_id and author_id.strip():
            direct = await self._openalex.get_author(author_id.strip())
            return direct, ()
        if not author_query or not author_query.strip():
            raise ValueError("Either author_query or author_id must be provided")

        candidates = await self._openalex.search_authors(author_query.strip(), per_page=15)
        if not candidates:
            raise PaperAuditError(f"No OpenAlex scholar profiles found for {author_query!r}")
        if len(candidates) == 1:
            return candidates[0], ()

        clean_orcid = normalize_orcid(orcid_hint)
        query_toks = _norm_tokens(author_query)
        inst_toks = _norm_tokens(institution_hint) if institution_hint else ()
        topic_toks = _norm_tokens(topic_hint) if topic_hint else ()

        scored = [
            self._score_candidate(
                cand,
                query_toks=query_toks,
                inst_hint=institution_hint,
                inst_toks=inst_toks,
                topic_hint=topic_hint,
                topic_toks=topic_toks,
                clean_orcid=clean_orcid,
                work_titles=(),
            )
            for cand in candidates
        ]
        scored.sort(key=lambda c: (-c.match_score, -c.cited_by_count))

        # If topic_hint was given and top homonyms are still tied (because OpenAlex
        # author-level summary topics omitted a specific phrase like "pose estimation"),
        # inspect the top 10 work titles for the top 5 tied candidates (1 credit each).
        if (
            topic_toks
            and len(scored) >= 2
            and (scored[0].match_score - scored[1].match_score) < _AMBIGUITY_SCORE_MARGIN
        ):
            top_slice = scored[:5]
            work_batches = await asyncio.gather(
                *(
                    self._openalex.list_author_works(c.openalex_id, max_works=15)
                    for c in top_slice
                )
            )
            rescored_top = [
                self._score_candidate(
                    cand,
                    query_toks=query_toks,
                    inst_hint=institution_hint,
                    inst_toks=inst_toks,
                    topic_hint=topic_hint,
                    topic_toks=topic_toks,
                    clean_orcid=clean_orcid,
                    work_titles=tuple(
                        f"{w.title} {w.venue_name or ''}" for w in works
                    ),
                )
                for cand, works in zip(top_slice, work_batches, strict=True)
            ]
            scored = rescored_top + scored[5:]
            scored.sort(key=lambda c: (-c.match_score, -c.cited_by_count))

        if (
            len(scored) >= 2
            and (scored[0].match_score - scored[1].match_score) < _AMBIGUITY_SCORE_MARGIN
        ):
            close_ties = tuple(
                c
                for c in scored
                if (scored[0].match_score - c.match_score) < _AMBIGUITY_SCORE_MARGIN
            )
            raise AmbiguousAuthorError(
                f"Ambiguous scholar query {author_query!r} matched {len(close_ties)} "
                "homonymous profiles without a decisive institution, topic, or ORCID lock.",
                candidates=close_ties,
            )

        ties = tuple(
            c
            for c in scored[1:5]
            if (scored[0].match_score - c.match_score) < (_AMBIGUITY_SCORE_MARGIN * 2)
        )
        return scored[0], ties

    @staticmethod
    def _score_candidate(
        cand: AuthorCandidate,
        *,
        query_toks: Sequence[str],
        inst_hint: str | None,
        inst_toks: Sequence[str],
        topic_hint: str | None,
        topic_toks: Sequence[str],
        clean_orcid: str | None,
        work_titles: Sequence[str],
    ) -> AuthorCandidate:
        score = 0.0
        cand_name_toks = _norm_tokens(cand.display_name)
        if query_toks and cand_name_toks == tuple(query_toks):
            score += 3.0
        elif query_toks and set(query_toks).issubset(set(cand_name_toks)):
            score += 1.5

        if clean_orcid and cand.orcid and normalize_orcid(cand.orcid) == clean_orcid:
            score += 100.0

        if inst_hint and inst_toks:
            inst_blob = " ".join(cand.institutions).lower()
            if inst_hint.strip().lower() in inst_blob:
                score += 30.0
            else:
                inst_blob_toks = set(_norm_tokens(inst_blob))
                overlap = sum(1 for tok in inst_toks if tok in inst_blob_toks)
                if overlap > 0:
                    score += 15.0 * (overlap / len(inst_toks))

        if topic_hint and topic_toks:
            topic_blob = " ".join((*cand.top_topics, *work_titles)).lower()
            if topic_hint.strip().lower() in topic_blob:
                score += 20.0
            else:
                topic_blob_toks = set(_norm_tokens(topic_blob))
                overlap = sum(1 for tok in topic_toks if tok in topic_blob_toks)
                if overlap > 0:
                    score += 12.0 * (overlap / len(topic_toks))

        # Tiny deterministic tie-breaker on citations (max +0.5, never >= AMBIGUITY_SCORE_MARGIN)
        score += min(cand.cited_by_count, 50_000) / 100_000.0
        return AuthorCandidate(
            openalex_id=cand.openalex_id,
            display_name=cand.display_name,
            orcid=cand.orcid,
            institutions=cand.institutions,
            top_topics=cand.top_topics,
            works_count=cand.works_count,
            cited_by_count=cand.cited_by_count,
            match_score=round(score, 3),
        )

    async def _evaluate_works(
        self,
        works: Sequence[WorkRecord],
        *,
        relation: str,
        warnings: list[str],
    ) -> list[EvaluatedWork]:
        results: list[EvaluatedWork] = []
        for work in works:
            enriched = work
            decision = self._gate.evaluate(enriched)
            # If OpenAlex lacked venue metadata on a DOI work, cross-check Crossref/DataCite.
            if (
                decision.verdict is GateVerdict.REJECT_NON_TOP_VENUE
                and enriched.doi
                and not enriched.locations
            ):
                if enriched.doi.startswith("10.48550/") and self._datacite is not None:
                    try:
                        dc = await self._datacite.get_work_by_doi(enriched.doi)
                        if dc is not None:
                            enriched = merge_work_records(enriched, dc)
                            decision = self._gate.evaluate(enriched)
                    except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                        warnings.append(f"datacite:{exc}")
                elif self._crossref is not None:
                    try:
                        cr = await self._crossref.get_work_by_doi(enriched.doi)
                        if cr is not None:
                            enriched = merge_work_records(enriched, cr)
                            decision = self._gate.evaluate(enriched)
                    except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                        warnings.append(f"crossref:{exc}")

            empty_bundle = ArtifactBundle()
            results.append(
                EvaluatedWork(
                    work=enriched,
                    gate=decision,
                    artifacts=empty_bundle,
                    readiness_score=compute_readiness_score(
                        work=enriched,
                        gate=decision,
                        artifacts=empty_bundle,
                    ),
                    relation=relation,
                )
            )
        return results

    async def _enrich_top_works(
        self,
        accepted_works: Sequence[EvaluatedWork],
        *,
        limit: int,
    ) -> list[EvaluatedWork]:
        pre_sorted = sorted(
            accepted_works,
            key=lambda ev: (-(ev.work.publication_year or 0), -ev.work.cited_by_count),
        )
        head = pre_sorted[:limit]
        tail = pre_sorted[limit:]

        # Resolve missing arXiv IDs by exact title search if ArxivAtomClient is available
        resolved_head_works: list[WorkRecord] = []
        for ev in head:
            w = ev.work
            if (
                w.arxiv_id is None
                and self._arxiv is not None
                and (w.publication_year or 0) >= 2018
            ):
                try:
                    hits = await self._arxiv.search_title(w.title, max_results=2)
                    norm_target = re.sub(r"[^a-z0-9]", "", w.title.lower())
                    for hit in hits:
                        if re.sub(r"[^a-z0-9]", "", hit.title.lower()) == norm_target:
                            w = merge_work_records(
                                w,
                                WorkRecord(
                                    title=w.title,
                                    arxiv_id=hit.arxiv_id,
                                    arxiv_comment=hit.comment,
                                    abstract_text=hit.summary,
                                ),
                            )
                            break
                except (PaperAuditError, ProviderChallengeError, RateLimitExceededError):
                    pass
            resolved_head_works.append(w)

        bundles = await asyncio.gather(
            *(self._artifacts.discover(w) for w in resolved_head_works)
        )
        enriched_head = [
            EvaluatedWork(
                work=w,
                gate=orig.gate,
                artifacts=bundle,
                readiness_score=compute_readiness_score(
                    work=w,
                    gate=orig.gate,
                    artifacts=bundle,
                ),
                relation=orig.relation,
            )
            for orig, w, bundle in zip(head, resolved_head_works, bundles, strict=True)
        ]
        combined = enriched_head + tail
        combined.sort(
            key=lambda ev: (
                -ev.readiness_score,
                -(ev.work.publication_year or 0),
                -ev.work.cited_by_count,
            )
        )
        return combined

    async def _expand_related_graph(
        self,
        *,
        anchors: Sequence[WorkRecord],
        exclude_keys: set[str],
        related_limit: int,
        warnings: list[str],
    ) -> tuple[
        tuple[EvaluatedWork, ...],
        tuple[EvaluatedWork, ...],
        tuple[EvaluatedWork, ...],
    ]:
        ref_ids: list[str] = []
        rel_ids: list[str] = []
        for anchor in anchors:
            for rid in anchor.referenced_work_ids:
                if rid not in ref_ids:
                    ref_ids.append(rid)
            for lid in anchor.related_work_ids:
                if lid not in rel_ids:
                    rel_ids.append(lid)

        primary_anchor = anchors[0]
        upstream_raw, related_raw = await asyncio.gather(
            self._openalex.get_works_batch(ref_ids[: related_limit * 3]),
            self._openalex.get_works_batch(rel_ids[: related_limit * 3]),
        )

        downstream_raw: tuple[WorkRecord, ...] = ()
        if primary_anchor.openalex_id:
            try:
                downstream_raw = await self._openalex.list_citing_works(
                    primary_anchor.openalex_id,
                    limit=related_limit * 2,
                )
            except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                warnings.append(f"openalex_citing:{exc}")

        s2_recs: tuple[WorkRecord, ...] = ()
        if self._semantic_scholar is not None:
            s2_lookup_id = (
                (f"DOI:{primary_anchor.doi}" if primary_anchor.doi else None)
                or (f"ARXIV:{primary_anchor.arxiv_id}" if primary_anchor.arxiv_id else None)
            )
            if s2_lookup_id:
                try:
                    s2_recs = await self._semantic_scholar.get_recommendations(
                        s2_lookup_id,
                        limit=related_limit,
                    )
                except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                    warnings.append(f"semantic_scholar_degraded:{exc}")

        upstream_eval = await self._filter_and_rank_neighbors(
            upstream_raw,
            exclude_keys=exclude_keys,
            relation="upstream_foundation",
            limit=related_limit,
            warnings=warnings,
        )
        downstream_eval = await self._filter_and_rank_neighbors(
            downstream_raw,
            exclude_keys=exclude_keys,
            relation="downstream_followup",
            limit=related_limit,
            warnings=warnings,
        )
        related_eval = await self._filter_and_rank_neighbors(
            (*related_raw, *s2_recs),
            exclude_keys=exclude_keys,
            relation="related_neighbor",
            limit=related_limit,
            warnings=warnings,
        )
        return upstream_eval, downstream_eval, related_eval

    async def _filter_and_rank_neighbors(
        self,
        candidates: Sequence[WorkRecord],
        *,
        exclude_keys: set[str],
        relation: str,
        limit: int,
        warnings: list[str],
    ) -> tuple[EvaluatedWork, ...]:
        deduped: list[WorkRecord] = []
        seen = set(exclude_keys)
        for cand in candidates:
            key = _work_dedup_key(cand)
            if key not in seen:
                seen.add(key)
                deduped.append(cand)
        evaluated = await self._evaluate_works(
            deduped,
            relation=relation,
            warnings=warnings,
        )
        # Never surface theses in related papers; prioritize accepted top-venue works first.
        non_thesis = [
            ev for ev in evaluated if ev.gate.verdict is not GateVerdict.REJECT_THESIS
        ]
        non_thesis.sort(
            key=lambda ev: (
                0 if ev.gate.accepted else 1,
                -ev.work.cited_by_count,
                -(ev.work.publication_year or 0),
            )
        )
        return tuple(non_thesis[:limit])
