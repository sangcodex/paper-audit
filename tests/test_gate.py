"""Unit and boundary tests for Gate A (thesis exclusion) and Gate B (top-venue)."""

from __future__ import annotations

from pathlib import Path

import pytest

from paper_audit.base import GateVerdict, WorkLocation, WorkRecord
from paper_audit.gate import VenueThesisGate

_VENUES_JSON = Path(__file__).resolve().parent.parent / "config" / "venues.json"


@pytest.fixture()
def gate() -> VenueThesisGate:
    return VenueThesisGate.from_json(_VENUES_JSON)


def test_gate_a_rejects_cnki_proquest_bibtex_and_arxiv_phd_thesis(
    gate: VenueThesisGate,
) -> None:
    # 1. CNKI Master's thesis database URL (dbname=CMFD)
    cnki_work = WorkRecord(
        title="Lightweight Object Detection with Improved Attention",
        locations=(
            WorkLocation(
                landing_page_url="https://kns.cnki.net/kcms/detail/detail.aspx?dbname=CMFD202401&filename=10240001.nh"
            ),
        ),
    )
    res_cnki = gate.evaluate(cnki_work)
    assert res_cnki.verdict is GateVerdict.REJECT_THESIS

    cnki_year_only = WorkRecord(title="Master Thesis Without NH Suffix")
    assert (
        gate.evaluate(
            cnki_year_only,
            raw_url="https://kns.cnki.net/kcms2/article/abstract?dbname=CMFD202401",
        ).verdict
        is GateVerdict.REJECT_THESIS
    )

    # 2. ProQuest dissertation URL
    pq_work = WorkRecord(title="Deep Visual Representations")
    res_pq = gate.evaluate(
        pq_work,
        raw_url="https://www.proquest.com/docview/2812345678/pqdt?accountid=123",
    )
    assert res_pq.verdict is GateVerdict.REJECT_THESIS

    # 3. Real arXiv PhD thesis (arXiv:2010.12992v1, arxiv:comment == "PhD thesis")
    arxiv_thesis = WorkRecord(
        title="Max-plus modeling of traffic on passenger railway lines",
        arxiv_id="2010.12992",
        arxiv_comment="PhD thesis",
    )
    res_arxiv_thesis = gate.evaluate(arxiv_thesis)
    assert res_arxiv_thesis.verdict is GateVerdict.REJECT_THESIS
    assert any("thesis" in s.matched_value.lower() for s in res_arxiv_thesis.signals)

    # 4. BibTeX @mastersthesis & DBLP phd/ prefix
    bib_thesis = WorkRecord(title="Compiler Optimizations", bibtex_type="@mastersthesis")
    assert gate.evaluate(bib_thesis).verdict is GateVerdict.REJECT_THESIS

    dblp_thesis = WorkRecord(title="Type Systems", dblp_key="phd/dnb/Example24")
    assert gate.evaluate(dblp_thesis).verdict is GateVerdict.REJECT_THESIS


def test_gate_a_rejects_bilingual_pdf_thesis_covers_including_spaced_cjk_and_slots(
    gate: VenueThesisGate,
) -> None:
    dummy = WorkRecord(title="Uploaded Local PDF")

    # 1. Spaced Chinese Master's degree thesis banner (\u7855 \u58eb \u5b66 \u4f4d \u8bba \u6587)
    zh_master_cover = "XX \u5927 \u5b66\n\u7855 \u58eb \u5b66 \u4f4d \u8bba \u6587\n2025"
    assert (
        gate.evaluate(dummy, pdf_pages_text=(zh_master_cover,)).verdict
        is GateVerdict.REJECT_THESIS
    )

    # 2. Chinese Undergraduate graduation design (\u672c\u79d1\u6bd5\u4e1a\u8bbe\u8ba1)
    zh_bachelor_cover = "\u672c\u79d1\u6bd5\u4e1a\u8bbe\u8ba1\n\u9898\u76ee: Pose Demo"
    assert (
        gate.evaluate(dummy, pdf_pages_text=(zh_bachelor_cover,)).verdict
        is GateVerdict.REJECT_THESIS
    )

    # 3. English doctoral cover statement
    en_phd_cover = (
        "A dissertation submitted in partial fulfillment of the requirements "
        "for the degree of Doctor of Philosophy in Computer Science."
    )
    assert (
        gate.evaluate(dummy, pdf_pages_text=(en_phd_cover,)).verdict
        is GateVerdict.REJECT_THESIS
    )

    # 4. Vector-art title missing text, caught by >= 3 Chinese cover metadata slots:
    # \u5b66\u6821\u4ee3\u7801 (school code), \u5bc6\u7ea7 (security), \u6307\u5bfc\u6559\u5e08 (advisor), \u5b66\u53f7 (student ID)
    slot_only_cover = (
        "\u5b66\u6821\u4ee3\u7801: 10335  \u5bc6\u7ea7: \u516c\u5f00\n"
        "\u5b66\u53f7: 22021099\n\u6307\u5bfc\u6559\u5e08: Prof. Zhang"
    )
    res_slots = gate.evaluate(dummy, pdf_pages_text=(slot_only_cover,))
    assert res_slots.verdict is GateVerdict.REJECT_THESIS
    assert any(s.rule_id == "gate_a.pdf_cover_slot_cooccurrence" for s in res_slots.signals)


def test_gate_a_does_not_false_positive_on_references_or_intro_citing_a_thesis(
    gate: VenueThesisGate,
) -> None:
    cvpr_work = WorkRecord(
        title="Video-Based Human Pose Regression via Decoupled Space-Time Aggregation",
        doi="10.1109/cvpr52733.2024.00103",
        publication_year=2024,
        work_type="conference-paper",
        locations=(WorkLocation(source_id="S4210176548", source_name="CVPR"),),
    )
    page1 = (
        "Video-Based Human Pose Regression\nJijie He, Wenwu Yang*\n"
        "Abstract\nWe propose DSTA.\n"
        "1. Introduction\nUnlike an earlier PhD thesis [12] and Master's thesis [14], "
        "our method runs end-to-end.\n"
    )
    page2 = (
        "2. Related Work\nPose regression...\n"
        "References\n[12] A. Krizhevsky. Master's thesis, University of Toronto, 2009.\n"
        "[14] B. Smith. PhD dissertation, MIT, 2020.\n"
    )
    decision = gate.evaluate(cvpr_work, pdf_pages_text=(page1, page2))
    assert decision.verdict is GateVerdict.ACCEPT_TOP_VENUE
    assert decision.canonical_venue == "CVPR"


def test_gate_b_rejects_cvprw_and_acl_srw_even_with_shared_dblp_or_source_id(
    gate: VenueThesisGate,
) -> None:
    # Trap 1: DBLP puts CVPRW inside conf/cvpr/ (live case 10.1109/CVPRW.2006.124)
    cvprw_dblp = WorkRecord(
        title="Model Selection Within a Bayesian Approach",
        doi="10.1109/cvprw.2006.124",
        dblp_key="conf/cvpr/ZhouDP06",
        venue_name="2006 Conference on Computer Vision and Pattern Recognition Workshop (CVPRW'06)",
        publication_year=2006,
    )
    assert (
        gate.evaluate(cvprw_dblp).verdict is GateVerdict.REJECT_WORKSHOP_OR_COMPANION
    )

    # OpenAlex 2024 CVPRW source_id S4363607748
    cvprw_2024 = WorkRecord(
        title="Workshop Pose Paper",
        doi="10.1109/cvprw63382.2024.00138",
        locations=(WorkLocation(source_id="S4363607748", source_name="CVPRW"),),
    )
    assert (
        gate.evaluate(cvprw_2024).verdict is GateVerdict.REJECT_WORKSHOP_OR_COMPANION
    )

    # Trap 2: ACL Student Research Workshop shares S4393915740 with ACL Main
    acl_srw = WorkRecord(
        title="Student NLP Paper",
        doi="10.18653/v1/2024.acl-srw.1",
        venue_name="Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 4: Student Research Workshop)",
        locations=(
            WorkLocation(
                source_id="S4393915740",
                source_name="Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 4: Student Research Workshop)",
            ),
        ),
    )
    assert gate.evaluate(acl_srw).verdict is GateVerdict.REJECT_WORKSHOP_OR_COMPANION


def test_gate_b_separates_findings_and_rejects_unaccepted_preprints_and_lookalikes(
    gate: VenueThesisGate,
) -> None:
    findings_acl = WorkRecord(
        title="Findings NLP Paper",
        doi="10.18653/v1/2024.findings-acl.1",
        venue_name="Findings of the Association for Computational Linguistics ACL 2024",
        locations=(WorkLocation(source_id="S4363605144"),),
    )
    assert gate.evaluate(findings_acl).verdict is GateVerdict.REJECT_FINDINGS_TRACK
    allowed = gate.evaluate(findings_acl, allow_findings=True)
    assert allowed.verdict is GateVerdict.ACCEPT_TOP_VENUE
    assert allowed.track == "findings"

    pure_arxiv = WorkRecord(
        title="Fresh Preprint",
        arxiv_id="2501.00001",
        doi="10.48550/arxiv.2501.00001",
        work_type="preprint",
        venue_name="arXiv",
    )
    assert gate.evaluate(pure_arxiv).verdict is GateVerdict.REJECT_UNACCEPTED_PREPRINT

    openreview_rejected = WorkRecord(
        title="Rejected Submission",
        venue_name="Submitted to ICLR 2025",
    )
    assert (
        gate.evaluate(openreview_rejected).verdict
        is GateVerdict.REJECT_UNACCEPTED_PREPRINT
    )

    # ICMLA lookalike (S4306419645) must not match ICML (S4306419644)
    icmla = WorkRecord(
        title="Applied ML Paper",
        venue_name="International Conference on Machine Learning and Applications",
        locations=(
            WorkLocation(
                source_id="S4306419645",
                source_name="International Conference on Machine Learning and Applications",
            ),
        ),
    )
    assert gate.evaluate(icmla).verdict is GateVerdict.REJECT_NON_TOP_VENUE


def test_gate_b_accepts_cvpr_with_stale_corr_key_and_siggraph_tog_journal_track(
    gate: VenueThesisGate,
) -> None:
    # Trap 4: Preprint-first CVPR 2024 paper retaining journals/corr/ in S2 DBLP field
    dsta = WorkRecord(
        title="Video-Based Human Pose Regression via Decoupled Space-Time Aggregation",
        openalex_id="W4402753719",
        doi="10.1109/cvpr52733.2024.00103",
        arxiv_id="2403.19926",
        dblp_key="journals/corr/abs-2403-19926",
        publication_year=2024,
        work_type="conference-paper",
        venue_name="2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
        locations=(
            WorkLocation(
                source_id="S4210176548",
                source_name="2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
                source_type="conference",
            ),
            WorkLocation(
                source_name="arXiv",
                source_type="repository",
                landing_page_url="http://arxiv.org/abs/2403.19926",
            ),
        ),
    )
    res_dsta = gate.evaluate(dsta)
    assert res_dsta.verdict is GateVerdict.ACCEPT_TOP_VENUE
    assert res_dsta.canonical_venue == "CVPR"
    assert res_dsta.track == "main"

    # Trap 3: SIGGRAPH 2023 Journal Track in ACM Transactions on Graphics Issue 4
    gaussians = WorkRecord(
        title="3D Gaussian Splatting for Real-Time Radiance Field Rendering",
        doi="10.1145/3592433",
        publication_year=2023,
        work_type="article",
        venue_name="ACM Transactions on Graphics",
        volume="42",
        issue="4",
        locations=(
            WorkLocation(
                source_id="S185367456",
                source_name="ACM Transactions on Graphics",
                source_type="journal",
                issn_l="0730-0301",
            ),
        ),
    )
    res_sig = gate.evaluate(gaussians)
    assert res_sig.verdict is GateVerdict.ACCEPT_TOP_VENUE
    assert res_sig.canonical_venue == "SIGGRAPH"
    assert res_sig.track == "journal-track"

    # Regular ACM TOG Issue 2 (not Issue 4 or 6) should not claim SIGGRAPH track
    tog_regular = WorkRecord(
        title="Regular TOG Article",
        doi="10.1145/3500000",
        publication_year=2023,
        work_type="article",
        venue_name="ACM Transactions on Graphics",
        volume="42",
        issue="2",
        locations=(
            WorkLocation(
                source_id="S185367456",
                source_name="ACM Transactions on Graphics",
                issn_l="0730-0301",
            ),
        ),
    )
    assert gate.evaluate(tog_regular).verdict is GateVerdict.REJECT_NON_TOP_VENUE
