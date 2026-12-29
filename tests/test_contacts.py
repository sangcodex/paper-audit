"""Unit and boundary tests for First + Corresponding Author contact extraction."""

from __future__ import annotations

import httpx

from paper_audit.base import WorkAuthorEntry, WorkRecord
from paper_audit.contacts import ContactExtractor, expand_grouped_emails, strip_latex_comments
from paper_audit.providers import GitHubRepoClient


def test_real_2403_19926_tex_strips_commented_template_and_old_emails() -> None:
    dsta_main_tex = r"""
%%%%%%%%% TITLE - PLEASE UPDATE
\title{Video-Based Human Pose Regression via Decoupled Space-Time Aggregation}

%%%%%%%%% AUTHORS - PLEASE UPDATE
\author{Jijie He, Wenwu Yang\thanks{Correspondence Author (wwyang@zjgsu.edu.cn)}\\
Zhejiang Gongshang University, China
%Institution1 address\\
%{\tt\small firstauthor@i1.org}
%\and
%Wenwu Yang\thanks{Correspondence Author (wwyang@mail.zjgsu.edu.cn)}\\
%{\tt\small wwyang@mail.zjgsu.edu.cn}
}
\begin{document}
\maketitle
\begin{abstract}
Project page: https://github.com/zgspose/DSTA.
\end{abstract}
"""
    stripped = strip_latex_comments(dsta_main_tex)
    assert "firstauthor@i1.org" not in stripped
    assert "wwyang@mail.zjgsu.edu.cn" not in stripped

    extractor = ContactExtractor()
    ledger = extractor.extract_from_sources(
        paper_id="arXiv:2403.19926",
        authors=(
            WorkAuthorEntry(name="Jijie He", position="first", is_corresponding=False),
            WorkAuthorEntry(
                name="Wenwu Yang",
                position="last",
                is_corresponding=True,
                orcid="0000-0002-9840-1974",
            ),
        ),
        tex_files={"main.tex": dsta_main_tex},
    )

    assert len(ledger.first_authors) == 1
    assert ledger.first_authors[0].name == "Jijie He"
    assert ledger.first_authors[0].email is None
    assert ledger.first_authors[0].missing_reason == "not_published_in_primary_sources"

    assert len(ledger.corresponding_authors) == 1
    assert ledger.corresponding_authors[0].name == "Wenwu Yang"
    assert ledger.corresponding_authors[0].email == "wwyang@zjgsu.edu.cn"
    assert "thanks_note" in ledger.corresponding_authors[0].provenance
    assert ledger.unassigned_paper_emails == ()


def test_curly_brace_grouped_emails_and_yolov9_mamba_positional_bijection() -> None:
    expanded = expand_grouped_emails(r"{\tt\small \{alice, bob | charlie\}@cs.univ.edu}")
    assert "alice@cs.univ.edu" in expanded
    assert "bob@cs.univ.edu" in expanded
    assert "charlie@cs.univ.edu" in expanded

    yolov9_tex = r"""
    \author{
        Chien-Yao Wang$^{1, 2}$, I-Hau Yeh$^{2}$, and Hong-Yuan Mark Liao$^{1, 2, 3}$ \\
        $^{1}$Institute of Information Science, Academia Sinica, Taiwan \\
        {\tt\small kinyiu@iis.sinica.edu.tw, ihyeh@emc.com.tw, and liao@iis.sinica.edu.tw}
    }
    """
    extractor = ContactExtractor()
    yolo_ledger = extractor.extract_from_sources(
        paper_id="arXiv:2402.13616",
        authors=(
            WorkAuthorEntry(name="Chien-Yao Wang", position="first"),
            WorkAuthorEntry(name="I-Hau Yeh", position="middle"),
            WorkAuthorEntry(name="Hong-Yuan Mark Liao", position="last"),
        ),
        tex_files={"yolov9_arxiv.tex": yolov9_tex},
    )
    assert yolo_ledger.first_authors[0].email == "kinyiu@iis.sinica.edu.tw"
    assert yolo_ledger.corresponding_authors[0].name == "Hong-Yuan Mark Liao"
    assert yolo_ledger.corresponding_authors[0].email == "liao@iis.sinica.edu.tw"

    mamba_tex = r"""
    \usepackage{authblk}
    \author[$^1$]{Albert Gu\thanks{Equal contribution.}}
    \author[$^2$]{Tri Dao\thanks{Equal contribution. Corresponding author.}}
    \affil[$^1$]{Carnegie Mellon University}
    \affil[$^2$]{Princeton University}
    \affil[ ]{{\texttt{\{agu, tri\}@research.org}}}
    """
    mamba_ledger = extractor.extract_from_sources(
        paper_id="arXiv:2312.00752",
        authors=(
            WorkAuthorEntry(name="Albert Gu", position="first"),
            WorkAuthorEntry(name="Tri Dao", position="last"),
        ),
        tex_files={"main.tex": mamba_tex},
    )
    assert len(mamba_ledger.first_authors) == 2
    assert mamba_ledger.first_authors[0].email == "agu@research.org"
    assert mamba_ledger.first_authors[1].email == "tri@research.org"
    assert mamba_ledger.corresponding_authors[0].name == "Tri Dao"
    assert mamba_ledger.corresponding_authors[0].email == "tri@research.org"


def test_pdf_page1_mid_introduction_footnote_extraction() -> None:
    # Mirrors real pypdf output of 2403.19926.pdf where two-column footnote
    # appears interleaved inside 1. Introduction rather than before Abstract.
    page1_text = (
        "Video-Based Human Pose Regression via Decoupled Space-Time Aggregation\n"
        "Jijie He, Wenwu Yang*\n"
        "Zhejiang Gongshang University, China\n"
        "Abstract\n"
        "We propose DSTA. Project page: https://github.com/zgspose/DSTA.\n"
        "1. Introduction\n"
        "Human pose estimation has been extensively studied in the\n"
        "*Correspondence Author (wwyang@zjgsu.edu.cn)\n"
        "Figure 1. Overview of our framework.\n"
    )
    extractor = ContactExtractor()
    ledger = extractor.extract_from_sources(
        paper_id="arXiv:2403.19926",
        authors=(
            WorkAuthorEntry(name="Jijie He", position="first"),
            WorkAuthorEntry(name="Wenwu Yang", position="last"),
        ),
        pdf_pages=((1, page1_text),),
    )
    assert ledger.first_authors[0].email is None
    assert ledger.corresponding_authors[0].name == "Wenwu Yang"
    assert ledger.corresponding_authors[0].email == "wwyang@zjgsu.edu.cn"
    assert "pdf_text:page_1" in ledger.corresponding_authors[0].provenance


async def test_github_commit_keeps_shared_lab_account_out_of_first_author_email() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "zgspose/DSTA/commits" in str(request.url):
            return httpx.Response(
                200,
                json=[
                    {
                        "commit": {"author": {"name": "zgspose", "email": "juskino@qq.com"}},
                        "author": {"login": "zgspose"},
                    },
                    {
                        "commit": {
                            "author": {
                                "name": "Jijie He",
                                "email": "12345+jijie@users.noreply.github.com",
                            }
                        },
                        "author": {"login": "jijie"},
                    },
                ],
            )
        return httpx.Response(
            200,
            json=[
                {
                    "commit": {
                        "author": {"name": "Jijie He", "email": "hejijie@verified-lab.edu.cn"}
                    },
                    "author": {"login": "jijiehe"},
                }
            ],
        )

    work = WorkRecord(
        title="Video-Based Human Pose Regression via Decoupled Space-Time Aggregation",
        authors=(
            WorkAuthorEntry(name="Jijie He", position="first"),
            WorkAuthorEntry(name="Wenwu Yang", position="last", is_corresponding=True),
        ),
    )
    tex = {"main.tex": r"\author{Jijie He, Wenwu Yang\thanks{Correspondence Author (wwyang@zjgsu.edu.cn)}}"}

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        gh = GitHubRepoClient(client=http, base_url="https://api.github.com")
        extractor = ContactExtractor(github=gh)

        # Case 1: Shared lab account 'zgspose' + noreply address -> first author stays None!
        ledger_shared = await extractor.extract_contacts(
            work=work,
            tex_files=tex,
            repo_url="https://github.com/zgspose/DSTA",
        )
        assert ledger_shared.first_authors[0].email is None
        assert ledger_shared.repo_maintainer_contacts == ("zgspose <juskino@qq.com>",)

        # Case 2: Exact verified full-name commit author -> binds with commit provenance
        ledger_verified = await extractor.extract_contacts(
            work=work,
            tex_files=tex,
            repo_url="https://github.com/jijiehe/DSTA-personal",
        )
        assert ledger_verified.first_authors[0].email == "hejijie@verified-lab.edu.cn"
        assert (
            ledger_verified.first_authors[0].provenance
            == "github_commit_verified_name:jijiehe/DSTA-personal"
        )
