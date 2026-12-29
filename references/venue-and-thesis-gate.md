# Venue Admissibility and Three-Layer Thesis Veto Manual

This reference specifies the deterministic dual-gate admissibility pipeline enforced by `scripts/verify_gate.py` and `scripts/discover_scholar.py`, covering three-layer Bachelor's/Master's/PhD thesis rejection, top-venue main-track and journal-hosted conference admission, high-risk venue confusion traps, homonym disambiguation, and anti-bot Fail-Closed governance.

## Table of Contents

- [1. Dual-Gate Short-Circuit Pipeline and Exit Codes](#1-dual-gate-short-circuit-pipeline-and-exit-codes)
- [2. Gate A: Three-Layer Thesis and Dissertation Veto](#2-gate-a-three-layer-thesis-and-dissertation-veto)
  - [2.1 Structured API Metadata and Repository URL Signals](#21-structured-api-metadata-and-repository-url-signals)
  - [2.2 PDF First-Three-Pages Cover Inspection and False-Positive Isolation](#22-pdf-first-three-pages-cover-inspection-and-false-positive-isolation)
- [3. Gate B: Top-Venue Main-Track and Journal-Hosted Conference Rules](#3-gate-b-top-venue-main-track-and-journal-hosted-conference-rules)
  - [3.1 Whitelist Policy in config/venues.json](#31-whitelist-policy-in-configvenuesjson)
  - [3.2 Four High-Risk Venue Confusion Traps](#32-four-high-risk-venue-confusion-traps)
- [4. Homonym Disambiguation and Anti-Bot Fail-Closed Governance](#4-homonym-disambiguation-and-anti-bot-fail-closed-governance)

---

## 1. Dual-Gate Short-Circuit Pipeline and Exit Codes

Every candidate paper or scholar bibliography entry is evaluated in a strict short-circuit order, emitting an auditable `GateDecision` populated with `GateSignal` evidence records rather than fuzzy substring guesses:

| Evaluation Order | `GateVerdict` Enum Value | `verify_gate.py` Exit Code | Trigger Condition and Mandatory Downstream Action |
|---|---|:---:|---|
| **Step 1** | `reject_thesis` | **`3`** | API metadata type, BibTeX entry type, `arxiv_comment`, ETD/degree database URL, or PDF pages 1--3 match any Bachelor's, Master's, or PhD thesis signal -> **highest-priority veto; halt all reproduction and outreach immediately**. |
| **Step 2** | `reject_workshop_or_companion` | **`4`** | Matches a Workshop (`CVPRW`, `ICCVW`, `acl-srw`), Demo, Tutorial, Doctoral Consortium, Student Abstract, or Companion/Adjunct volume without `--allow-workshops` -> **reject from main-track pipeline**. |
| **Step 3** | `reject_findings_track` | **`4`** | Matches `Findings of ACL / EMNLP / NAACL` (e.g., DOI `findings-acl` or OpenAlex source `S4363605144`) without `--allow-findings` -> **report accurately as a Findings publication rather than main conference proceedings and stop**. |
| **Step 4** | `reject_unaccepted_preprint` | **`4`** | Exists solely as an `arXiv` (`10.48550/*`), `bioRxiv`, `SSRN`, or `posted-content` preprint, or carries status `Submitted to ...` / `Under review` with no verified peer-reviewed venue record -> **reject as unaccepted preprint**. |
| **Step 5** | `accept_top_venue` | **`0`** | At least one authoritative publication location matches a top-venue main conference track or whitelisted journal-hosted conference track in `config/venues.json` with zero conflicting negative signals -> **admit and emit normalized `canonical_venue`, `publication_year`, and `track`**. |
| **Fallback** | `reject_non_top_venue` | **`4`** | Published in a non-whitelisted conference, general journal, or unrecognized container -> **reject and report the actual publication container**. |

Run deterministic admissibility checks using session proxy environment variables:

```bash
# Verify whether an arXiv identifier has been accepted to a top-venue main track
uv run --directory paper-audit python scripts/verify_gate.py \
  --arxiv "2403.19926" \
  --output ./runs/gate_check.json

# Verify a local PDF file (automatically inspects metadata and cover pages 1-3)
uv run --directory paper-audit python scripts/verify_gate.py \
  --pdf "/path/to/candidate.pdf" \
  --output ./runs/pdf_gate_check.json
```

---

## 2. Gate A: Three-Layer Thesis and Dissertation Veto

No single bibliographic database catches every degree thesis: domestic theses frequently lack Crossref DOIs, while North American and European doctoral dissertations are routinely uploaded directly to arXiv with valid `arXiv:YYMM.NNNNN` identifiers. Gate A chains three independent layers; **a hit in any layer immediately returns `reject_thesis` (exit code `3`)**:

### 2.1 Structured API Metadata and Repository URL Signals

| Detection Layer | Source / Field | Exact `reject_thesis` Trigger Condition |
|---|---|---|
| **Layer 1: API Work Types** | OpenAlex / Crossref | `work_type == "dissertation"` or any `locations[].raw_type == "dissertation"`. |
| **Layer 1: API Work Types** | DataCite | `types.resourceTypeGeneral == "Dissertation"` or `types.bibtex in {"phdthesis", "mastersthesis"}`. |
| **Layer 1: DBLP & BibTeX** | `dblp_key` / `bibtex_type` | `dblp_key` starts with `"phd/"` or `"ms/"`; or BibTeX entry type is `@phdthesis`, `@mastersthesis`, or `@thesis`. |
| **Layer 1: arXiv Comments** | `arxiv_comment` / `title` | Matches `Ph.D. thesis`, `Doctoral dissertation`, `Master's thesis`, `M.Sc. thesis`, `M.Eng. thesis`, `M.Phil. thesis`, `Bachelor's thesis`, `Undergraduate thesis`, `Senior Honors Thesis`, `Diploma thesis`, `Licentiate thesis`, or `Habilitationsschrift` (catches arXiv-hosted theses such as `arXiv:2010.12992v1`). |
| **Layer 2: Domestic Degree Archives** | URL / Filename | CNKI thesis database identifiers (`dbcode`/`dbname` matching `CMFD`, `CDFD`, or `CDMD`, including year-suffixed database codes, `/cdmd/` paths, and `.nh` files) and Wanfang degree thesis URLs (`wanfangdata.com.cn` with `/thesis/` or `_type=degree`). |
| **Layer 2: International ETD Portals** | URL / DOI Segments | ProQuest PQDT (`proquest.com` containing `pqdt` or `dissertations-theses`), UK British Library `ethos.bl.uk`, French `theses.fr` / `tel.archives-ouvertes.fr` / `dumas.ccsd.cnrs.fr` (Bachelor's/Master's portal), `oatd.org`, `ndltd.org`, `ndltd.ncl.edu.tw`, institutional DSpace `/etd/` or `/thesis/` paths, and thesis DOI naming segments (`.the.`, `ddlp`). |

### 2.2 PDF First-Three-Pages Cover Inspection and False-Positive Isolation

When `--pdf` is supplied (or a candidate PDF is fetched), `pypdf` extracts text from **pages 1 through 3** and collapses typographic inter-character spacing common on formatted university title pages:

1. **Direct Degree-Cover Phrase Rejection**:
   - **English degree cover phrases**: `Bachelor's Thesis`, `Undergraduate Thesis`, `Senior Honors Thesis`, `Master's Thesis`, `Master's Dissertation`, `M.Sc. Thesis`, `M.Phil. Thesis`, `Ph.D. Dissertation`, `PhD Thesis`, `Doctoral Dissertation`, `submitted in partial fulfillment of the requirements for the degree of ...`, and committee approval headers (`Thesis Committee:`, `Dissertation Committee:`, `Approved by Supervisory Committee`).
   - **CJK degree-thesis cover phrases**: Standard university cover headers for undergraduate graduation theses/design projects, Bachelor's degree theses, Master's academic and professional degree theses, Doctoral dissertations, postdoctoral exit reports, and university thesis originality/copyright authorization pages, all encoded via `\uXXXX` Unicode escapes in `paper_audit/gate.py`.
2. **Cover Metadata Table Slot Co-Occurrence (`>= 3` Slots)**:
   - University thesis covers that render the main banner as vector outlines are still caught deterministically when **3 or more** of the 13 standard cover metadata table fields co-occur on pages 1--3 (`school code`, `classification number`, `security level`, `student ID`, `thesis advisor`, `degree level applied`, `academic major`, `professional degree category`, `training unit`, `submission date`, `defense date`, `degree-granting institution`, and `defense committee chair`, encoded via `\uXXXX` escapes in `paper_audit/gate.py`).
3. **Zero False-Positive Isolation for Peer-Reviewed Conference Papers**:
   - Gate A **never** scans end-of-paper `References` sections (top-venue papers legitimately cite `@phdthesis` entries) or trailing `Author Biographies` (IEEE/ACM transactions routinely state *"received the B.S. and Ph.D. degrees from..."*).
   - If page 1 immediately enters standard two-column paper prose (`Abstract` followed by `1. Introduction`), degree-phrase checks are restricted strictly to the title block, page header/footer, and first-page footnote zone so literature-review sentences cannot trigger false rejections.

---

## 3. Gate B: Top-Venue Main-Track and Journal-Hosted Conference Rules

### 3.1 Whitelist Policy in config/venues.json

All venue admission rules live outside code in `paper-audit/config/venues.json`, covering premier venues across Computer Vision (`CVPR`, `ICCV`, `ECCV`), Machine Learning (`NeurIPS`, `ICML`, `ICLR`), Artificial Intelligence (`AAAI`, `IJCAI`), Natural Language Processing (`ACL`, `EMNLP`, `NAACL`), Computer Graphics (`SIGGRAPH`, `SIGGRAPH Asia`), Data Management & IR (`KDD`, `WWW`, `SIGIR`, `VLDB`, `SIGMOD`, `ICDE`), Systems & Architecture (`OSDI`, `SOSP`, `NSDI`, `SIGCOMM`, `ASPLOS`, `ISCA`), Programming Languages & Software Engineering (`POPL`, `PLDI`, `ICFP`, `OOPSLA`, `ICSE`, `FSE`), Security (`CCS`, `IEEE S&P`, `USENIX Security`, `NDSS`), and Human-Computer Interaction (`CHI`). Default policy flags:

- `allow_workshops: false` (blocks every Workshop, Companion, Adjunct, Demo, Tutorial, and Student Abstract track).
- `allow_findings: false` (blocks `Findings of ACL / EMNLP / NAACL` unless `--allow-findings` is passed).
- `allow_top_journals_general: false` (standalone journal articles are not silently conflated with conference proceedings unless policy is reconfigured).
- `allow_journal_hosted_conference_tracks: true` (admits computer science conferences whose official proceedings appear as dedicated journal issues/volumes: `ACM TOG` Issue `4` and Issue `6` for `SIGGRAPH` and `SIGGRAPH Asia`, `PVLDB` for `VLDB`, `PACMMOD` for `SIGMOD`, `PACMPL` issues `POPL/PLDI/ICFP/OOPSLA`, and `PACMSE` for `FSE`).

### 3.2 Four High-Risk Venue Confusion Traps

| Confusion Trap | Naive Heuristic (Why It Fails) | Deterministic `paper-audit` Resolution |
|---|---|---|
| **DBLP `conf/cvpr/` Mixing `CVPRW`** | Checking `dblp_key.startswith("conf/cvpr/")` or `"CVPR" in venue` admits IEEE workshop DOIs (`10.1109/CVPRW.*`) as main-track CVPR papers. | Run negative workshop stripping first: inspect OpenAlex workshop source IDs (e.g., `S4363607748`), DOI regex `10.1109/(cvprw\|iccvw)`, CVF `/workshops/` URLs, and container/title tokens (`Workshop`, `Companion`, `Demo`, `Tutorial`). |
| **ACL Main Source ID Mixing `acl-srw`** | `ACL Student Research Workshop` shares OpenAlex `source_id` (`S4393915740`) with main-track `acl-long` papers. | Require ACL Anthology DOI or URL slugs to match `(acl\|emnlp\|naacl)-(long\|short\|main)` (or legacy `[PND]xx-[12]xxx` without workshop markers); route `findings-*` explicitly to `reject_findings_track`. |
| **arXiv-First Papers Retaining `journals/corr/`** | Reading only Semantic Scholar `externalIds.DBLP` (`journals/corr/abs-...`) misclassifies accepted NeurIPS/ICLR/CVPR papers as unaccepted preprints. | Aggregate all `locations[]` across OpenAlex and Crossref DOIs and take the highest verified peer-reviewed status while preserving `arxiv_id` for TeX e-print contact and equation inspection. |
| **Prefix Collisions with Lookalike Conferences** | Matching `"International Conference on Machine Learning" in venue` admits `ICMLA` (`S4306419645`); substring `"AAAI"` admits `AIIDE` (`S4387284112`). | Forbid loose substring/prefix matching; require exact `openalex_source_ids`, normalized `exact_names`, bounded `doi_patterns`, or official proceedings `url_patterns`. |

---

## 4. Homonym Disambiguation and Anti-Bot Fail-Closed Governance

1. **Mandatory Homonym Disambiguation (Exit Code `2` Branch)**:
   - Academic graphs frequently contain multiple distinct researchers sharing an identical full name across disciplines (for example, querying `"Wenwu Yang"` in OpenAlex returns 5 distinct profiles spanning chemistry, materials science, and computer vision/human pose estimation `A5102009341`).
   - Always pass available `--institution`, `--topic`, or `--orcid` hints to `scripts/discover_scholar.py`. Whenever top-scoring candidates remain tied or ambiguous, the script exits with code **`2`** (`AmbiguousAuthorError`) and emits each candidate's `openalex_id`, `orcid`, `institutions`, `top_topics`, `works_count`, and `cited_by_count`.
   - On exit code `2`, **stop and ask the user to confirm the target `openalex_id`**, then re-run with `--author-id A...`. Never merge works across homonymous authors using string containment (`"Name" in author`).
2. **Anti-Bot Challenge Fail-Closed Rule**:
   - Upstream endpoints such as `dblp.org` (`HTTP 202` HTML Anubis Proof-of-Work challenge) or unauthenticated `api2.openreview.net` (`HTTP 403 ChallengeRequiredError`) may block automated HTTP requests.
   - Provider clients immediately raise `ProviderChallengeError`, log the degradation under `provider_warnings`, and complete verification exclusively through compliant open APIs (**OpenAlex** batch pipe filters, **Crossref** with concurrency `<= 3`, **DataCite**, **arXiv Atom** throttled `>= 3.1s`, and **HuggingFace Hub** `/api/papers/{arxiv_id}` + `/api/models?filter=arxiv:{arxiv_id}`). Never solve, click through, or bypass any anti-bot challenge.
