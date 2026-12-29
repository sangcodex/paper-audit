# paper-audit

[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a?style=flat-square)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-2563eb?style=flat-square&logo=python&logoColor=white)](./pyproject.toml)
[![Agent Skill: SKILL.md (100% EN)](https://img.shields.io/badge/Agent_Skill-SKILL.md_(100%25_EN)-059669?style=flat-square)](./SKILL.md)
[![Multi-Agent: /swarm Ready](https://img.shields.io/badge/Multi--Agent-%2Fswarm_Ready-0284c7?style=flat-square)](#멀티-에이전트-병렬-오케스트레이션-및-제로베이스-클린룸-재현)
[![Venue Gate: Top Conferences Only](https://img.shields.io/badge/Venue_Gate-Top_Conferences_Only-7c3aed?style=flat-square)](#최우수-학술대회-게이트-및-학위논문-원천-차단)
[![Outreach: HITL Locked](https://img.shields.io/badge/Outreach-HITL_Locked-d97706?style=flat-square)](#합리적-회의주의-필터-및-아웃리치-거버넌스-매트릭스)

[English](./README.md) | [简体中文](./README.zh.md) | [繁體中文](./README.zh-TW.md) | [日本語](./README.ja.md) | **한국어**

동명이인 연구자 식별 및 인용 그래프 탐색, 동료 심사를 거친 최우수 학술대회(Top-Venue) 논문의 공식 구현 감사 및 제로베이스(From-Zero) 클린룸 재현, 영속적 버그·실험 원장 추적, 4단계 합리적 회의주의 필터 기반의 불일치 판정, 인간 승인(HITL) 게이트가 적용된 학술 아웃리치 초안 작성을 수행하는 자율형 멀티 에이전트 Agent Skill 겸 결정론적 비동기 Python CLI 툴킷입니다.

> [!IMPORTANT]
> **엄격한 적용 범위 및 자율 안전 경계:**
> 1. **최우수 학술대회(Top-Venue) 논문 한정 (학위논문 원천 차단)**: 다중 신호 이중 게이트는 검증된 최우수 학술대회 본회의(Main Track) 채택 논문(및 `SIGGRAPH / ACM TOG`, `PVLDB`, `PACMPL`, `SIGMOD`, `FSE` 등 허용된 저널 연계 트랙)만 통과시키며, 환경 구성을 시작하기 전에 **학사·석사·박사 학위논문**을 결정론적으로 원천 차단(`reject_thesis`, 종료 코드 `3`)합니다.
> 2. **멀티 에이전트 병렬 오케스트레이션 및 제로베이스(From-Zero) 검증 사다리**: 사전 사고 설계(`ThinkingPlan`), 4역할 병렬 에이전트 분담, 공식 코드가 없거나 불완전할 때 작동하는 5단계 클린룸 검증 사다리(`Z1..Z5`), 동일 크래시 무한 재시도를 차단(종료 코드 `7`)하는 원자적 JSONL 버그·실험 원장(`manage_ledger.py`)을 통합합니다.
> 3. **정직한 하드웨어 경계 산정**: 호스트 연산 백엔드를 자동 감지하여 `linux_nvidia_cuda` 전체 벤치마크 재현과 `macos_arm64_no_cuda` / `cpu_only_no_cuda` 정적 코드 감사·사전학습 가중치 `state_dict` 검증·`CPU FP32` 부분집합 스모크 검증을 엄격히 구분하며, CUDA 처리량을 외삽하거나 `MPS` 전용 수치 편차를 논문 결함으로 단정하지 않습니다.
> 4. **인간 승인(HITL) 게이트 기반 외부 발송 잠금**: GitHub Issue, `--legacy-*` 하위 호환 플래그를 보존하는 최소 외과적 PR, **교신저자(Corresponding Author) + 제1저자(First Author)** 공동 수신 학술 문의 이메일은 오직 로컬 사전 검토 초안으로만 생성되며 자율적인 외부 네트워크 쓰기나 이메일 발송은 절대 실행되지 않습니다.

## 시스템 아키텍처

```mermaid
flowchart LR
    A["연구자명 / 논문 식별자 입력"] --> B{"Gate A/B: 학위논문 원천 차단 및 최우수 학술대회 검증"}
    B -- "학위논문 / Workshop / 미채택 프리프린트" --> X["결정론적 거부 (종료 코드 3 또는 4)"]
    B -- "accept_top_venue (종료 코드 0)" --> C["ThinkingPlan 및 멀티 에이전트 병렬 팬아웃"]
    C --> D1["Track A/B: 공식 산출물 감사 (--exclude-newer & strict state_dict)"]
    C --> D2["Track C: 제로베이스(From-Zero) 5단계 클린룸 구현 (Z1..Z5)"]
    D1 --> E["영속적 버그 및 실험 원장 (manage_ledger.py)"]
    D2 --> E
    E --> F{"4단계 합리적 회의주의 필터 & do(X) 반증 실험"}
    F --> G["로컬 HITL 사전 검토 패킷 (Issue / 외과적 PR / 제1+교신저자 이메일)"]
```

## 멀티 에이전트 병렬 오케스트레이션 및 제로베이스 클린룸 재현

### 1. 4역할 멀티 에이전트 병렬 토폴로지

| 에이전트 역할 | 담당 CLI 엔트리포인트 및 핵심 책임 | 격리 원칙 및 자체 채점 금지 경계 |
| :--- | :--- | :--- |
| `Scout & Gatekeeper` | `discover_scholar.py`, `verify_gate.py`, `extract_contacts.py`; 동명이인 식별, Gate A/B 증거 체인, 검증된 제1저자+교신저자 연락처 원장 | 서지·연락처 읽기 전용 탐색; 종료 코드 `2`, `3`, `4` 발생 시 하위 파이프라인 즉시 중단 |
| `Math-to-Code & Leakage Auditor` | 정적 `Eq. (1..N) -> commit:file:line` 추적, 8대 침묵 텐서/평가 버그 스캔, 학습/평가 데이터 누수 감사, `manage_ledger.py log-bug` | 대상 저장소 및 TeX 원고 읽기 전용 감사; 모델이나 학습 스크립트 직접 수정 금지 |
| `Env & From-Zero Builder` | `audit_environment.py`, `audit_checkpoint.py`, `manage_ledger.py track-module / log-run`; `--exclude-newer` 잠금, 공식 실행 또는 `from_zero` 구현 | 격리된 워크트리 및 `runs/<paper-slug>/` 전담; 본인이 구현한 재현 지표의 자체 최종 승인 금지 |
| `Skeptic & Independent Verifier` | 독립 시드·서브셋 재검증, 단일 변수 `do(X)` 반증 실험, 7항목 무과실 설명 소거 확인, `preflight_outreach.py` | Builder 로그와 `REPRODUCTION_LOG.md` 독립 감사; `unverified_hypothesis` 강등 및 HITL 게이트 강제 |

### 2. 제로베이스(From-Zero) 클린룸 5단계 검증 사다리 (Z1..Z5)

| 게이트 | 클린룸 검증 필수 요건 | 원장 상태 강제 계약 (`manage_ledger.py`) |
| :---: | :--- | :--- |
| `Z1` | **텐서 형상 및 Dtype 불변성**: 논문의 모든 수식 모듈에 기호적 텐서 차원(`B, T, J, C`) 및 `dtype` 단언문 명시 | `track-module --shape-ok`; 논문에 미기재된 하이퍼파라미터는 `missing_spec_for_from_zero`로 기록 |
| `Z2` | **유한 기울기 흐름 및 마스크 격리**: 모든 학습 파라미터의 비영(non-zero) 유한 기울기(`NaN`/`Inf` 없음), 인과/패딩 마스크 및 `stop-grad` 경계 검증 | `track-module --grad-ok`; 기울기 격리 통과 전까지 본 학습 루프 진입 차단 |
| `Z3` | **추론 결정론 및 배치 크기 불변성**: 고정 시드 `model.eval()`에서 `B=1`과 `B=8` 출력이 허용 오차(`atol=1e-5`) 내 일치함을 보장 | `track-module --det-ok`; 배치 통계량 누수 및 샘플 간 reshape 혼입 제거 |
| `Z4` | **단일 미니배치 과적합**: 전체 데이터셋 에포크를 시작하기 전에 고정 미니배치(`8-32` 샘플)에서 $\ge 90\%$ 손실 감소 달성 | `track-module --overfit-ok` (전체 학습 전 `all_sanity_gates_passed == True` 필수) |
| `Z5` | **동일 루프 단순 베이스라인 절제 비교**: 동일한 학습 루프와 연산 예산에서 단순 베이스라인 대비 제안 모듈의 실질적 성능 향상 입증 | `track-module --ablation-note "..."` 및 `log-run --stage counter_experiment` 연동 |

## 빠른 시작

### 1. 자연어 자율 에이전트 프롬프트

- **원클릭 연구자 식별 및 인용 그래프 탐색**:
  > *"연구자 `Wenwu Yang`(`Zhejiang Gongshang University`, `pose estimation`)의 동명이인을 식별하고, 전체 저작물과 상·하류 관련 논문에 대해 최우수 학술대회 게이트 및 학위논문 원천 차단을 적용한 뒤, 공식 저장소와 가중치를 찾아 재현 우선순위를 매겨줘."*
- **멀티 에이전트 연속 공식 재현 및 가중치 감사**:
  > *"`arXiv:2403.19926`에 대해 연속 멀티 에이전트 재현 감사를 실행해줘: `ThinkingPlan`과 `Claim Ledger`를 초기화하고, `--exclude-newer`로 의존성을 잠그고, 공식 가중치 `state_dict` 엄격 일치를 검증하며, `manage_ledger.py --block-duplicate-retry`로 모든 실행과 불일치를 기록한 뒤 내 호스트의 `honest_boundary_tag` 경계 안에서 보고해줘."*
- **제로베이스(From-Zero) 클린룸 재현 및 영속적 버그 원장 감사**:
  > *"채택된 최우수 학술대회 논문 `<Paper ID>`의 핵심 모듈을 `from_zero` 모드로 게이트 `Z1..Z5`에 따라 클린룸 재현하고, 미기재 하이퍼파라미터와 수식-코드 불일치를 `bug_ledger.jsonl`에 기록한 뒤 4단계 합리적 회의주의 필터를 거쳐 로컬 HITL 아웃리치 초안을 생성해줘."*

### 2. 결정론적 CLI 명령 실행

모든 네트워크 명령은 프로세스 경계에서 아웃바운드 프록시 설정(`HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` 또는 `.env`)을 단 한 번 읽으며 하드코딩된 프록시 포트를 일절 포함하지 않습니다:

```bash
cp .env.example .env
# .env 파일에 현재 세션의 HTTPS_PROXY / HTTP_PROXY 및 SCHOLARLY_CONTACT_EMAIL 설정

# 1. 동명이인 연구자 식별, 전체 논문 + 상하류 그래프 게이트 감사 및 공식 저장소/가중치 탐색
uv run python scripts/discover_scholar.py \
  --author "Wenwu Yang" --institution "Zhejiang Gongshang University" --topic "pose estimation" \
  --enrich-artifacts --output ./runs/wenwu_yang_dossier.json --markdown-output ./runs/wenwu_yang_dossier.md

# 2. 단일 논문 적격성 검증 (종료 코드 0: accept_top_venue, 3: reject_thesis, 4: 기타 거부)
uv run python scripts/verify_gate.py --arxiv "2403.19926" --output ./runs/dsta/gate_decision.json

# 3. 검증된 제1저자(공동 1저자 포함) + 교신저자 이메일 추출 (추측 제로, 미공개 시 null 유지)
uv run python scripts/extract_contacts.py \
  --arxiv "2403.19926" --repo "https://github.com/zgspose/DSTA" --output ./runs/dsta/contacts.json

# 4. 호스트 정직한 하드웨어 경계 감지, 커스텀 CUDA 커널 스캔 및 시점 고정 잠금 파일 컴파일
uv run python scripts/audit_environment.py \
  --repo-dir ./runs/dsta/repo --compile-lock ./runs/dsta/env_manifest.lock.txt --output ./runs/dsta/environment_report.json

# 5. 8 MiB 스트리밍 SHA256 + safetensors / pickletools 허용목록 + weights_only=True 엄격 키 감사
uv run python scripts/audit_checkpoint.py \
  --checkpoint ./runs/dsta/weights/model.safetensors --expected-keys-json ./runs/dsta/expected_keys.json \
  --strip-prefix "module." --output ./runs/dsta/checkpoint_audit.json

# 6. ThinkingPlan 초기화, From-Zero 게이트 추적, 중복 재시도 방지 버그/실행 기록 및 상태 조회
uv run python scripts/manage_ledger.py --run-dir ./runs/dsta init \
  --paper-id "arxiv:2403.19926" --title "DSTA" --venue "CVPR 2024" --mode from_zero \
  --hypothesis "5-frame T=2 window reproduces Table 1 mAP"
uv run python scripts/manage_ledger.py --run-dir ./runs/dsta plan \
  --risk "Public release hardcodes 3-frame loader" --assign auditor="Trace Eq. 1-10" --assign builder="Build Z1-Z5 module"
uv run python scripts/manage_ledger.py --run-dir ./runs/dsta track-module \
  --module-id "MOD-01" --name "DecoupledSpaceTimeAggregator" --paper-anchor "Sec. 3.2 Eq. (5)-(9)" \
  --input-shape "(B, 5, J, C)" --output-shape "(B, J, C)" --assumption "Dropout=0.1 when unstated" \
  --shape-ok --grad-ok --det-ok --overfit-ok --ablation-note "Outperforms 3-frame baseline in matched loop"
uv run python scripts/manage_ledger.py --run-dir ./runs/dsta log-bug \
  --category math_code_mismatch --title "Eq. (5) concat vs 1x1 conv fusion" --paper-anchor "Eq. (5)" \
  --code-anchor "dsta_std_resnet50.py:195" --symptom "32-d output vs 64-d concat" --root-cause "Conv2d(2,1) weighted sum"
uv run python scripts/manage_ledger.py --run-dir ./runs/dsta log-run \
  --stage single_batch_overfit --agent builder --commit-or-module "MOD-01" \
  --command "uv run pytest tests/repro/test_mod01.py" --hardware-tag macos_arm64_no_cuda \
  --status pass --seed 42 --metric loss_drop_pct=94.2 --block-duplicate-retry
uv run python scripts/manage_ledger.py --run-dir ./runs/dsta status --output ./runs/dsta/ledger_status.json

# 7. 4단계 합리적 회의주의 필터 검증 및 HITL 잠금 로컬 초안 렌더링 (자동 발송 없음)
uv run python scripts/preflight_outreach.py \
  --finding-json ./runs/dsta/finding.json --contacts-json ./runs/dsta/contacts.json --output-dir ./runs/dsta/outreach_drafts
```

### 3. CLI 종료 코드 계약

| 스크립트 | 핵심 책임 | 결정론적 종료 코드 |
| :--- | :--- | :--- |
| `scripts/discover_scholar.py` | 동명이인 식별, 전체 저작물 + 상·하류/유사 그래프 확장, 게이트 필터링 및 코드/가중치 준비도 점수화 | `0` 성공 · `2` 동명이인 경합 (`--author-id` 지정 필요) · `1` 설정/런타임 오류 |
| `scripts/verify_gate.py` | Gate A 3계층 학위논문 원천 차단 + Gate B 최우수 학술대회 본회의 및 저널 연계 트랙 검증 | `0` `accept_top_venue` · `3` `reject_thesis` · `4` Workshop/Findings/프리프린트/비대상 · `1` 오류 |
| `scripts/extract_contacts.py` | TeX `%` 주석 제거 및 중괄호 전개, PDF 전체 페이지 스캔, ORCID 및 실명 검증 커밋 이메일 추적 | `0` 성공 (미공개 이메일은 `null` 유지) · `1` 설정/런타임 오류 |
| `scripts/audit_environment.py` | 호스트 CUDA vs `macos_arm64_no_cuda` 감지, 커스텀 `.cu` 커널 스캔, `--exclude-newer` 잠금 파일 생성 | `0` 성공 · `1` 서브프로세스/런타임 오류 |
| `scripts/audit_checkpoint.py` | 8 MiB 스트리밍 SHA256, `safetensors` / `pickletools` 허용목록 + `weights_only=True`, 엄격 키/NaN/BN 검사 | `0` 엄격 일치·정상 · `5` 위험한 pickle, 키/형상 불일치 또는 `NaN`/`Inf` · `1` IO/인자 오류 |
| `scripts/manage_ledger.py` | 영속적 `ThinkingPlan`, From-Zero `Z1..Z5` 추적, 버그/실험 JSONL 원장 및 `REPRODUCTION_LOG.md` 렌더링 | `0` 갱신 완료 · `7` `DuplicateRetryLoopError` · `6` `OutreachPolicyError` · `1` IO/인자 오류 |
| `scripts/preflight_outreach.py` | 4단계 회의주의 필터 강제, 비방 용어 차단, 미검증 PR 억제, 로컬 HITL 아웃리치 패킷 생성 | `0` 초안 작성 완료 · `6` `OutreachPolicyError` · `1` IO/인자 오류 |

## 코딩 에이전트 원라인 GitHub 설치

사용 중인 코딩 에이전트의 표준 스킬 탐색 경로로 직접 클론합니다 (Cursor 내부 시스템 예약 경로인 `~/.cursor/skills-cursor/`에는 절대 설치하지 마십시오):

| 에이전트 플랫폼 | 프로젝트 범위 경로 (버전 관리 포함) | 개인 / 머신 전역 경로 |
| :--- | :--- | :--- |
| **Antigravity** | `.agents/skills/paper-audit/SKILL.md` | `~/.gemini/config/skills/paper-audit/SKILL.md` |
| **Codex** | `.cursor/skills/paper-audit/SKILL.md` | `~/.codex/skills/paper-audit/SKILL.md` (또는 `~/.cursor/skills/paper-audit/`) |
| **Claude Code** | `.claude/skills/paper-audit/SKILL.md` | `~/.claude/skills/paper-audit/SKILL.md` |
| **Cursor** | `.cursor/skills/paper-audit/SKILL.md` | `~/.cursor/skills/paper-audit/SKILL.md` *(`~/.cursor/skills-cursor/` 사용 엄금)* |

```bash
# Antigravity (개인 전역 또는 프로젝트 범위):
git clone https://github.com/sangcodex/paper-audit.git ~/.gemini/config/skills/paper-audit

# Codex (개인 전역 또는 프로젝트 범위):
git clone https://github.com/sangcodex/paper-audit.git ~/.codex/skills/paper-audit

# Claude Code (개인 전역):
git clone https://github.com/sangcodex/paper-audit.git ~/.claude/skills/paper-audit

# Cursor (프로젝트 범위 또는 개인 ~/.cursor/skills —— ~/.cursor/skills-cursor/ 설치 엄금):
git clone https://github.com/sangcodex/paper-audit.git .cursor/skills/paper-audit
```

## 최우수 학술대회 게이트 및 학위논문 원천 차단

학술대회 허용 레지스트리는 [`./config/venues.json`](./config/venues.json)으로 외부화되어 있으며 비전, 머신러닝, AI, 자연어처리, 그래픽스, 데이터, 시스템, PL/SE, 보안, HCI 분야 26개 최우수 학술대회를 포괄합니다:

| `GateVerdict` | 종료 코드 | 다중 소스 탐지 신호 | 기본 정책 판정 |
| :--- | :---: | :--- | :--- |
| `reject_thesis` | `3` | OpenAlex/Crossref/DataCite `dissertation`, DBLP `phd/`/`ms/`, BibTeX `@phdthesis`/`@mastersthesis`, arXiv `comment` 학위 표기, CNKI(`CMFD`/`CDFD`/`CDMD`)/ProQuest/ETD URL, PDF 1-3쪽 학위 표지 문구 또는 메타데이터 슬롯 `>= 3`개 | **원천 차단** (최우선 순위; 재정의 불가) |
| `reject_workshop_or_companion` | `4` | Workshop 전용 OpenAlex Source ID(`CVPRW`, `ACL Demo`), DOI/URL 슬러그(`10.1109/cvprw*`, `acl-srw`, `/workshops/`), Companion/Tutorial/Demo/Student Abstract 표기 | **기본 거부** (`--allow-workshops` 명시 시에만 허용) |
| `reject_findings_track` | `4` | `Findings of ACL / EMNLP / NAACL` (`10.18653/v1/*.findings-*`, OpenAlex `S4363605144`) | **기본 거부** (`--allow-findings` 명시 시에만 허용) |
| `reject_unaccepted_preprint` | `4` | 순수 `arXiv`(`10.48550/*`), `bioRxiv`, `SSRN`, Crossref `posted-content`, 또는 정식 채택 학술대회 정보가 없는 `Submitted to / Under review` | **거부** |
| `accept_top_venue` | `0` | 본회의 OpenAlex `source_id` 정확히 일치, 검증된 학술대회 DOI/프로시딩 URL, 또는 허용된 저널 연계 학술대회 트랙(`SIGGRAPH / ACM TOG` Issues 4 & 6, `PVLDB`, `PACMPL`, `SIGMOD`, `FSE`) | **재현 감사 파이프라인 진입 승인** |
| `reject_non_top_venue` | `4` | `./config/venues.json` 허용 목록 외부의 출판 매체 | **거부** |

## 합리적 회의주의 필터 및 아웃리치 거버넌스 매트릭스

모든 불일치는 결함 등급을 부여받기 전에 **① 논문 원문 및 코드 라인 정확 고정**, **② 7가지 무과실 설명 완전 소거**, **③ 단일 변수 반증 실험(`do(X)`)**, **④ 핵심 주장 영향비(`claim_impact_ratio`) 정량화**의 4단계 관문을 순차적으로 통과해야 합니다:

| `SeverityTier` | 4단계 필터 진입 기준 | `outreach_drafts/`에 허용되는 로컬 초안 | 외부 발송 게이트 |
| :--- | :--- | :--- | :---: |
| `unverified_hypothesis` | Step 2 항목 중 `pending` 또는 `blocked_by_hardware`(예: `macos_arm64_no_cuda`에서 `MPS`만 실행)가 존재하거나 `do(X)` 반증 실험 누락 | 정중한 프로토콜 확인 GitHub Issue + 양 저자 문의 이메일 (**외과적 PR 생성 자동 억제**) | **인간 승인(HITL) 필수** |
| `verified_noise` | 다중 시드 신뢰구간($\pm 2\sigma$) 또는 부동소수점 허용 오차 이내; 코드 차이가 대수적·최적화적으로 동치(단일 손실 `0.5`배 등) | `REPRODUCTION_LOG.md` 내 정상 재현 검증 기록만 유지; 버그 Issue나 비판 이메일 미생성 | 해당 없음 |
| `minor_flaw` | 문서 인자 누락, 미고정 의존성, 베이스라인 순위와 핵심 주장을 유지하는 경미한 코드 차이 (`claim_impact_ratio < 0.25`) | 건설적인 GitHub Issue + 최소 외과적 PR (모든 체크리스트 미체크 `- [ ]` 유지) | **인간 승인(HITL) 필수** |
| `reproducibility_blocker` | 가중치/분할/커스텀 `.cu` 커널 누락, 문서화된 입력에서 크래시, 동등한 CUDA 및 공개 프로토콜 정렬 후에도 남는 허용 초과 격차 | 구조화된 재현 문의 GitHub Issue + **교신저자 + 제1저자** 대상 기술 확인 이메일 | **인간 승인(HITL) 필수** |
| `fatal_defect` | 코드 증거 및 `do(X)` 반증 실험을 통해 학습/테스트 데이터 누수, 미공개 GT/검출기 혼용, 핵심 수식 오류로 인한 주장 번복을 폐루프 입증 | 객관적 사실만 기술한 **교신저자 + 제1저자** 기술 검증 이메일 + 재현 가능한 `do(X)` 번들 및 `--legacy-*` 외과적 PR | **인간 승인(HITL) 필수** |

## 저장소 구조 및 영속적 실행 산출물

```text
paper-audit/
├── README.md                             # 영문 메인 랜딩 페이지 (5개 국어 1:1 구조 동기화)
├── README.zh.md                          # 중국어 간체 문서
├── README.zh-TW.md                       # 중국어 번체 문서
├── README.ja.md                          # 일본어 문서
├── README.ko.md                          # 한국어 문서
├── LICENSE                               # MIT 라이선스
├── SKILL.md                              # 100% 영문 Agent Skill 명세서
├── pyproject.toml                        # Python >= 3.11 패키지 매니페스트 (httpx, pypdf, safetensors)
├── .env.example                          # 프로세스 경계 환경변수 템플릿 (하드코딩 포트 제로)
├── config/venues.json                    # 외부화된 26개 최우수 학술대회 및 저널 트랙 레지스트리
├── references/                           # SKILL.md에서 1단계로 직접 연결되는 100% 영문 도메인 매뉴얼
│   ├── venue-and-thesis-gate.md
│   ├── env-and-checkpoint.md
│   ├── from-zero-and-continuous-loop.md
│   ├── skepticism-and-outreach.md
│   └── readme-blueprint.md
├── scripts/                              # uv로 실행되는 7개 결정론적 CLI 엔트리포인트
└── paper_audit/ & tests/                 # 비동기 도메인 엔진, 영속 원장 상태 머신 및 pytest 스위트
```

각 재현 실행은 `runs/<paper-slug>/` 아래에 원자적이며 중단 시점부터 재개 가능한 감사 증적 번들을 영속화합니다:

```text
runs/<paper-slug>/
├── gate_decision.json                    # GateVerdict 판정 결과 및 다중 소스 GateSignal 증적
├── thinking_plan.json                    # 사전 ThinkingPlan, repro_mode 및 멀티 에이전트 역할 매핑
├── claim_ledger.json                     # 동결된 표/수식 앵커, 데이터 분할 수 및 평가 프로토콜 플래그
├── environment_report.json               # 호스트 honest_boundary_tag 및 커스텀 CUDA 커널 스캔 보고서
├── env_manifest.lock.txt                 # uv --exclude-newer <repo-commit-date> 시점 고정 잠금 파일
├── checkpoint_audit.json                 # 8 MiB 스트리밍 SHA256, 안전 로드 및 strict state_dict 감사 보고서
├── from_zero_modules.json                # 클린룸 Z1..Z5 게이트 상태 및 미기재 하이퍼파라미터 가정 목록
├── bug_ledger.jsonl                      # 추가 전용 BUG-xxx 불일치 및 명세 누락 레코드
├── experiment_runs.jsonl                 # 추가 전용 RUN-xxx 실험 실행 로그 및 중복 재시도 차단 기록
├── REPRODUCTION_LOG.md                   # 자동 렌더링 대시보드 및 next_recommended_action 다음 행동 지침
├── contacts.json                         # 제1저자 + 교신저자 연락처 및 추출 출처 추적 기록
└── outreach_drafts/                      # 로컬 HITL 사전 검토 초안 (절대 자동 제출되지 않음)
    ├── preflight_summary.md
    ├── github_issue.md
    ├── surgical_pr.md                    # unverified_hypothesis 등급일 때 자동 생성 억제
    └── academic_email.txt
```

## 프로세스 경계 설정 및 정직한 하드웨어 역량 경계

모든 외부 엔드포인트, 프록시 URL, 속도 제한 간격 및 스트리밍 바이트 상한은 프로세스 경계에서 [`./.env.example`](./.env.example)을 통해 단 한 번 검증됩니다:

| 환경변수 | 필수 여부 | 용도 설명 |
| :--- | :---: | :--- |
| `HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` | 세션 네트워크 의존 | 프로세스 경계에서 읽는 아웃바운드 프록시 URL; 코드 내 하드코딩된 기본 포트는 없습니다. |
| `SCHOLARLY_CONTACT_EMAIL` | 권장 | OpenAlex 및 Crossref REST 요청의 Polite Pool(`mailto`) 식별용 이메일 주소. |
| `REQUEST_TIMEOUT_S` / `CROSSREF_MAX_CONCURRENCY` | 선택 | 요청당 타임아웃(`25.0s`) 및 Crossref 동시성 세마포어 상한(`1..3`). |
| `ARXIV_MIN_INTERVAL_S` / `MAX_EPRINT_BYTES` / `MAX_PDF_BYTES` | 선택 | arXiv 단일 연결 `>= 3.0s` 간격 제한 및 스트리밍 바이트 상한(TeX `20 MiB`, PDF `15 MiB`). |
| `OPENALEX_API_KEY` / `SEMANTIC_SCHOLAR_API_KEY` / `GITHUB_TOKEN` / `HF_TOKEN` | 선택 | OpenAlex, Semantic Scholar, GitHub REST, HuggingFace Hub 인증 할당량 확장 토큰. |

### 호스트 하드웨어 역량 태그 (honest_boundary_tag)

| `honest_boundary_tag` | 호스트 조건 | 허용되는 검증 주장 | 엄격히 금지되는 월권 주장 |
| :--- | :--- | :--- | :--- |
| `linux_nvidia_cuda` | Linux + NVIDIA CUDA GPU | 가중치 전체 지표 재현, 커스텀 `.cu` 커널 실행, 다중 시드 재학습, 하드웨어 정규화 지연시간 비교 | 상이한 GPU 모델 간 정밀도·장비 표기 없이 원시 실행 시간(wall-clock) 직접 비교 |
| `other_nvidia_cuda` | 비 Linux OS + NVIDIA CUDA GPU | 단일 GPU CUDA 가중치 평가, 정적 코드/누수 감사, 비 `nccl` 학습 정합성 확인 | 검증되지 않은 Linux 전용 `nccl` 분산 학습이나 Triton 커널 동작 보증 |
| `macos_arm64_no_cuda` | Apple Silicon (`MPS` + `CPU`, CUDA 없음) | Claim Ledger, 수식-코드 추적, 데이터 누수 감사, 스트리밍 SHA256 및 `strict state_dict`, `CPU FP32` 서브셋 스모크 | `MPS` 전용 수치 격차를 논문 결함으로 단정; CUDA 처리량 추측 또는 조작 |
| `cpu_only_no_cuda` | CPU 전용 호스트 (CUDA 없음) | 정적 코드-수식 및 데이터 누수 전수 감사, 안전한 가중치 키 엄격 대조, `CPU FP32` 결정론적 순전파 스모크 | 다중 GPU 학습 재현 완료 주장, AMP 학습 궤적 일치 주장, 커스텀 CUDA 연산 검증 주장 |

## 책임 있는 학술 공개 서약

- **양 저자 동등 존중**: 모든 공식 학술 이메일은 첫 서신부터 **교신저자(Corresponding Author) + 제1저자(First Author, 공동 제1저자 전원 포함)**를 함께 수신인으로 지정하여 실무 코드 전문성과 장기적 학술 교신 책임을 동시에 존중합니다.
- **이메일 추측·날조 제로**: `%` 주석이 제거된 TeX 원고, 전체 페이지 PDF 스캔, 공개 ORCID 프로필, 실명 일치 커밋에서만 이메일을 추출하며, 미공개 주소는 `[UNVERIFIED — NOT PUBLISHED IN PRIMARY SOURCES]`로 정직하게 표기합니다.
- **인식론적 위생 및 무한 루프 안전**: 비방성 단정 용어(`fraud`, `fake`, `fabricated`, `academic misconduct` 등)는 아웃리치 초안과 버그 원장 모두에서 기계적으로 차단(`OutreachPolicyError`, 종료 코드 `6`)되며, 조건 변경 없는 동일 크래시 재시도 역시 차단(`DuplicateRetryLoopError`, 종료 코드 `7`)됩니다.
- **안티봇 준수 및 역직렬화 안전**: 상위 소스의 PoW/CAPTCHA 장벽은 우회 시도 없이 즉시 Fail-Closed(`ProviderChallengeError`)로 중단하며, 외부 가중치에 대해 `torch.load(..., weights_only=False)`를 절대 호출하지 않습니다.

## 테스트 검증 및 라이선스

```bash
uv run pytest
```

본 프로젝트는 **MIT License** 하에 배포됩니다 ([`./LICENSE`](./LICENSE), [`./pyproject.toml`](./pyproject.toml), [`./SKILL.md`](./SKILL.md) 참조).
