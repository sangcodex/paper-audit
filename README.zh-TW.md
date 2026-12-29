# paper-audit

[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a?style=flat-square)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-2563eb?style=flat-square&logo=python&logoColor=white)](./pyproject.toml)
[![Agent Skill: SKILL.md (100% EN)](https://img.shields.io/badge/Agent_Skill-SKILL.md_(100%25_EN)-059669?style=flat-square)](./SKILL.md)
[![Multi-Agent: /swarm Ready](https://img.shields.io/badge/Multi--Agent-%2Fswarm_Ready-0284c7?style=flat-square)](#多-agent-並行拓撲與從零無塵室驗證)
[![Venue Gate: Top Conferences Only](https://img.shields.io/badge/Venue_Gate-Top_Conferences_Only-7c3aed?style=flat-square)](#頂會論文准入與學位論文硬性攔截)
[![Outreach: HITL Locked](https://img.shields.io/badge/Outreach-HITL_Locked-d97706?style=flat-square)](#合理質疑與外聯治理矩陣)

[English](./README.md) | [简体中文](./README.zh.md) | **繁體中文** | [日本語](./README.ja.md) | [한국어](./README.ko.md)

面向電腦科學與人工智慧頂會論文的自主多 Agent 並行重現 Skill 暨確定性非同步 Python CLI 工具組，涵蓋同名學者引文圖譜消歧、官方儲存庫稽核與從零無塵室重現、持久化瑕疵與實驗帳本追蹤、四步合理質疑定性，以及人工審批（HITL）鎖定的學術外聯預審。

> [!IMPORTANT]
> **硬性範圍與自主安全邊界：**
> 1. **僅限頂會論文（學位論文硬性攔截）**：多訊號雙閘門僅放行經權威詮釋資料核驗的頂尖會議主會正刊（含白名單內的期刊載體會議軌道，如 `SIGGRAPH / ACM TOG`、`PVLDB`、`PACMPL`、`SIGMOD`、`FSE`），在啟動任何環境建置前對**學士、碩士、博士學位論文**執行確定性一票否決（`reject_thesis`，結束碼 `3`）。
> 2. **多 Agent 持續重現與從零五道無塵室驗證階梯**：統籌前置思考藍圖（`ThinkingPlan`）、四角色多 Agent 並行分工、缺失或殘缺原始碼場景下的從零五道無塵室驗證階梯（`Z1..Z5`），以及具備重複崩潰迴圈攔截（結束碼 `7`）的原子化 JSONL 瑕疵與實驗帳本（`manage_ledger.py`）。
> 3. **誠實硬體邊界核算**：在執行緒/程序邊界自動偵測宿主机運算後端，嚴格區分 `linux_nvidia_cuda` 全量指標等價重現與 `macos_arm64_no_cuda` / `cpu_only_no_cuda` 靜態程式碼稽核、預訓練權重狀態字典（`state_dict`）核驗及 `CPU FP32` 子集冒煙測試——絕不外推偽造 CUDA 吞吐量，亦絕不將僅於 `MPS` 觀察到的數值漂移定性為論文缺陷。
> 4. **外聯人工審批實體閘門（HITL Lock）**：GitHub Issue、保留 `--legacy-*` 相容開關的最小手術刀 PR，以及同時致信**通訊作者 + 第一作者**的正式學術郵件僅於本機產生預審草稿；系統絕不自動執行任何外部網路寫入或郵件發送。

## 系統架構

```mermaid
flowchart LR
    A["學者姓名 / 論文識別碼輸入"] --> B{"Gate A/B: 學位論文硬性攔截與頂會核驗"}
    B -- "學位論文 / Workshop / 未錄用預印本" --> X["確定性拒絕 (結束碼 3 或 4)"]
    B -- "accept_top_venue (結束碼 0)" --> C["ThinkingPlan 與多 Agent 並行派發"]
    C --> D1["Track A/B: 官方產物稽核 (--exclude-newer 與嚴格狀態字典)"]
    C --> D2["Track C: 從零五道無塵室建置 (Z1..Z5)"]
    D1 --> E["持久化瑕疵與實驗帳本 (manage_ledger.py)"]
    D2 --> E
    E --> F{"四步合理質疑過濾器與 do(X) 反證"}
    F --> G["本機 HITL 預審包 (Issue / 手術刀 PR / 一作+通訊雙作者郵件)"]
```

## 多 Agent 並行拓撲與從零無塵室驗證

### 1. 四角色多 Agent 並行分工拓撲

| Agent 角色 | 負責 CLI 入口與核心職責 | 執行緒/程序邊界隔離與禁止自評紅線 |
| :--- | :--- | :--- |
| `Scout & Gatekeeper` | `discover_scholar.py`、`verify_gate.py`、`extract_contacts.py`；同名消歧、Gate A/B 證據鏈、一作+通訊真實信箱帳本 | 唯讀書目與聯絡資訊溯源；遇結束碼 `2`、`3`、`4` 立即阻斷下游重現程序 |
| `Math-to-Code & Leakage Auditor` | 靜態 `Eq. (1..N) -> commit:file:line` 追蹤、8 類張量/評測靜默瑕疵掃描、訓練/驗證資料洩漏稽核、`manage_ledger.py log-bug` | 對目標儲存庫與 TeX 原始碼唯讀稽核；嚴禁修改模型或訓練腳本 |
| `Env & From-Zero Builder` | `audit_environment.py`、`audit_checkpoint.py`、`manage_ledger.py track-module / log-run`；`--exclude-newer` 鎖定相依套件、官方執行或 `from_zero` 實作 | 獨佔隔離工作樹與 `runs/<paper-slug>/`；嚴禁對自身重現指標簽發最終驗收結論 |
| `Skeptic & Independent Verifier` | 獨立隨機種子/子集複核、單變數 `do(X)` 反證實驗、7 項無辜解釋排盡核查、`preflight_outreach.py` | 獨立稽核 Builder 紀錄與 `REPRODUCTION_LOG.md`；強制執行 `unverified_hypothesis` 降級與 HITL 閘門 |

### 2. 從零重現五道無塵室驗證階梯 (Z1..Z5)

| 驗證閘 | 無塵室驗證硬性要求 | 帳本狀態約束 (`manage_ledger.py`) |
| :---: | :--- | :--- |
| `Z1` | **形狀與資料型別不變量**：對論文每個公式模組顯式斷言符號化張量維度（`B, T, J, C`）與 `dtype` | `track-module --shape-ok`；論文未聲明超參數一律登錄為 `missing_spec_for_from_zero` |
| `Z2` | **有限梯度流與遮罩隔離**：核驗所有可訓練參數梯度非零且無 `NaN`/`Inf`，因果/填充遮罩與 `stop-grad` 邊界嚴密 | `track-module --grad-ok`；梯度隔離未通過前嚴禁啟動訓練迴圈 |
| `Z3` | **推論確定性與批次大小無關性**：固定隨機種子下 `model.eval()` 於 `B=1` 與 `B=8` 間輸出在浮點容差（`atol=1e-5`）內一致 | `track-module --det-ok`；排除跨樣本視圖混疊與批次統計量洩漏 |
| `Z4` | **單批次過擬合驗證**：於凍結小批次（`8-32` 樣本）達成 $\ge 90\%$ 損失下降，方可獲准進入全量資料集訓練 | `track-module --overfit-ok`（啟動全量訓練前須滿足 `all_sanity_gates_passed == True`） |
| `Z5` | **同迴圈樸素基線公平消融**：於完全一致的訓練迴圈與算力預算下對比論文新模組與樸素基線，證實真實增益 | `track-module --ablation-note "..."` 並搭配 `log-run --stage counter_experiment` |

## 快速開始

### 1. 自然語言自主 Agent 觸發指令

- **一鍵學者消歧與引文圖譜探索**：
  > *「消歧學者 `Wenwu Yang`（`Zhejiang Gongshang University`，`pose estimation`），擷取其全部著作與上下游相關論文並執行頂會論文與學位論文硬性攔截核驗，定位官方儲存庫與預訓練權重，依重現就緒度排序推薦目標。」*
- **多 Agent 持續官方重現與預訓練權重稽核**：
  > *「對 `arXiv:2403.19926` 執行多 Agent 持續重現稽核：初始化 `ThinkingPlan` 與 `Claim Ledger`，以 `--exclude-newer` 鎖定相依套件，校驗預訓練權重狀態字典（`state_dict`）嚴格匹配，透過 `manage_ledger.py --block-duplicate-retry` 記錄每輪實驗與差異，並在本機 `honest_boundary_tag` 邊界內回報。」*
- **從零無塵室重現與持久化瑕疵帳本稽核**：
  > *「以 `from_zero` 模式依 `Z1..Z5` 五道驗證閘無塵室重現 `<已錄用頂會論文>` 核心模組，將所有未聲明超參數與公式—程式碼出入記入 `bug_ledger.jsonl`，執行四步合理質疑過濾並於本機產生 HITL 外聯預審草稿。」*

### 2. 確定性 CLI 指令執行

所有網路請求均在執行緒/程序邊界一次性讀取網路代理設定（`HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` 或 `.env`），原始碼與文件零硬編碼代理連接埠：

```bash
cp .env.example .env
# 於 .env 填入當前工作階段代理 HTTPS_PROXY / HTTP_PROXY 與 SCHOLARLY_CONTACT_EMAIL

# 1. 同名學者消歧、全量著作 + 上下游圖譜閘門核驗及官方儲存庫/預訓練權重探索
uv run python scripts/discover_scholar.py \
  --author "Wenwu Yang" --institution "Zhejiang Gongshang University" --topic "pose estimation" \
  --enrich-artifacts --output ./runs/wenwu_yang_dossier.json --markdown-output ./runs/wenwu_yang_dossier.md

# 2. 單篇文獻准入核驗（結束碼 0: accept_top_venue, 3: reject_thesis, 4: 其它拒絕）
uv run python scripts/verify_gate.py --arxiv "2403.19926" --output ./runs/dsta/gate_decision.json

# 3. 擷取並溯源第一作者（含共同一作）+ 通訊作者真實信箱（零猜測，未公開保持 null）
uv run python scripts/extract_contacts.py \
  --arxiv "2403.19926" --repo "https://github.com/zgspose/DSTA" --output ./runs/dsta/contacts.json

# 4. 偵測本機誠實硬體邊界、掃描自訂 CUDA 算子並編譯時間錨定相依套件鎖定檔
uv run python scripts/audit_environment.py \
  --repo-dir ./runs/dsta/repo --compile-lock ./runs/dsta/env_manifest.lock.txt --output ./runs/dsta/environment_report.json

# 5. 8 MiB 串流 SHA256 + safetensors / pickletools 白名單 + weights_only=True 嚴格狀態字典稽核
uv run python scripts/audit_checkpoint.py \
  --checkpoint ./runs/dsta/weights/model.safetensors --expected-keys-json ./runs/dsta/expected_keys.json \
  --strip-prefix "module." --output ./runs/dsta/checkpoint_audit.json

# 6. 初始化 ThinkingPlan、追蹤 From-Zero 驗證閘、記錄瑕疵/實驗防死迴圈帳本並檢視狀態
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

# 7. 校驗四步合理質疑過濾器並產生本機 HITL 鎖定外聯草稿（絕不自動發送）
uv run python scripts/preflight_outreach.py \
  --finding-json ./runs/dsta/finding.json --contacts-json ./runs/dsta/contacts.json --output-dir ./runs/dsta/outreach_drafts
```

### 3. CLI 腳本結束碼契約

| 腳本路徑 | 核心職責 | 確定性結束碼 |
| :--- | :--- | :--- |
| `scripts/discover_scholar.py` | 同名學者消歧、全量著作 + 上下游/相似圖譜建構、閘門過濾與儲存庫/預訓練權重評分 | `0` 成功 · `2` 同名並列（以 `--author-id` 鎖定） · `1` 設定/執行錯誤 |
| `scripts/verify_gate.py` | Gate A 三層學位論文硬性攔截 + Gate B 頂會主會與期刊載體會議軌道核驗 | `0` `accept_top_venue` · `3` `reject_thesis` · `4` Workshop/Findings/預印本/非頂會 · `1` 錯誤 |
| `scripts/extract_contacts.py` | TeX `%` 去註解與大括號展開、全頁 PDF 掃描、ORCID 與實名 Commit 信箱溯源 | `0` 成功（未公開信箱保持 `null`） · `1` 設定/執行錯誤 |
| `scripts/audit_environment.py` | 宿主机 CUDA vs `macos_arm64_no_cuda` 偵測、自訂 `.cu` 算子掃描、`--exclude-newer` 鎖定相依性 | `0` 成功 · `1` 子程序/執行錯誤 |
| `scripts/audit_checkpoint.py` | 8 MiB 分塊串流 SHA256、`safetensors` / `pickletools` 白名單 + `weights_only=True`、狀態字典鍵/NaN/BN 核查 | `0` 嚴格匹配且健康 · `5` 危險 pickle、鍵/形狀失配或 `NaN`/`Inf` · `1` IO/參數錯誤 |
| `scripts/manage_ledger.py` | 持久化 `ThinkingPlan`、From-Zero `Z1..Z5` 追蹤、瑕疵/實驗 JSONL 帳本與 `REPRODUCTION_LOG.md` 渲染 | `0` 更新成功 · `7` `DuplicateRetryLoopError` · `6` `OutreachPolicyError` · `1` IO/參數錯誤 |
| `scripts/preflight_outreach.py` | 四步質疑門檻強校驗、違禁指控詞攔截、未閉環禁出 PR、本機 HITL 外聯預審包建構 | `0` 草稿寫入 · `6` `OutreachPolicyError` · `1` IO/參數錯誤 |

## 四大 Coding Agent 一行指令安裝

直接複製（Clone）至目標 Coding Agent 的標準技能探索路徑（切勿寫入 Cursor 內部系統保留目錄 `~/.cursor/skills-cursor/`）：

| Agent 平台 | 專案級路徑（隨儲存庫版本控制） | 個人級 / 本機全域路徑 |
| :--- | :--- | :--- |
| **Antigravity** | `.agents/skills/paper-audit/SKILL.md` | `~/.gemini/config/skills/paper-audit/SKILL.md` |
| **Codex** | `.cursor/skills/paper-audit/SKILL.md` | `~/.codex/skills/paper-audit/SKILL.md`（或 `~/.cursor/skills/paper-audit/`） |
| **Claude Code** | `.claude/skills/paper-audit/SKILL.md` | `~/.claude/skills/paper-audit/SKILL.md` |
| **Cursor** | `.cursor/skills/paper-audit/SKILL.md` | `~/.cursor/skills/paper-audit/SKILL.md` *（嚴禁寫入 `~/.cursor/skills-cursor/`）* |

```bash
# Antigravity（個人全域或專案級路徑）：
git clone https://github.com/sangcodex/paper-audit.git ~/.gemini/config/skills/paper-audit

# Codex（個人全域或專案級路徑）：
git clone https://github.com/sangcodex/paper-audit.git ~/.codex/skills/paper-audit

# Claude Code（個人全域路徑）：
git clone https://github.com/sangcodex/paper-audit.git ~/.claude/skills/paper-audit

# Cursor（專案級或個人 ~/.cursor/skills —— 嚴禁寫入 ~/.cursor/skills-cursor/）：
git clone https://github.com/sangcodex/paper-audit.git .cursor/skills/paper-audit
```

## 頂會論文准入與學位論文硬性攔截

頂會白名單外置於 [`./config/venues.json`](./config/venues.json)，涵蓋電腦視覺、機器學習、人工智慧、自然語言處理、電腦圖學、資料探勘與資料庫、系統、程式語言與軟體工程、資安及人機互動共 26 個頂尖會議：

| `GateVerdict` | 結束碼 | 多源偵測訊號 | 預設准入裁決 |
| :--- | :---: | :--- | :--- |
| `reject_thesis` | `3` | OpenAlex/Crossref/DataCite `dissertation`、DBLP `phd/`/`ms/`、BibTeX `@phdthesis`/`@mastersthesis`、arXiv `comment` 學位標記、CNKI（`CMFD`/`CDFD`/`CDMD`）/ProQuest/ETD 連結、PDF 前 3 頁封面短語或 `>= 3` 項學位詮釋資料槽位 | **學位論文硬性攔截**（最高優先級，不可覆寫） |
| `reject_workshop_or_companion` | `4` | Workshop 專屬 OpenAlex Source ID（`CVPRW`、`ACL Demo`）、DOI/URL 識別（`10.1109/cvprw*`、`acl-srw`、`/workshops/`）、Companion/Tutorial/Demo/Student Abstract 標記 | **預設攔截**（須顯式傳入 `--allow-workshops` 方可放行） |
| `reject_findings_track` | `4` | `Findings of ACL / EMNLP / NAACL`（`10.18653/v1/*.findings-*`、OpenAlex `S4363605144`） | **預設攔截**（須顯式傳入 `--allow-findings` 方可放行） |
| `reject_unaccepted_preprint` | `4` | 僅具 `arXiv`（`10.48550/*`）、`bioRxiv`、`SSRN`、Crossref `posted-content` 或 `Submitted to / Under review`，無正式錄用出版位置 | **拒絕准入** |
| `accept_top_venue` | `0` | 精確命中主會 OpenAlex `source_id`、受控會議 DOI/論文集 URL，或白名單內期刊載體會議軌道（`SIGGRAPH / ACM TOG` 第 4、6 期、`PVLDB`、`PACMPL`、`SIGMOD`、`FSE`） | **准入重現稽核管線** |
| `reject_non_top_venue` | `4` | 發表載體不在 `./config/venues.json` 頂會白名單內 | **拒絕准入** |

## 合理質疑與外聯治理矩陣

任何異常於歸入缺陷等級前必須依序通過四步驗證門檻——**① 論文原文與程式碼行精確錨定**、**② 7 項無辜解釋逐一排盡**、**③ 單變數最小反證實驗（`do(X)`）** 與 **④ 核心聲明衝擊比量化（`claim_impact_ratio`）**：

| `SeverityTier` | 四步過濾器准入門檻 | 允許於 `outreach_drafts/` 產生的本機草稿 | 對外發布閘門 |
| :--- | :--- | :--- | :---: |
| `unverified_hypothesis` | Step 2 存在任一 `pending` 或 `blocked_by_hardware`（如 `macos_arm64_no_cuda` 僅跑 `MPS`），或缺少 `do(X)` 反證實驗 | 禮貌的協定請教型 GitHub Issue + 雙作者技術請教郵件（**強制抑制產生修復 PR**） | **必須人工審批（HITL）** |
| `verified_noise` | 落於多隨機種子信賴區間（$\pm 2\sigma$）或浮點容差內；程式碼差異屬代數/最佳化等價（如單損失乘 `0.5`） | 於 `REPRODUCTION_LOG.md` 登錄正面重現核驗；零瑕疵 Issue 或質疑郵件 | 不涉及外聯 |
| `minor_flaw` | 文件漏參、相依套件未鎖定或次要實作偏差，不改變基線排名與核心科學結論（`claim_impact_ratio < 0.25`） | 建設性文件/相依性 GitHub Issue + 最小手術刀 PR（核對清單全數保持未勾選 `- [ ]`） | **必須人工審批（HITL）** |
| `reproducibility_blocker` | 缺失預訓練權重/資料切分/自訂 `.cu` 算子、依文件輸入崩潰，或對齊等價 CUDA 與公開協定後仍存超容差落差 | 結構化重現請教 GitHub Issue + 致**通訊作者 + 第一作者**的技術澄清郵件 | **必須人工審批（HITL）** |
| `fatal_defect` | 具備閉環程式碼證據與 `do(X)` 反證，證實訓練/測試資料洩漏、未聲明真值框/偵測框混排，或核心公式失效致結論反轉 | 純客觀事實陳述的**通訊作者 + 第一作者**技術核實郵件 + 可重現 `do(X)` 腳本包及 `--legacy-*` 相容手術刀 PR | **必須人工審批（HITL）** |

## 儲存庫目錄結構與持久化執行產物

```text
paper-audit/
├── README.md                             # 英文主頁面（五語種 1:1 結構對齊）
├── README.zh.md                          # 簡體中文文件
├── README.zh-TW.md                       # 繁體中文文件
├── README.ja.md                          # 日文文件
├── README.ko.md                          # 韓文文件
├── LICENSE                               # MIT 開源授權條款
├── SKILL.md                              # 100% 純英文 Agent Skill 主規範檔
├── pyproject.toml                        # Python >= 3.11 套件清單 (httpx, pypdf, safetensors)
├── .env.example                          # 執行緒/程序邊界設定範本（零硬編碼代理連接埠）
├── config/venues.json                    # 外置 26 頂會主會與期刊載體會議軌道白名單
├── references/                           # 由 SKILL.md 一層直連的 100% 英文領域手冊
│   ├── venue-and-thesis-gate.md
│   ├── env-and-checkpoint.md
│   ├── from-zero-and-continuous-loop.md
│   ├── skepticism-and-outreach.md
│   └── readme-blueprint.md
├── scripts/                              # 7 個透過 uv 執行的確定性 CLI 入口腳本
└── paper_audit/ & tests/                 # 非同步領域引擎、持久化帳本狀態機與 pytest 測試集
```

每次重現執行均於 `runs/<paper-slug>/` 下沉澱原子化、可斷點續跑的稽核證據包：

```text
runs/<paper-slug>/
├── gate_decision.json                    # GateVerdict 裁決與多源 GateSignal 命中證據鏈
├── thinking_plan.json                    # 前置 ThinkingPlan、repro_mode 與多 Agent 角色配置表
├── claim_ledger.json                     # 凍結的表/公式錨點、切分樣本數與評測協定開關
├── environment_report.json               # 宿主机 honest_boundary_tag 與自訂 CUDA 算子掃描報告
├── env_manifest.lock.txt                 # uv --exclude-newer <repo-commit-date> 時間錨定相依鎖定檔
├── checkpoint_audit.json                 # 8 MiB 串流 SHA256、安全載入與嚴格狀態字典 (state_dict) 報告
├── from_zero_modules.json                # 從零無塵室 Z1..Z5 驗證閘狀態與未聲明超參數假設清單
├── bug_ledger.jsonl                      # 僅追加 BUG-xxx 差異與缺失規格持久化紀錄
├── experiment_runs.jsonl                 # 僅追加 RUN-xxx 實驗軌跡與重複崩潰攔截紀錄
├── REPRODUCTION_LOG.md                   # 自動渲染的重現儀表板與 next_recommended_action 指引
├── contacts.json                         # 第一作者 + 通訊作者聯絡資訊與多源溯源軌跡
└── outreach_drafts/                      # 本機 HITL 外聯預審草稿（絕不自動對外送出）
    ├── preflight_summary.md
    ├── github_issue.md
    ├── surgical_pr.md                    # 當等級為 unverified_hypothesis 時自動抑制不產生
    └── academic_email.txt
```

## 執行緒/程序邊界設定與誠實硬體能力核算

所有外部端點、代理 URL、節流間隔與串流位元組上限均在執行緒/程序邊界透過 [`./.env.example`](./.env.example) 一次性讀取並校驗：

| 環境變數 | 是否必填 | 作用說明 |
| :--- | :---: | :--- |
| `HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` | 視網路環境而定 | 程序邊界出站代理 URL；原始碼中絕不設定任何硬編碼預設連接埠。 |
| `SCHOLARLY_CONTACT_EMAIL` | 建議設定 | OpenAlex 與 Crossref 禮貌池（Polite Pool）請求標頭聯絡信箱識別。 |
| `REQUEST_TIMEOUT_S` / `CROSSREF_MAX_CONCURRENCY` | 選填 | 單次請求逾時（`25.0s`）與 Crossref 並行號誌上限（`1..3`）。 |
| `ARXIV_MIN_INTERVAL_S` / `MAX_EPRINT_BYTES` / `MAX_PDF_BYTES` | 選填 | arXiv 單連線 `>= 3.0s` 節流間隔及串流讀取記憶體保護上限（`20 MiB` TeX、`15 MiB` PDF）。 |
| `OPENALEX_API_KEY` / `SEMANTIC_SCHOLAR_API_KEY` / `GITHUB_TOKEN` / `HF_TOKEN` | 選填 | 用於提升 OpenAlex、Semantic Scholar、GitHub REST 與 HuggingFace Hub 配額的驗證權杖。 |

### 宿主机硬體誠實邊界標籤 (honest_boundary_tag)

| `honest_boundary_tag` | 宿主机條件 | 允許認領的驗證結論 | 嚴禁越界宣稱的結論 |
| :--- | :--- | :--- | :--- |
| `linux_nvidia_cuda` | Linux + NVIDIA CUDA GPU | 完整預訓練權重指標對齊、自訂 `.cu` 算子編譯執行、多隨機種子重訓、同級硬體正規化延遲 | 跨不同顯示卡型號未註明精度與裝置差異直接對比原始牆鐘耗時 |
| `other_nvidia_cuda` | 非 Linux 系統 + NVIDIA CUDA GPU | 單卡 CUDA 預訓練權重評測、靜態程式碼與資料洩漏稽核、不依賴 Linux `nccl` 的訓練驗證 | 未經實測宣稱 Linux 專屬 `nccl` 分散式或 Triton 核心正常 |
| `macos_arm64_no_cuda` | Apple Silicon（含 `MPS` 與 `CPU`，無 CUDA） | Claim Ledger、公式—程式碼追蹤、資料洩漏核查、串流 SHA256 與嚴格狀態字典、`CPU FP32` 子集冒煙 | 將僅於 `MPS` 測得的落差定性為論文缺陷；捏造或外推 CUDA 吞吐量 |
| `cpu_only_no_cuda` | 純 CPU 主機（無 CUDA） | 全量靜態程式碼—公式與資料洩漏稽核、預訓練權重狀態字典嚴格鍵對帳、`CPU FP32` 確定性前向冒煙 | 宣稱完成多卡 GPU 訓練重現、半精度 AMP 軌跡對齊或自訂 CUDA 算子驗證 |

## 負責任學術揭露準則

- **雙作者對等尊重**：所有正式學術郵件自首封信起即同時致信**通訊作者 + 第一作者**（含全體共同一作），兼顧第一線實驗程式碼細節與長期學術通訊職責。
- **信箱零猜測溯源**：僅採信剝離 `%` 註解後的 TeX 原始碼、全頁 PDF 掃描、ORCID 公開檔案或實名核驗 Commit；未公開信箱一律維持 `[UNVERIFIED — NOT PUBLISHED IN PRIMARY SOURCES]`。
- **客觀措辭與防死迴圈安全**：外聯草稿與瑕疵帳本統一機械攔截主觀指控字眼（`造假`、`學術不端`、`fraud`、`fake`、`fabricated`、`academic misconduct`，觸發 `OutreachPolicyError` 結束碼 `6`），並阻斷未變更條件的重複崩潰重試（`DuplicateRetryLoopError` 結束碼 `7`）。
- **反爬蟲合規與反序列化安全**：遇上游 PoW/CAPTCHA 驗證牆一律 Fail-Closed（`ProviderChallengeError`）絕不繞過；對外部不可信預訓練權重絕不呼叫 `torch.load(..., weights_only=False)`。

## 測試驗證與開源授權

```bash
uv run pytest
```

本專案採用 **MIT License** 開源釋出（詳見 [`./LICENSE`](./LICENSE)、[`./pyproject.toml`](./pyproject.toml) 與 [`./SKILL.md`](./SKILL.md)）。
