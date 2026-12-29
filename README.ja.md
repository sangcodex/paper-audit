# paper-audit

[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a?style=flat-square)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-2563eb?style=flat-square&logo=python&logoColor=white)](./pyproject.toml)
[![Agent Skill: SKILL.md (100% EN)](https://img.shields.io/badge/Agent_Skill-SKILL.md_(100%25_EN)-059669?style=flat-square)](./SKILL.md)
[![Multi-Agent: /swarm Ready](https://img.shields.io/badge/Multi--Agent-%2Fswarm_Ready-0284c7?style=flat-square)](#マルチエージェント並列オーケストレーションとゼロからのクリーンルーム再現)
[![Venue Gate: Top Conferences Only](https://img.shields.io/badge/Venue_Gate-Top_Conferences_Only-7c3aed?style=flat-square)](#トップカンファレンス論文ゲートと学位論文の厳格除外)
[![Outreach: HITL Locked](https://img.shields.io/badge/Outreach-HITL_Locked-d97706?style=flat-square)](#合理的懐疑フィルタとアウトリーチ統治マトリクス)

[English](./README.md) | [简体中文](./README.zh.md) | [繁體中文](./README.zh-TW.md) | **日本語** | [한국어](./README.ko.md)

同名研究者の曖昧性解消と引用グラフ探索、査読付きトップカンファレンス論文の公式実装監査およびゼロからのクリーンルーム再現、永続的なバグ・実験台帳の追跡、4段階の合理的懐疑フィルタによる差異判定、人間参加型（HITL）承認ゲート付き学術アウトリーチ下書き生成を担う自律型マルチエージェント Agent Skill 兼 決定的非同期 Python CLI ツールキット。

> [!IMPORTANT]
> **厳格な対象範囲と自律安全性境界：**
> 1. **トップカンファレンス論文限定（学位論文の厳格除外）**：マルチシグナル二重ゲートにより、検証済みのトップカンファレンス本会議採択論文（および `SIGGRAPH / ACM TOG`、`PVLDB`、`PACMPL`、`SIGMOD`、`FSE` 等の許可済みジャーナル併設トラック）のみを受理し、環境構築を開始する前に**学士・修士・博士の学位論文**を決定的に除外（`reject_thesis`、終了コード `3`）します。
> 2. **マルチエージェント並列オーケストレーションとゼロからのクリーンルーム再現ラダー**：事前の思考計画（`ThinkingPlan`）、4役割の並列エージェント分担、公式コード欠損時の5段階クリーンルーム検証ラダー（`Z1..Z5`）、および同一クラッシュの無限再試行を遮断（終了コード `7`）する原子的 JSONL バグ・実験台帳（`manage_ledger.py`）を統合しています。
> 3. **誠実なハードウェア境界計上**：ホスト計算環境を自動判定し、`linux_nvidia_cuda` での完全なベンチマーク再現と、`macos_arm64_no_cuda` / `cpu_only_no_cuda` での静的コード監査・事前学習済み重み `state_dict` 検証・`CPU FP32` サブセット検証を厳密に区別します。CUDA スループットの外挿や `MPS` 固有の数値誤差を論文の欠陥と誤認することは一切ありません。
> 4. **人間参加型（HITL）承認ゲートによる外部送信ロック**：GitHub Issue、`--legacy-*` 後方互換フラグ付きの最小限の外科的 PR、および**責任著者（Corresponding Author）＋筆頭著者（First Author）**双方へ宛てた学術照会メールはすべてローカルの事前審査ドラフトとしてのみ出力され、自律的な外部送信や書き込みは一切実行されません。

## システムアーキテクチャ

```mermaid
flowchart LR
    A["研究者名 / 論文ID入力"] --> B{"Gate A/B: 学位論文の厳格除外とトップ会議検証"}
    B -- "学位論文 / Workshop / 未採択プレプリント" --> X["決定的却下 (終了コード 3 または 4)"]
    B -- "accept_top_venue (終了コード 0)" --> C["ThinkingPlan とマルチエージェント並列展開"]
    C --> D1["Track A/B: 公式実装・重み監査 (--exclude-newer & strict state_dict)"]
    C --> D2["Track C: ゼロからのクリーンルーム再現 5段階構築 (Z1..Z5)"]
    D1 --> E["永続的バグ・実験台帳 (manage_ledger.py)"]
    D2 --> E
    E --> F{"4段階の合理的懐疑フィルタ & do(X) 反証実験"}
    F --> G["ローカル HITL 事前審査パケット (Issue / 外科的 PR / 筆頭+責任著者メール)"]
```

## マルチエージェント並列オーケストレーションとゼロからのクリーンルーム再現

### 1. 4役割マルチエージェント並列トポロジー

| エージェント役割 | 担当 CLI と責任範囲 | 分離原則および自己採点禁止境界 |
| :--- | :--- | :--- |
| `Scout & Gatekeeper` | `discover_scholar.py`、`verify_gate.py`、`extract_contacts.py`；同名研究者の識別、Gate A/B 証跡、筆頭＋責任著者の検証済み連絡先台帳 | 書誌・連絡先の読み取り専用探索；終了コード `2`、`3`、`4` 検出時は下流工程を即時停止 |
| `Math-to-Code & Leakage Auditor` | 静的 `Eq. (1..N) -> commit:file:line` 追跡、8種のサイレント実装バグ監査、訓練/評価データリーク検査、`manage_ledger.py log-bug` | 対象リポジトリと TeX 原稿の読み取り専用監査；モデルや学習コードの変更を禁止 |
| `Env & From-Zero Builder` | `audit_environment.py`、`audit_checkpoint.py`、`manage_ledger.py track-module / log-run`；`--exclude-newer` 環境ロック、公式実行または `from_zero` 実装 | 分離ワークツリーと `runs/<paper-slug>/` を専有；自身の再現精度に対する最終合格判定を禁止 |
| `Skeptic & Independent Verifier` | 独立シード・サブセット再検証、単一変数 `do(X)` 反証実験、7項目の無過失説明の消去確認、`preflight_outreach.py` | Builder のログと `REPRODUCTION_LOG.md` を独立監査；`unverified_hypothesis` 降格と HITL ゲートを強制 |

### 2. ゼロからのクリーンルーム再現 5段階検証ラダー (Z1..Z5)

| 検証ゲート | クリーンルーム検証要件 | 台帳による強制契約 (`manage_ledger.py`) |
| :---: | :--- | :--- |
| `Z1` | **テンソル形状・Dtype 不変条件**：論文の各数式モジュールに対し記号的形状（`B, T, J, C`）と `dtype` アサーションを明示 | `track-module --shape-ok`；論文未記載のハイパーパラメータは `missing_spec_for_from_zero` として記録 |
| `Z2` | **有限勾配フローとマスク分離**：全学習可能パラメータへの非ゼロ有限勾配（`NaN`/`Inf` なし）、因果/パディングマスク、`stop-grad` 境界を検証 | `track-module --grad-ok`；勾配分離が確認されるまで本学習の起動を遮断 |
| `Z3` | **推論決定性とバッチサイズ不変性**：固定シード下の `model.eval()` において `B=1` と `B=8` の出力一致を許容誤差（`atol=1e-5`）内で保証 | `track-module --det-ok`；バッチ統計量リークやサンプル間の reshape 混線を排除 |
| `Z4` | **単一ミニバッチ過学習**：全データセット学習を開始する前に、固定ミニバッチ（`8-32` サンプル）で $\ge 90\%$ の損失低下を達成 | `track-module --overfit-ok`（本学習前に `all_sanity_gates_passed == True` が必須） |
| `Z5` | **同一ループ内ベースライン比較（Ablation）**：同一学習ループ・同一計算予算下で素朴なベースラインと提案モジュールを公平比較 | `track-module --ablation-note "..."` および `log-run --stage counter_experiment` と連動 |

## クイックスタート

### 1. 自然言語による自律エージェント起動プロンプト

- **ワンクリック研究者識別と引用グラフ探索**：
  > *「研究者 `Wenwu Yang`（`Zhejiang Gongshang University`, `pose estimation`）の曖昧性を解消し、全著作と上下流の関連論文に対してトップカンファレンス論文ゲートと学位論文の厳格除外を実施し、公式リポジトリと重みを特定して再現候補を順位付けしてください。」*
- **マルチエージェント継続的公式再現と重み監査**：
  > *「`arXiv:2403.19926` の継続的マルチエージェント再現監査を実行してください：`ThinkingPlan` と `Claim Ledger` を初期化し、`--exclude-newer` で依存関係をロックし、重みの `state_dict` 厳密一致を検証し、`manage_ledger.py --block-duplicate-retry` で全実行と差異を記録し、ローカルの `honest_boundary_tag` 範囲内で報告してください。」*
- **ゼロからのクリーンルーム再現と永続バグ台帳監査**：
  > *「採択済みトップカンファレンス論文 `<Paper ID>` の中核モジュールを `from_zero` モードでゲート `Z1..Z5` に沿ってクリーンルーム実装し、未記載のハイパーパラメータや数式と実装の不一致を `bug_ledger.jsonl` に記録し、4段階の合理的懐疑フィルタを経てローカル HITL アウトリーチ下書きを作成してください。」*

### 2. 決定的 CLI コマンド実行

すべての通信コマンドはプロセス境界でプロキシ環境変数（`HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` または `.env`）を一度だけ読み込み、ハードコードされたプロキシポートを一切持ちません：

```bash
cp .env.example .env
# .env に現在のセッションの HTTPS_PROXY / HTTP_PROXY と SCHOLARLY_CONTACT_EMAIL を設定

# 1. 同名研究者の識別、全著作＋上下流グラフのゲート監査、公式コード・学習済み重みの探索
uv run python scripts/discover_scholar.py \
  --author "Wenwu Yang" --institution "Zhejiang Gongshang University" --topic "pose estimation" \
  --enrich-artifacts --output ./runs/wenwu_yang_dossier.json --markdown-output ./runs/wenwu_yang_dossier.md

# 2. 単一論文の適格性検証（終了コード 0: accept_top_venue, 3: reject_thesis, 4: その他却下）
uv run python scripts/verify_gate.py --arxiv "2403.19926" --output ./runs/dsta/gate_decision.json

# 3. 筆頭著者（共同筆頭含む）＋責任著者の検証済みメールアドレス抽出（推測ゼロ、未公開は null）
uv run python scripts/extract_contacts.py \
  --arxiv "2403.19926" --repo "https://github.com/zgspose/DSTA" --output ./runs/dsta/contacts.json

# 4. ホストの誠実なハードウェア境界検出、カスタム CUDA カーネル走査、時間固定ロックファイル生成
uv run python scripts/audit_environment.py \
  --repo-dir ./runs/dsta/repo --compile-lock ./runs/dsta/env_manifest.lock.txt --output ./runs/dsta/environment_report.json

# 5. 8 MiB ストリーミング SHA256 + safetensors / pickletools 許可リスト + weights_only=True 厳密キー監査
uv run python scripts/audit_checkpoint.py \
  --checkpoint ./runs/dsta/weights/model.safetensors --expected-keys-json ./runs/dsta/expected_keys.json \
  --strip-prefix "module." --output ./runs/dsta/checkpoint_audit.json

# 6. ThinkingPlan 初期化、From-Zero ゲート追跡、無限再試行防止付きバグ・実験記録、状態確認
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

# 7. 4段階の合理的懐疑フィルタ検証と HITL ロック済みローカル下書き生成（自動送信なし）
uv run python scripts/preflight_outreach.py \
  --finding-json ./runs/dsta/finding.json --contacts-json ./runs/dsta/contacts.json --output-dir ./runs/dsta/outreach_drafts
```

### 3. CLI 終了コード契約

| スクリプト | 主な責務 | 決定的終了コード |
| :--- | :--- | :--- |
| `scripts/discover_scholar.py` | 同名研究者の識別、全著作＋上下流/類似論文グラフ構築、ゲート判定・成果物準備度スコア算出 | `0` 正常 · `2` 同名候補競合（`--author-id` で確定） · `1` 設定/実行エラー |
| `scripts/verify_gate.py` | Gate A 3層学位論文除外 + Gate B トップカンファレンス本会議・ジャーナル併設トラック検証 | `0` `accept_top_venue` · `3` `reject_thesis` · `4` Workshop/Findings/プレプリント/対象外 · `1` エラー |
| `scripts/extract_contacts.py` | TeX `%` コメント除去・波括弧展開、PDF 全頁走査、ORCID および実名一致コミットからの連絡先抽出 | `0` 正常（未公開アドレスは `null` 維持） · `1` 設定/実行エラー |
| `scripts/audit_environment.py` | ホスト CUDA vs `macos_arm64_no_cuda` 判定、カスタム `.cu` 走査、`--exclude-newer` ロック生成 | `0` 正常 · `1` サブプロセス/実行エラー |
| `scripts/audit_checkpoint.py` | 8 MiB ストリーミング SHA256、`safetensors` / `pickletools` 検査 + `weights_only=True`、厳密キー/NaN/BN 監査 | `0` 厳密一致・健全 · `5` 危険な pickle、キー/形状不一致、`NaN`/`Inf` · `1` IO/引数エラー |
| `scripts/manage_ledger.py` | 永続的 `ThinkingPlan`、From-Zero `Z1..Z5` 追跡、バグ・実験 JSONL 台帳、`REPRODUCTION_LOG.md` 描画 | `0` 更新完了 · `7` `DuplicateRetryLoopError` · `6` `OutreachPolicyError` · `1` IO/引数エラー |
| `scripts/preflight_outreach.py` | 4段階懐疑フィルタ強制、誹謗中傷語ブロック、未検証 PR 抑止、ローカル HITL 事前審査パケット出力 | `0` 下書き出力 · `6` `OutreachPolicyError` · `1` IO/引数エラー |

## コーディングエージェント向けワンライン GitHub インストール

各コーディングエージェントの標準スキル探索ディレクトリへ直接クローンします（Cursor の内部予約領域 `~/.cursor/skills-cursor/` には絶対に配置しないでください）：

| エージェント環境 | プロジェクト単位パス（Git 管理対象） | 個人 / マシングループ共通パス |
| :--- | :--- | :--- |
| **Antigravity** | `.agents/skills/paper-audit/SKILL.md` | `~/.gemini/config/skills/paper-audit/SKILL.md` |
| **Codex** | `.cursor/skills/paper-audit/SKILL.md` | `~/.codex/skills/paper-audit/SKILL.md`（または `~/.cursor/skills/paper-audit/`） |
| **Claude Code** | `.claude/skills/paper-audit/SKILL.md` | `~/.claude/skills/paper-audit/SKILL.md` |
| **Cursor** | `.cursor/skills/paper-audit/SKILL.md` | `~/.cursor/skills/paper-audit/SKILL.md` *（`~/.cursor/skills-cursor/` は使用禁止）* |

```bash
# Antigravity（個人グローバルまたはプロジェクト単位）：
git clone https://github.com/sangcodex/paper-audit.git ~/.gemini/config/skills/paper-audit

# Codex（個人グローバルまたはプロジェクト単位）：
git clone https://github.com/sangcodex/paper-audit.git ~/.codex/skills/paper-audit

# Claude Code（個人グローバル）：
git clone https://github.com/sangcodex/paper-audit.git ~/.claude/skills/paper-audit

# Cursor（プロジェクト単位または ~/.cursor/skills —— ~/.cursor/skills-cursor/ への配置は厳禁）：
git clone https://github.com/sangcodex/paper-audit.git .cursor/skills/paper-audit
```

## トップカンファレンス論文ゲートと学位論文の厳格除外

対象会議レジストリは [`./config/venues.json`](./config/venues.json) に外部定義され、ビジョン・機械学習・AI・自然言語処理・グラフィックス・データ基盤・システム・PL/SE・セキュリティ・HCI の主要 26 トップ会議を網羅します：

| `GateVerdict` | 終了コード | マルチソース検出シグナル | デフォルト判定方針 |
| :--- | :---: | :--- | :--- |
| `reject_thesis` | `3` | OpenAlex/Crossref/DataCite `dissertation`、DBLP `phd/`/`ms/`、BibTeX `@phdthesis`/`@mastersthesis`、arXiv `comment` 学位表記、CNKI（`CMFD`/`CDFD`/`CDMD`）/ProQuest/ETD URL、PDF 1-3頁の表紙定型句または学位メタデータ `>= 3` 項目 | **厳格除外**（最優先・上書き不可） |
| `reject_workshop_or_companion` | `4` | Workshop 専用 OpenAlex Source ID（`CVPRW`, `ACL Demo`）、DOI/URL 識別子（`10.1109/cvprw*`, `acl-srw`, `/workshops/`）、Companion/Tutorial/Demo/Student Abstract 表記 | **デフォルト除外**（`--allow-workshops` 指定時のみ許可） |
| `reject_findings_track` | `4` | `Findings of ACL / EMNLP / NAACL`（`10.18653/v1/*.findings-*`、OpenAlex `S4363605144`） | **デフォルト除外**（`--allow-findings` 指定時のみ許可） |
| `reject_unaccepted_preprint` | `4` | `arXiv`（`10.48550/*`）、`bioRxiv`、`SSRN`、Crossref `posted-content`、または採択会議記録のない `Submitted to / Under review` のみ | **除外** |
| `accept_top_venue` | `0` | 本会議 OpenAlex `source_id` 完全一致、検証済み会議 DOI/論文集 URL、または許可済みジャーナル併設トラック（`SIGGRAPH / ACM TOG` Issues 4 & 6、`PVLDB`、`PACMPL`、`SIGMOD`、`FSE`） | **再現監査パイプラインへ受理** |
| `reject_non_top_venue` | `4` | `./config/venues.json` の許可リストに含まれない媒体 | **除外** |

## 合理的懐疑フィルタとアウトリーチ統治マトリクス

あらゆる差異は欠陥分類を受ける前に、**① 論文記述とコード行の厳密な対応付け**、**② 7項目の無過失説明の完全消去**、**③ 単一変数反証実験（`do(X)`）**、**④ 主張影響度（`claim_impact_ratio`）の定量化**の4段階を順に通過する必要があります：

| `SeverityTier` | 4段階フィルタ到達基準 | `outreach_drafts/` に生成可能なローカル下書き | 外部送信ゲート |
| :--- | :--- | :--- | :---: |
| `unverified_hypothesis` | Step 2 に `pending` または `blocked_by_hardware`（例：`macos_arm64_no_cuda` での `MPS` 実行のみ）が残存、または `do(X)` 反証実験が未完了 | 礼節あるプロトコル確認 GitHub Issue ＋ 筆頭・責任著者宛て照会メール（**外科的 PR は自動抑止**） | **人間参加型（HITL）承認必須** |
| `verified_noise` | 複数シード信頼区間（$\pm 2\sigma$）または浮動小数点許容誤差内；コード差異が代数的・最適化的に等価（単一損失の `0.5` 倍など） | `REPRODUCTION_LOG.md` への再現成功記録のみ；不具合 Issue や照会メールは生成しない | 該当なし |
| `minor_flaw` | ドキュメント記載漏れ、未固定依存関係、ベースライン順位や中核主張を変えない軽微な差異（`claim_impact_ratio < 0.25`） | 建設的な GitHub Issue ＋ 最小限の外科的 PR（チェックリストはすべて未チェック `- [ ]` を維持） | **人間参加型（HITL）承認必須** |
| `reproducibility_blocker` | 重み・分割・カスタム `.cu` 欠損、公式手順通りの入力でのクラッシュ、同等 CUDA・公開プロトコル整合後も残る許容超の乖離 | 構造化された再現照会 GitHub Issue ＋ **責任著者＋筆頭著者**宛ての技術確認メール | **人間参加型（HITL）承認必須** |
| `fatal_defect` | コード証跡と `do(X)` 反証実験により、訓練/評価データリーク、未開示の GT/検出器混在、中核数式破綻による主張逆転を閉ループ証明 | 客観的事実のみを記した**責任著者＋筆頭著者**宛て技術検証メール ＋ 再現可能な `do(X)` バンドル・`--legacy-*` 外科的 PR | **人間参加型（HITL）承認必須** |

## リポジトリ構造と永続的実行アーティファクト

```text
paper-audit/
├── README.md                             # 英語メインページ（5言語 1:1 構造同期）
├── README.zh.md                          # 簡体字中国語ドキュメント
├── README.zh-TW.md                       # 繁体字中国語ドキュメント
├── README.ja.md                          # 日本語ドキュメント
├── README.ko.md                          # 韓国語ドキュメント
├── LICENSE                               # MIT ライセンス
├── SKILL.md                              # 100% 英語表記の Agent Skill 仕様書
├── pyproject.toml                        # Python >= 3.11 パッケージ定義 (httpx, pypdf, safetensors)
├── .env.example                          # プロセス境界設定テンプレート（ハードコードポートなし）
├── config/venues.json                    # 26 トップカンファレンスおよび併設ジャーナルトラック定義
├── references/                           # SKILL.md から直接参照される 100% 英語ドメインマニュアル
│   ├── venue-and-thesis-gate.md
│   ├── env-and-checkpoint.md
│   ├── from-zero-and-continuous-loop.md
│   ├── skepticism-and-outreach.md
│   └── readme-blueprint.md
├── scripts/                              # uv 経由で実行する 7 本の決定的 CLI エントリポイント
└── paper_audit/ & tests/                 # 非同期コアエンジン、永続台帳状態機械、pytest スイート
```

各論文の再現実行は `runs/<paper-slug>/` 配下に原子的かつ再開可能な監査証跡バンドルを永続化します：

```text
runs/<paper-slug>/
├── gate_decision.json                    # GateVerdict 判定結果とマルチソース GateSignal 証跡
├── thinking_plan.json                    # 事前 ThinkingPlan、repro_mode、マルチエージェント役割分担
├── claim_ledger.json                     # 凍結された表・数式アンカー、データ分割数、評価設定フラグ
├── environment_report.json               # ホスト honest_boundary_tag とカスタム CUDA カーネル走査結果
├── env_manifest.lock.txt                 # uv --exclude-newer <repo-commit-date> 時間固定ロックファイル
├── checkpoint_audit.json                 # 8 MiB ストリーミング SHA256、安全読込、strict state_dict 監査結果
├── from_zero_modules.json                # クリーンルーム Z1..Z5 ゲート状態と未記載ハイパーパラメータ仮定
├── bug_ledger.jsonl                      # 追記専用 BUG-xxx 不一致・仕様欠落レコード
├── experiment_runs.jsonl                 # 追記専用 RUN-xxx 実験実行履歴・重複クラッシュ抑止ログ
├── REPRODUCTION_LOG.md                   # 自動描画ダッシュボードと next_recommended_action 指針
├── contacts.json                         # 筆頭著者＋責任著者の連絡先および抽出元証跡
└── outreach_drafts/                      # ローカル HITL 事前審査ドラフト（自動送信は一切行わない）
    ├── preflight_summary.md
    ├── github_issue.md
    ├── surgical_pr.md                    # unverified_hypothesis の場合は自動的に生成を抑止
    └── academic_email.txt
```

## プロセス境界設定と誠実なハードウェア能力境界

すべての外部エンドポイント、プロキシ URL、レート制限間隔、ストリーミング上限バイト数はプロセス境界で [`./.env.example`](./.env.example) に基づき一括検証されます：

| 環境変数 | 必須区分 | 用途 |
| :--- | :---: | :--- |
| `HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` | 通信環境依存 | プロセス境界で読み込む外部プロキシ URL。コード内にデフォルトポートは一切持ちません。 |
| `SCHOLARLY_CONTACT_EMAIL` | 推奨 | OpenAlex および Crossref REST API の Polite Pool 識別用連絡先メールアドレス。 |
| `REQUEST_TIMEOUT_S` / `CROSSREF_MAX_CONCURRENCY` | 任意 | リクエストタイムアウト（`25.0s`）および Crossref 並列セマフォ上限（`1..3`）。 |
| `ARXIV_MIN_INTERVAL_S` / `MAX_EPRINT_BYTES` / `MAX_PDF_BYTES` | 任意 | arXiv の単一接続 `>= 3.0s` 間隔制御とストリーミング上限（TeX `20 MiB`、PDF `15 MiB`）。 |
| `OPENALEX_API_KEY` / `SEMANTIC_SCHOLAR_API_KEY` / `GITHUB_TOKEN` / `HF_TOKEN` | 任意 | OpenAlex、Semantic Scholar、GitHub REST、HuggingFace Hub の認証レート枠拡張用トークン。 |

### ホストハードウェア能力タグ (honest_boundary_tag)

| `honest_boundary_tag` | ホスト条件 | 主張可能な検証範囲 | 厳禁される越権主張 |
| :--- | :--- | :--- | :--- |
| `linux_nvidia_cuda` | Linux + NVIDIA CUDA GPU | 学習済み重みの完全な精度再現、カスタム `.cu` カーネル実行、複数シード再学習、ハードウェア正規化レイテンシ比較 | GPU 型番や数値精度の違いを明記しない単純な実時間（wall-clock）比較 |
| `other_nvidia_cuda` | 非 Linux OS + NVIDIA CUDA GPU | 単一 GPU での CUDA 重み評価、静的コード・リーク監査、Linux `nccl` 非依存の学習検証 | 未検証の Linux 専用 `nccl` 分散学習や Triton カーネル動作の保証 |
| `macos_arm64_no_cuda` | Apple Silicon（`MPS` + `CPU`、CUDA なし） | Claim Ledger、数式—コード追跡、データリーク監査、ストリーミング SHA256 と `strict state_dict`、`CPU FP32` サブセット検証 | `MPS` 実行時のみの精度差を論文欠陥と断定すること、CUDA スループットの推測・捏造 |
| `cpu_only_no_cuda` | CPU 専用ホスト（CUDA なし） | 静的コード—数式・データリーク完全監査、安全な重みキー厳密照合、`CPU FP32` 決定的順伝播スモーク検証 | マルチ GPU 再学習の完了主張、AMP 学習挙動の一致主張、カスタム CUDA 演算の検証主張 |

## 責任ある学術開示に関する誓約

- **筆頭著者・責任著者双方への敬意**：正式な学術メールは初回から**責任著者（Corresponding Author）＋筆頭著者（First Author、共同筆頭著者を含む）**の双方へ連名で宛て、実装詳細の知見と長期的な学術連絡責任の双方を尊重します。
- **メールアドレスの推測・捏造ゼロ**：`%` コメント除去済み TeX 原稿、全ページ PDF 走査、公開 ORCID、実名一致コミットのみを根拠とし、未公開連絡先は `[UNVERIFIED — NOT PUBLISHED IN PRIMARY SOURCES]` として誠実に保持します。
- **認識論的衛生と無限ループ防止**：誹謗中傷語（`fraud`, `fake`, `fabricated`, `academic misconduct` 等）はアウトリーチ下書きとバグ台帳の双方で機械的に遮断（`OutreachPolicyError`、終了コード `6`）され、同一条件の重複クラッシュ再試行も遮断（`DuplicateRetryLoopError`、終了コード `7`）されます。
- **アンチボット順守と安全な逆シリアライズ**：上流の PoW/CAPTCHA 壁にはバイパスを試みず Fail-Closed（`ProviderChallengeError`）で停止し、外部の重みに対して `torch.load(..., weights_only=False)` を実行することは決してありません。

## テスト検証とライセンス

```bash
uv run pytest
```

本プロジェクトは **MIT License** の下で公開されています（詳細は [`./LICENSE`](./LICENSE)、[`./pyproject.toml`](./pyproject.toml)、[`./SKILL.md`](./SKILL.md) を参照）。
