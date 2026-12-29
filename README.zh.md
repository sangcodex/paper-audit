# paper-audit

[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a?style=flat-square)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-2563eb?style=flat-square&logo=python&logoColor=white)](./pyproject.toml)
[![Agent Skill: SKILL.md (100% EN)](https://img.shields.io/badge/Agent_Skill-SKILL.md_(100%25_EN)-059669?style=flat-square)](./SKILL.md)
[![Multi-Agent: /swarm Ready](https://img.shields.io/badge/Multi--Agent-%2Fswarm_Ready-0284c7?style=flat-square)](#多-agent-并发拓扑与从零洁净室验证)
[![Venue Gate: Top Conferences Only](https://img.shields.io/badge/Venue_Gate-Top_Conferences_Only-7c3aed?style=flat-square)](#顶会准入与学位论文门禁)
[![Outreach: HITL Locked](https://img.shields.io/badge/Outreach-HITL_Locked-d97706?style=flat-square)](#合理质疑与外联治理矩阵)

[English](./README.md) | **简体中文** | [繁體中文](./README.zh-TW.md) | [日本語](./README.ja.md) | [한국어](./README.ko.md)

面向计算机与人工智能顶会论文的自主多 Agent 协同复现 Skill 暨确定性异步 Python CLI 工具包，覆盖同名学者引文图谱消歧、官方代码审计与从零洁净室复现、持久化 Bug 与实验账本追踪、四步合理质疑定性及人工审批（HITL）锁定的学术外联预审。

> [!IMPORTANT]
> **硬性范围与自主安全边界：**
> 1. **仅限顶会正式录用论文（学位论文硬性拦截）**：多信号双门禁仅放行经权威元数据核验的顶会主会正刊（含白名单内的以刊代会轨道，如 `SIGGRAPH / ACM TOG`、`PVLDB`、`PACMPL`、`SIGMOD`、`FSE`），在启动任何环境构建前对**本科、硕士、博士学位论文**确定性一票否决（`reject_thesis`，退出码 `3`）。
> 2. **多 Agent 持续复现与从零五门阶梯验证**：统筹前置思考方案（`ThinkingPlan`）、四角色多 Agent 并发分工、无源码或残缺源码下的从零五门洁净室阶梯（`Z1..Z5`），以及带重复崩溃死循环阻断（退出码 `7`）的原子化 JSONL Bug/实验账本（`manage_ledger.py`）。
> 3. **诚实硬件边界核算**：自动探测宿主机计算后端，严格区分 `linux_nvidia_cuda` 全量指标等价复现与 `macos_arm64_no_cuda` / `cpu_only_no_cuda` 静态代码审计、预训练权重 `state_dict` 核验及 `CPU FP32` 子集冒烟——绝不外推伪造 CUDA 吞吐量，也绝不把仅在 `MPS` 上测得的数值漂移定性为论文缺陷。
> 4. **外联人工审批物理闸门（HITL Lock）**：GitHub Issue、带 `--legacy-*` 兼容开关的最小手术刀 PR，以及同时致信**通讯作者 + 第一作者**的正式学术邮件仅在本地生成预审草稿；工具绝不自动执行任何公网写入或邮件发送。

## 系统架构

```mermaid
flowchart LR
    A["学者姓名 / 论文标识输入"] --> B{"Gate A/B: 学位论文拦截与顶会核验"}
    B -- "学位论文 / Workshop / 未录用预印本" --> X["确定性拒绝 (退出码 3 或 4)"]
    B -- "accept_top_venue (退出码 0)" --> C["ThinkingPlan 与多 Agent 并发分发"]
    C --> D1["Track A/B: 官方产物审计 (--exclude-newer 与 strict state_dict)"]
    C --> D2["Track C: 从零五门洁净室构建 (Z1..Z5)"]
    D1 --> E["持久化 Bug 与实验账本 (manage_ledger.py)"]
    D2 --> E
    E --> F{"四步合理质疑过滤器与 do(X) 反证"}
    F --> G["本地 HITL 预审包 (Issue / 手术刀 PR / 一作+通讯双作者邮件)"]
```

## 多 Agent 并发拓扑与从零洁净室验证

### 1. 四角色多 Agent 并发分工拓扑

| Agent 角色 | 负责 CLI 入口与核心职责 | 隔离与禁止自评红线 |
| :--- | :--- | :--- |
| `Scout & Gatekeeper` | `discover_scholar.py`、`verify_gate.py`、`extract_contacts.py`；同名消歧、Gate A/B 证据链、一作+通讯真实邮箱账本 | 只读文献与通讯溯源；遇退出码 `2`、`3`、`4` 立即阻断下游复现流程 |
| `Math-to-Code & Leakage Auditor` | 静态 `Eq. (1..N) -> commit:file:line` 追踪、8 类张量/评测静默 Bug 扫描、训练/验证集泄露核查、`manage_ledger.py log-bug` | 对目标仓库与 TeX 源码只读审计；严禁直接修改模型或训练脚本 |
| `Env & From-Zero Builder` | `audit_environment.py`、`audit_checkpoint.py`、`manage_ledger.py track-module / log-run`；`--exclude-newer` 锁环境、官方运行或 `from_zero` 实现 | 独占隔离工作树与 `runs/<paper-slug>/`；严禁对自身复现指标签发最终验收结论 |
| `Skeptic & Independent Verifier` | 独立随机种子/子集复核、单变量 `do(X)` 反证实验、7 项无辜解释排尽核查、`preflight_outreach.py` | 独立审计 Builder 日志与 `REPRODUCTION_LOG.md`；强制执行 `unverified_hypothesis` 降级与 HITL 门禁 |

### 2. 从零复现五道洁净室验证阶梯 (Z1..Z5)

| 验证门 | 洁净室验证硬性要求 | 账本状态约束 (`manage_ledger.py`) |
| :---: | :--- | :--- |
| `Z1` | **形状与数据类型不变量**：对论文每个公式模块显式断言符号化张量维度（`B, T, J, C`）与 `dtype` | `track-module --shape-ok`；论文未声明超参一律登记为 `missing_spec_for_from_zero` |
| `Z2` | **有限梯度流与掩码隔离**：核验全部可训练参数梯度非零且无 `NaN`/`Inf`，因果/填充掩码与 `stop-grad` 边界严密 | `track-module --grad-ok`；梯度隔离未通过前严禁启动训练循环 |
| `Z3` | **推理确定性与批大小无关性**：固定随机种子下 `model.eval()` 在 `B=1` 与 `B=8` 间输出在浮点容差（`atol=1e-5`）内一致 | `track-module --det-ok`；排查跨样本视图混叠与批统计量泄露 |
| `Z4` | **单 Batch 过拟合验证**：在冻结小批次（`8-32` 样本）上实现 $\ge 90\%$ 损失下降，方可获准进入全量数据集训练 | `track-module --overfit-ok`（启动全量训练前须满足 `all_sanity_gates_passed == True`） |
| `Z5` | **同循环朴素基线公平消融**：在完全一致的训练循环与算力预算下对比论文新模块与朴素基线，证实真实增益 | `track-module --ablation-note "..."` 并配合 `log-run --stage counter_experiment` |

## 快速开始

### 1. 自然语言自主 Agent 触发指令

- **一键学者消歧与引文图谱发现**：
  > *“消歧学者 `Wenwu Yang`（`Zhejiang Gongshang University`，`pose estimation`），拉取其全部作品与上下游相关论文并执行顶会及学位论文门禁核验，定位官方仓库与官方权重，按复现就绪度排序推荐目标。”*
- **多 Agent 持续官方复现与权重审计**：
  > *“对 `arXiv:2403.19926` 执行多 Agent 持续复现审计：初始化 `ThinkingPlan` 与 `Claim Ledger`，用 `--exclude-newer` 锁定依赖，校验官方权重 `state_dict` 严格匹配，通过 `manage_ledger.py --block-duplicate-retry` 记录每轮实验与差异，并在本机 `honest_boundary_tag` 边界内汇报。”*
- **从零洁净室复现与持久化 Bug 账本审计**：
  > *“以 `from_zero` 模式按 `Z1..Z5` 五道验证门洁净室复现 `<已录用顶会论文>` 核心模块，将所有未声明超参与公式—代码出入记入 `bug_ledger.jsonl`，执行四步合理质疑过滤并在本地生成 HITL 外联预审草稿。”*

### 2. 确定性 CLI 命令执行

所有网络请求均在进程边界一次性读取代理配置（`HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` 或 `.env`），源码与文档零硬编码代理端口：

```bash
cp .env.example .env
# 在 .env 中填入当前会话代理 HTTPS_PROXY / HTTP_PROXY 与 SCHOLARLY_CONTACT_EMAIL

# 1. 同名学者消歧、全量作品 + 上下游图谱门禁核验及官方代码/预训练权重发现
uv run python scripts/discover_scholar.py \
  --author "Wenwu Yang" --institution "Zhejiang Gongshang University" --topic "pose estimation" \
  --enrich-artifacts --output ./runs/wenwu_yang_dossier.json --markdown-output ./runs/wenwu_yang_dossier.md

# 2. 单篇文献准入核验（退出码 0: accept_top_venue, 3: reject_thesis, 4: 其它拒绝）
uv run python scripts/verify_gate.py --arxiv "2403.19926" --output ./runs/dsta/gate_decision.json

# 3. 提取并溯源第一作者（含共同一作）+ 通讯作者真实邮箱（零猜测，未公开保持 null）
uv run python scripts/extract_contacts.py \
  --arxiv "2403.19926" --repo "https://github.com/zgspose/DSTA" --output ./runs/dsta/contacts.json

# 4. 检测本机诚实硬件边界、扫描自定义 CUDA 算子并编译时间锚定依赖锁文件
uv run python scripts/audit_environment.py \
  --repo-dir ./runs/dsta/repo --compile-lock ./runs/dsta/env_manifest.lock.txt --output ./runs/dsta/environment_report.json

# 5. 8 MiB 流式 SHA256 + safetensors / pickletools 白名单 + weights_only=True 严格状态字典审计
uv run python scripts/audit_checkpoint.py \
  --checkpoint ./runs/dsta/weights/model.safetensors --expected-keys-json ./runs/dsta/expected_keys.json \
  --strip-prefix "module." --output ./runs/dsta/checkpoint_audit.json

# 6. 初始化 ThinkingPlan、追踪 From-Zero 验证门、记录 Bug/实验防死循环账本并查看状态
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

# 7. 校验四步合理质疑过滤器并生成本地 HITL 锁定外联草稿（绝不自动发送）
uv run python scripts/preflight_outreach.py \
  --finding-json ./runs/dsta/finding.json --contacts-json ./runs/dsta/contacts.json --output-dir ./runs/dsta/outreach_drafts
```

### 3. CLI 脚本退出码契约

| 脚本路径 | 核心职责 | 确定性退出码 |
| :--- | :--- | :--- |
| `scripts/discover_scholar.py` | 同名学者消歧、全量作品 + 上下游/相似图谱构建、门禁过滤与代码/权重就绪度评分 | `0` 成功 · `2` 同名并列（用 `--author-id` 锁定） · `1` 配置/运行错误 |
| `scripts/verify_gate.py` | Gate A 三层学位论文一票否决 + Gate B 顶会主会与以刊代会轨道核验 | `0` `accept_top_venue` · `3` `reject_thesis` · `4` Workshop/Findings/预印本/非顶会 · `1` 错误 |
| `scripts/extract_contacts.py` | TeX `%` 去注释与花括号展开、全页 PDF 扫描、ORCID 与实名 Commit 邮箱溯源 | `0` 成功（未公开邮箱保持 `null`） · `1` 配置/运行错误 |
| `scripts/audit_environment.py` | 宿主机 CUDA vs `macos_arm64_no_cuda` 检测、自定义 `.cu` 算子扫描、`--exclude-newer` 锁依赖 | `0` 成功 · `1` 子进程/运行错误 |
| `scripts/audit_checkpoint.py` | 8 MiB 分块流式 SHA256、`safetensors` / `pickletools` 白名单 + `weights_only=True`、键/NaN/BN 核查 | `0` 严格匹配且健康 · `5` 危险 pickle、键/形状失配或 `NaN`/`Inf` · `1` IO/参数错误 |
| `scripts/manage_ledger.py` | 持久化 `ThinkingPlan`、From-Zero `Z1..Z5` 门追踪、Bug/实验 JSONL 账本与 `REPRODUCTION_LOG.md` 渲染 | `0` 更新成功 · `7` `DuplicateRetryLoopError` · `6` `OutreachPolicyError` · `1` IO/参数错误 |
| `scripts/preflight_outreach.py` | 四步质疑门槛强校验、违禁指控词拦截、未闭环禁出 PR、本地 HITL 外联预审包生成 | `0` 草稿落盘 · `6` `OutreachPolicyError` · `1` IO/参数错误 |

## 四大 Coding Agent 一行命令安装

直接克隆至目标 Coding Agent 的标准技能发现路径（切勿写入 Cursor 内部系统保留目录 `~/.cursor/skills-cursor/`）：

| Agent 平台 | 项目级路径（随仓库版本控制） | 个人级 / 本机全局路径 |
| :--- | :--- | :--- |
| **Antigravity** | `.agents/skills/paper-audit/SKILL.md` | `~/.gemini/config/skills/paper-audit/SKILL.md` |
| **Codex** | `.cursor/skills/paper-audit/SKILL.md` | `~/.codex/skills/paper-audit/SKILL.md`（或 `~/.cursor/skills/paper-audit/`） |
| **Claude Code** | `.claude/skills/paper-audit/SKILL.md` | `~/.claude/skills/paper-audit/SKILL.md` |
| **Cursor** | `.cursor/skills/paper-audit/SKILL.md` | `~/.cursor/skills/paper-audit/SKILL.md` *（严禁写入 `~/.cursor/skills-cursor/`）* |

```bash
# Antigravity（个人全局或项目级路径）：
git clone https://github.com/sangcodex/paper-audit.git ~/.gemini/config/skills/paper-audit

# Codex（个人全局或项目级路径）：
git clone https://github.com/sangcodex/paper-audit.git ~/.codex/skills/paper-audit

# Claude Code（个人全局路径）：
git clone https://github.com/sangcodex/paper-audit.git ~/.claude/skills/paper-audit

# Cursor（项目级或个人 ~/.cursor/skills —— 严禁写入 ~/.cursor/skills-cursor/）：
git clone https://github.com/sangcodex/paper-audit.git .cursor/skills/paper-audit
```

## 顶会准入与学位论文门禁

顶会白名单外置于 [`./config/venues.json`](./config/venues.json)，覆盖视觉、机器学习、人工智能、自然语言处理、图形学、数据与数据库、系统、编程语言与软件工程、安全及人机交互共 26 个顶级会议：

| `GateVerdict` | 退出码 | 多源检测信号 | 默认准入裁决 |
| :--- | :---: | :--- | :--- |
| `reject_thesis` | `3` | OpenAlex/Crossref/DataCite `dissertation`、DBLP `phd/`/`ms/`、BibTeX `@phdthesis`/`@mastersthesis`、arXiv `comment` 学位标记、知网（`CMFD`/`CDFD`/`CDMD`）/ProQuest/ETD 链接、PDF 前 3 页封面短语或 `>= 3` 项学位元数据槽位 | **硬性一票否决**（最高优先级，不可覆写） |
| `reject_workshop_or_companion` | `4` | Workshop 专属 OpenAlex Source ID（`CVPRW`、`ACL Demo`）、DOI/URL 标识（`10.1109/cvprw*`、`acl-srw`、`/workshops/`）、Companion/Tutorial/Demo/Student Abstract 标记 | **默认拦截**（需显式传 `--allow-workshops` 方可放行） |
| `reject_findings_track` | `4` | `Findings of ACL / EMNLP / NAACL`（`10.18653/v1/*.findings-*`、OpenAlex `S4363605144`） | **默认拦截**（需显式传 `--allow-findings` 方可放行） |
| `reject_unaccepted_preprint` | `4` | 仅有 `arXiv`（`10.48550/*`）、`bioRxiv`、`SSRN`、Crossref `posted-content` 或 `Submitted to / Under review`，无正式录用出版位置 | **拒绝准入** |
| `accept_top_venue` | `0` | 精确命中主会 OpenAlex `source_id`、受控会议 DOI/论文集 URL，或白名单内以刊代会轨道（`SIGGRAPH / ACM TOG` 第 4、6 期、`PVLDB`、`PACMPL`、`SIGMOD`、`FSE`） | **准入复现审计流水线** |
| `reject_non_top_venue` | `4` | 发表载体不在 `./config/venues.json` 顶会白名单内 | **拒绝准入** |

## 合理质疑与外联治理矩阵

任何异常在归入缺陷等级前必须依次通过四步验证门槛——**① 论文原文与代码行精确锚定**、**② 7 项无辜解释逐一排尽**、**③ 单变量最小反证实验（`do(X)`）** 与 **④ 核心声明冲击比量化（`claim_impact_ratio`）**：

| `SeverityTier` | 四步过滤器准入门槛 | 允许在 `outreach_drafts/` 生成的本地草稿 | 对外发布闸门 |
| :--- | :--- | :--- | :---: |
| `unverified_hypothesis` | Step 2 存在任一 `pending` 或 `blocked_by_hardware`（如 `macos_arm64_no_cuda` 仅跑 `MPS`），或缺少 `do(X)` 反证实验 | 礼貌的协议请教型 GitHub Issue + 双作者技术请教邮件（**强制抑制生成修复 PR**） | **必须人工审批（HITL）** |
| `verified_noise` | 落在多随机种子误差带（$\pm 2\sigma$）或浮点容差内；代码出入属代数/优化等价（如单损失乘 `0.5`） | 在 `REPRODUCTION_LOG.md` 记录正面复现核验；零 Bug Issue 或质疑邮件 | 不涉及外联 |
| `minor_flaw` | 文档漏参、依赖未锁或次要实现偏差，不改变任何基线排名与核心科学结论（`claim_impact_ratio < 0.25`） | 建设性文档/依赖 GitHub Issue + 最小手术刀 PR（核对清单全部保持未勾选 `- [ ]`） | **必须人工审批（HITL）** |
| `reproducibility_blocker` | 缺失权重/数据划分/自定义 `.cu` 算子、按文档输入崩溃，或对齐等价 CUDA 与公开协议后仍存超容差差距 | 结构化复现请教 GitHub Issue + 致**通讯作者 + 第一作者**的技术澄清邮件 | **必须人工审批（HITL）** |
| `fatal_defect` | 具备闭环代码证据与 `do(X)` 反证，证实训练/测试数据泄露、未声明真值框/检测框混排，或核心公式实现失效致结论反转 | 纯客观事实陈述的**通讯作者 + 第一作者**技术核实邮件 + 可复现 `do(X)` 脚本包及 `--legacy-*` 兼容手术刀 PR | **必须人工审批（HITL）** |

## 仓库目录结构与持久化运行产物

```text
paper-audit/
├── README.md                             # 英文主页面（五语种 1:1 结构对齐）
├── README.zh.md                          # 简体中文文档
├── README.zh-TW.md                       # 繁体中文文档
├── README.ja.md                          # 日文文档
├── README.ko.md                          # 韩文文档
├── LICENSE                               # MIT 开源许可证
├── SKILL.md                              # 100% 纯英文 Agent Skill 主规范文件
├── pyproject.toml                        # Python >= 3.11 包清单 (httpx, pypdf, safetensors)
├── .env.example                          # 进程边界配置模板（零硬编码代理端口）
├── config/venues.json                    # 外置 26 顶会主会与以刊代会轨道白名单
├── references/                           # 由 SKILL.md 一层直链的 100% 英文领域手册
│   ├── venue-and-thesis-gate.md
│   ├── env-and-checkpoint.md
│   ├── from-zero-and-continuous-loop.md
│   ├── skepticism-and-outreach.md
│   └── readme-blueprint.md
├── scripts/                              # 7 个通过 uv 执行的确定性 CLI 入口脚本
└── paper_audit/ & tests/                 # 异步领域引擎、持久化账本状态机与 pytest 测试集
```

每次复现运行均在 `runs/<paper-slug>/` 下沉淀原子化、可断点续跑的审计证据包：

```text
runs/<paper-slug>/
├── gate_decision.json                    # GateVerdict 裁决与多源 GateSignal 命中证据链
├── thinking_plan.json                    # 前置 ThinkingPlan、repro_mode 与多 Agent 角色分配表
├── claim_ledger.json                     # 冻结的表/公式锚点、划分样本数与评测协议开关
├── environment_report.json               # 宿主机 honest_boundary_tag 与自定义 CUDA 算子扫描报告
├── env_manifest.lock.txt                 # uv --exclude-newer <repo-commit-date> 时间锚定依赖锁
├── checkpoint_audit.json                 # 8 MiB 流式 SHA256、安全加载与 strict state_dict 报告
├── from_zero_modules.json                # 从零洁净室 Z1..Z5 门状态与未声明超参假设清单
├── bug_ledger.jsonl                      # 仅追加 BUG-xxx 差异与缺失规格持久化记录
├── experiment_runs.jsonl                 # 仅追加 RUN-xxx 实验轨迹与重复崩溃阻断记录
├── REPRODUCTION_LOG.md                   # 自动渲染的复现仪表盘与 next_recommended_action 指引
├── contacts.json                         # 第一作者 + 通讯作者联系信息与多源溯源轨迹
└── outreach_drafts/                      # 本地 HITL 外联预审草稿（绝不自动对外提交）
    ├── preflight_summary.md
    ├── github_issue.md
    ├── surgical_pr.md                    # 当等级为 unverified_hypothesis 时自动抑制不生成
    └── academic_email.txt
```

## 边界配置与诚实硬件能力核算

所有外部端点、代理 URL、节流间隔与流式字节上限均在进程边界通过 [`./.env.example`](./.env.example) 一次性读取并校验：

| 环境变量 | 是否必填 | 作用说明 |
| :--- | :---: | :--- |
| `HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` | 视会话网络而定 | 进程边界出站代理 URL；源码中绝不设置任何硬编码默认端口。 |
| `SCHOLARLY_CONTACT_EMAIL` | 推荐配置 | OpenAlex 与 Crossref 礼貌池（Polite Pool）请求头联系邮箱标识。 |
| `REQUEST_TIMEOUT_S` / `CROSSREF_MAX_CONCURRENCY` | 可选 | 单次请求超时（`25.0s`）与 Crossref 并发信号量上限（`1..3`）。 |
| `ARXIV_MIN_INTERVAL_S` / `MAX_EPRINT_BYTES` / `MAX_PDF_BYTES` | 可选 | arXiv 单连接 `>= 3.0s` 节流间隔及流式读取内存保护上限（`20 MiB` TeX、`15 MiB` PDF）。 |
| `OPENALEX_API_KEY` / `SEMANTIC_SCHOLAR_API_KEY` / `GITHUB_TOKEN` / `HF_TOKEN` | 可选 | 用于提升 OpenAlex、Semantic Scholar、GitHub REST 与 HuggingFace Hub 配额的认证凭据。 |

### 宿主机硬件诚实边界标签 (honest_boundary_tag)

| `honest_boundary_tag` | 宿主机条件 | 允许认领的验证结论 | 严禁越界宣称的结论 |
| :--- | :--- | :--- | :--- |
| `linux_nvidia_cuda` | Linux + NVIDIA CUDA GPU | 完整预训练权重指标对齐、自定义 `.cu` 算子编译运行、多随机种子重训、同级硬件归一化延迟 | 跨不同显卡型号不注明精度与设备差异直接对比裸墙钟耗时 |
| `other_nvidia_cuda` | 非 Linux 系统 + NVIDIA CUDA GPU | 单卡 CUDA 权重评测、静态代码与泄露审计、不依赖 Linux `nccl` 的训练验证 | 未经实测宣称 Linux 专属 `nccl` 分布式或 Triton 内核正常 |
| `macos_arm64_no_cuda` | Apple Silicon（含 `MPS` 与 `CPU`，无 CUDA） | Claim Ledger、公式—代码追踪、数据泄露核查、流式 SHA256 与 `strict state_dict`、`CPU FP32` 子集冒烟 | 将仅在 `MPS` 上测得的差距定性为论文缺陷；捏造或外推 CUDA 吞吐量 |
| `cpu_only_no_cuda` | 纯 CPU 主机（无 CUDA） | 全量静态代码—公式与数据泄露审计、安全权重严格键对账、`CPU FP32` 确定性前向冒烟 | 宣称完成多卡 GPU 训练复现、半精度 AMP 轨迹对齐或自定义 CUDA 算子验证 |

## 负责任学术披露准则

- **双作者对等尊重**：所有正式学术邮件从首封信起即同时致信**通讯作者 + 第一作者**（含全部共同一作），兼顾一线实验代码细节与长期学术通讯职责。
- **邮箱零猜测溯源**：仅采信剥离 `%` 注释后的 TeX 源码、完整页面 PDF 扫描、ORCID 公开档案或实名核验 Commit；未公开邮箱一律保持 `[UNVERIFIED — NOT PUBLISHED IN PRIMARY SOURCES]`。
- **客观措辞与防死循环安全**：外联草稿与 Bug 账本统一机械拦截主观指控词（`造假`、`学术不端`、`锤死`、`fraud`、`fake`、`fabricated`、`academic misconduct`，触发 `OutreachPolicyError` 退出码 `6`），并阻断未改动的重复崩溃重试（`DuplicateRetryLoopError` 退出码 `7`）。
- **反爬合规与反序列化安全**：遇上游 PoW/CAPTCHA 验证墙一律 Fail-Closed（`ProviderChallengeError`）绝不绕过；对外部不可信权重绝不调用 `torch.load(..., weights_only=False)`。

## 测试验证与开源许可

```bash
uv run pytest
```

本项目基于 **MIT License** 开源（详见 [`./LICENSE`](./LICENSE)、[`./pyproject.toml`](./pyproject.toml) 与 [`./SKILL.md`](./SKILL.md)）。
