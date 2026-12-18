# AGENTS.md —— Claude Code / AI Agent 开发指南

## 生态规范对齐（必须）

- 唯一真源：https://github.com/VANexus/.rak-docs （本机 `RAK_DOCS_DIR`，默认同级 `../rak-docs` 或 `~/rak-docs`）
- 动手前必读：`SPEC.md` 相关章节、`docs/protocols/flowmind.md`、`docs/protocols/current.md`、`docs/identity/API.md`；本仓不保存规范/契约副本。
- 改跨仓协议或 flowmind 对外契约：**先改 rak-docs 并提 PR**，再改本仓代码；对外契约冻结，变更须双侧同步。
- flowmind 契约快照真源：rak-docs `contracts/schemas/flowmind/contracts.snapshot.json`；契约变更后运行 `python scripts/contract_check.py`（读取 `RAK_DOCS_DIR` / 同级 `../rak-docs` / `~/rak-docs` 的快照比对，不读本仓副本）。
- 发版：按 rak-docs `SPEC.md` S12.2（main 通过 verify → SemVer tag `vX.Y.Z` → `release.yml` 调 rak-gitops `release-image.yml` → Flux Image Automation；禁直推 main/镜像、禁 `kubectl set image`；对外契约冻结，变更须双侧同步）。

## 沟通与简化纪律（默认）

- **caveman**：默认压缩输出，去掉填充词、客套与重复解释；技术术语、代码、命令、错误原文保持不变。安全警告、不可逆操作确认、多步骤顺序或用户要求澄清时切换清晰模式，完成后恢复。
- **ponytail**：默认采用“最小完整改动”。依次复用仓库现有实现、标准库/平台能力、已安装依赖；不新增无人要求的抽象、配置、依赖或“以后再说”的代码。有意简化必须在代码处标注 `shortcut: <上限>，<升级触发>`（历史标记 `ponytail:`），合并前用 `ponytail-debt` 扫描；如仓库已有 `PONYTAIL-DEBT.md` 台账，则登记到该文件。
- 两个技能已安装在 `~/.agents/skills/`；各仓不复制技能正文，只在本文声明默认启用。
- **解冻边界（ECO-ADR-0029，2026-11-03 用户裁决）**：本仓已**正式解冻**，目标是重构为 GPU 微服务集群（控制面/数据面分离、按显存分组扩 worker）。解冻不等于放开纪律：重构按 ADR-0029 的 P0–P4 阶段推进，每阶段独立评审、可回退；**重构期对外契约冻结**（MCP wire、工具全名、SkillResult/manifest、REST 状态机、PG 表语义、联邦注册），任何契约变更需另立 ADR。
- 简化不得牺牲：信任边界校验、防数据丢失的错误处理、安全、可访问性、用户明确要求的功能。
- 绿地目标、迁移阶段与待办见 [docs/architecture/greenfield/design.md](docs/architecture/greenfield/design.md)；开工前先读，目标态不等于已实施。

> **解冻状态（ECO-ADR-0029，2026-11-03）**：本仓已正式解冻，目标形态为 GPU 微服务集群。
> 取代 2026-09-07 维护冻结裁决与 ECO-ADR-0024 §5。解冻后仍受两条约束：
> ① 重构期对外契约冻结（消费方 go-kernel / cross-dashboard 零改动）；
> ② 按 ADR-0029 阶段推进，生产切换单独批准。生态定位见
> https://github.com/VANexus/.rak-docs/blob/main/SPEC.md 。

> 给**使用 Claude Code（或类似 AI 编程助手）参与本仓库开发**的协作者看。
> 这份文档假设你熟悉 Claude Code 但不熟悉本项目代码结构。
> 与 `CLAUDE.md`（项目不变量 + 架构）互补；本文专注**开发工作流**。

## 30 秒上手

```bash
conda env update -n flowmind -f environment.yml   # 装依赖（environment.yml 是依赖真源）
conda run -n flowmind pip install --no-deps "simple-lama-inpainting>=0.1.2"  # stale metadata 见 environment.yml 注释
conda run -n flowmind pip install -e . --no-deps  # 包本体 + entry points
conda run -n flowmind ruff check src              # lint（必须通过）
for f in examples/*_demo.py; do
  PYTHONPATH=$PWD/src conda run -n flowmind python "$f"
done                                              # 跑 22 个 demo 冒烟
```

如果遇到任何概念不清楚，先看本文件对应章节，再问。

> **定位**（2026-09 收敛后）：`mcp-base-gpu` = MCP over HTTP SaaS 服务端，
> 单端口 8002 双通道（`/mcp` 轻技能 + `/api/v1/tasks` 长任务）。缺省加载三族共 20 个工具
> —— **localize 族 7 个**（视频本地化 GPU 流水线）+ **dsp 族 8 个**（抖音成片，算力全下沉云厂商）。
> **无 Makefile；pytest 用例在 `tests/`，另用 `examples/*_demo.py` 冒烟 + 真实调用。**
> **Docker 只有一处**：`deploy/ocr-sidecar/`（本机 OCR 侧车容器，**可选层、不挡启动**，cross-dashboard
> ADR-100）；起停看：`python scripts/ocr_sidecar_dev.py`（`--status` / `--down`）。
> GPU（P104-100，Pascal 6.1）与基础设施约定见 `CLAUDE.md`「本地模型」「架构」段。
> worktree 中验证一律 `PYTHONPATH=<worktree>/src conda run -n flowmind ...`。

## 仓库速览

```
src/flowmind/
├── contracts.py       # 对外契约（SkillResult / ReasoningChain / ...）── 改这里 = 改对外 API
├── rules.py           # 规则求值器（四段式链的「触发规则/数据证据」自动产出）
├── config.py          # FlowmindConfig = LocalizerConfig + InfraConfig（env → toml → 默认）
├── skill.py           # @skill 装饰器 + invoke() 入口 ── 融合点
├── manifest.py        # build_manifest() ── Agent 视角的能力清单
├── auth.py            # 调用方凭证校验（Bearer 短期 token）+ 租户上下文——ECO-ADR-0011
├── server.py          # FastMCP v1 薄壳 ── 把 _REGISTRY 暴露成 MCP tool
├── server_http.py     # 单端口唯一入口（8002）：MCP + REST 路由 + CORS + 凭证校验中间件
├── server_rest.py     # 发现 API：GET /api/v1/manifest[/id]
├── server_tasks.py    # 任务 REST：POST/GET /api/v1/tasks、download、health
├── tasks/
│   ├── store.py       # TaskStore：PG 持久层（PgBouncer 事务模式，幂等建表，启动恢复）
│   ├── manager.py     # TaskManager：GPU 串行执行 + 协作取消 + 终态分类 + TTL GC
│   ├── events.py      # MQTT 事件（mcp-base-gpu/tasks/{id}/events，终态 retain）
│   ├── vectors.py     # Milvus 字幕向量库（localize_segments，768 维 HNSW/COSINE）
│   └── gpu.py         # gpu_lane() / model_cache_guard() 双道闸
├── federation/        # 联邦自注册（MQTT + PG 双通道；默认关）——可选
└── skills/
    ├── __init__.py    # FAMILIES 族表（localize/edit/dsp）+ 族筛选 → 导入即 @skill 注册
    ├── localize_*.py  # localize 族 7 个（submit/status/retry/cancel/download/search/video）；
    │                  #   localize_video 为流水线本体（九阶段：ASR→分离→OCR→译→擦→TTS→混→向量化）
    ├── edit_*.py      # edit 族 5 个（Agent 智能剪辑：理解→文案→脚本→分镜→渲染全流水线）
    ├── dsp_*.py       # dsp 族 8 个（tts/timeline/image_to_video/bgm/subtitle/cover/cart/render）
    ├── content_hot_boards.py  # 未入族占位（helper 缺失，见 __init__ 注释）
    └── _*.py          # 23 个 helper（_decide/_diarize/_indextts/_cloud_asr/_local_asr/_dsp_*/_bge_embed/_media/_inpaint…）
examples/              # 22 个 demo（冒烟验证的唯一手段，本仓库无单测）
scripts/               # 开发工具（非包内）：check_dsp_env.py 环境自检、ocr_sidecar_dev.py 侧车起停看
deploy/ocr-sidecar/    # OCR 侧车镜像 + compose（本仓唯一的 Docker 落点）——可选层，不挡启动
docs/                  # 设计文档
```

## 典型任务与工作流

### 任务 1：修一个 bug

1. 写一个最小复现脚本（或直接调 `invoke("<id>", args)`）重现问题
2. 修源码 → 复现脚本确认修复
3. `conda run -n flowmind ruff check src` 通过再 commit
4. 提交格式 `<type>: <中文描述>`，type ∈ `feat/fix/docs/refactor/test/chore`

### 任务 2：加一个新技能

1. 在 `src/flowmind/skills/<name>.py` 写 `@skill` 函数（优先参考 `localize_status.py`
   —— 轻量只读；失败语义用 degraded SkillOutput 模式，见 CLAUDE.md）
2. `src/flowmind/skills/__init__.py` 的**族表 `FAMILIES`** 里按字母序追加模块名
   （`@skill` 重复 id 抛 ValueError；详见下方「技能族与族筛选」）
3. 可调参数：`config.py` 加 Config 类 + 纳入 `FlowmindConfig`
4. `examples/<name>_demo.py` 加 demo（三段式：happy / 默认 / 错误）
5. `ruff check src` 全绿 + demo 跑通 → commit

**铁律**：
- ❌ 不改 `server.py` / `contracts.py` / `manifest.py` / `skill.py`（除非改对外契约）
- ❌ 不留 `# TODO` 给下游开发者（可调项走 config + 通用默认）
- ❌ 不吞异常（任何失败必须走 `SkillResult(ok=False, error=...)` 或 `degraded=True`）

**技能族与族筛选（`FLOWMIND_SKILL_FAMILIES`）**：技能按**族**分组，族表在
`src/flowmind/skills/__init__.py` 的 `FAMILIES`（族名 → 模块名，**显式列名**，
延续「禁止幽灵 import」纪律：模块缺失即当场报错）。env
`FLOWMIND_SKILL_FAMILIES`（逗号分隔）选择只注册哪些族；**缺省 = 全部族**
（行为与历史一致）。现有族：`localize`（视频本地化 7 技能）、`dsp`（抖音成片 8 技能）。

族是「一个功能包一个 prefix」的落地手段：网关把每个 backend 的工具聚合为
`{prefix}__{remote_tool}`，prefix **每 backend 只有一个**——故新族若要有自己的
前缀，须以独立进程/部署注册（见 README「dsp 成片技能族」）：
`FLOWMIND_SKILL_FAMILIES=dsp FLOWMIND_MCP_PORT=8003 FLOWMIND_FEDERATION_BACKEND_ID=dsp
FLOWMIND_FEDERATION_PREFIX=dsp mcp-base-gpu` → 网关呈现 `dsp__timeline_build` 等八个。

### 任务 3：理解一段陌生代码

1. 用 `LSP` 工具查定义（goToDefinition / hover）
2. 看 `CLAUDE.md`「架构」段对每个文件的角色说明
3. 跑 `examples/*_demo.py` 看实际输出
4. 直接 `invoke("<id>", args)` 打一遍看 envelope（trace / metrics / error）

### 任务 4：升级某个依赖

```bash
# 1) 改 environment.yml（依赖真源）：加/升级 <pkg>
# 2) conda env update -n flowmind -f environment.yml   # 重装
for f in examples/*_demo.py; do PYTHONPATH=$PWD/src conda run -n flowmind python "$f"; done
conda run -n flowmind ruff check src
```

**依赖真源是 `environment.yml`（conda）**。GPU 相关版本（torch cu126）有 Pascal 6.1
约束：`torch==2.6.0+cu126` 是唯一仍带 Pascal 的 CUDA 构建（cu128+ 已剔除），勿升到
cu128+；`torch`/`torchaudio` 钉版必须在 `qwen-tts` / `funasr` 之后；
`nvidia-cublas-cu12` / `nvidia-cudnn-cu12` 已钉 torch 配套版（conda env update 的
pip 子进程带 -U，裸名称会被升到 12.9/9.25 破坏 CUDA 12.6 组合）；
`simple-lama-inpainting` 不在 pip 段（stale metadata `pillow<10` 在 py3.12 无解），
须按文件头序列 `--no-deps` 单独补装（均见 environment.yml 内注释）。

### 任务 5：合并一个 PR（maintainer 视角）

1. `gh pr view <N>` 看改动
2. `gh pr view <N> --json files` 看共享文件（`config.py` / `skills/__init__.py`）冲突风险
3. **没有 CI 的项目**（本仓库当前）：本地 fetch PR 分支 → 跑 ruff + demo → `git merge --no-ff`
4. 共享文件冲突：保留**双方新增**，import 按字母序

## 调试技巧

### 失败信号 → 检查方向

| 信号 | 看哪里 |
|---|---|
| `ok=False, error.code=NOT_FOUND` | `invoke()` 入口 / `_REGISTRY` / 是否漏注册 |
| `ok=False, error.code=VALIDATION` | 技能入参 BaseModel 的 Field 约束 |
| `ok=False, error.code=INTERNAL` + 「稍后重试」 | `TaskQueueFull`（队列满背压）——正常语义，非 bug |
| `degraded=True` | 技能自己判定降级 → 看 `degradation_reason` / `failure_category` |
| REST `429 {"error":"queue_full"}` | `max_pending_tasks` 水位满；查 `tasks.store.count_pending` |
| REST `404 {"error":"unknown_task"}` | task_id 不存在（或已被 GC 只删了 workdir——DB 行保留，应是 id 错） |
| health `components.pg=error` | PG 不可达：`FLOWMIND_PG_DSN` / `RAK_PG_*`（source rak .env） |
| health `components.mqtt=disabled` | `FLOWMIND_MQTT_HOST` / config `infra.mqtt_host` 均空（事件降级纯落库，非故障） |
| `report.diarize_backend="none"` | funasr 不可用或说话人分离失败（`auto` 下为**显式回落**，看 `quality` / ReasoningChain 的原因文本；`local` 下直接抛错） |
| MCP 工具列表没出现 | `_make_tool` 的 `__annotations__` 注入没生效 / server 启动失败 |
| torch `libcudart.so.13` 报错 | qwen-tts/funasr 把 torch 栈拉错版了——按 environment.yml 钉回 `2.6.0+cu126` |
| 入参 schema 多一层 `inp` | FastMCP v1 的固有行为，升 v2 可去（需重验 `_make_tool` 反射） |

### 单步追踪

```bash
# 加断点（任意源码位置）
import pdb; pdb.set_trace()

# 看 trace_id 贯穿与 envelope
PYTHONPATH=$PWD/src conda run -n flowmind python -c "
import flowmind.skills
from flowmind.skill import invoke
r = invoke('localize_status', {'task_ids': ['no-such-task']})
print(r.ok, r.metrics.degraded, r.data.failure_category)
"
```

### 端到端调试（单端口服务）

```bash
conda run -n flowmind mcp-base-gpu                 # 前台起（MCP + REST 同端口 8002）
curl http://127.0.0.1:8002/api/v1/health           # 组件状态
curl http://127.0.0.1:8002/api/v1/manifest          # 技能清单（缺省 15 个）
# MCP 探针：python + mcp 库 streamablehttp_client → list_tools 应恰好 7 个 localize_*（缺省全族则 15 个）
```

## MCP 联邦网关（rak-microservices/services/mcp-federation）

网关源码在 `platform/rak-microservices/services/mcp-federation`（运行 Service 名 `go-kernel:8090`），
独立部署；本仓不随附源码，契约以 rak-docs `docs/protocols/current.md` 为准（实现状态见 rak-microservices `docs/protocols/current.md`）。
与 Python 功能包的关系与约定：

- **端口约定**：Python 功能包 :8002（FastMCP + 任务 REST）＝网关后端；
  Go 网关 :8090＝对客户端唯一入口（`/mcp`、`/api/v1/tasks` 透传、
  `/api/v1/federation/*` 管理 API、`/metrics`、`/api/health`）。
- **聚合关系**：网关把本仓库 7 个 `localize_*` 工具以
  `{prefix}__{remote_tool}` 全名代理（`video_localizer__*`），另附内置
  `dify__*` 三工具；对 MCP 客户端呈现单一 `/mcp`。
  **prefix 每 backend 只有一个**（PG `federation_backends` 一行一 backend）——
  新族要自己的前缀即新 backend（独立进程/部署，用 `FLOWMIND_SKILL_FAMILIES`
  只注册该族）；dsp 族即按此注册为 `prefix=dsp`（工具名 `dsp__*`）。
- **注册协议**：本仓库 `FLOWMIND_FEDERATION_REGISTER=1` 启动后，经 MQTT
  （`mcp-base-gpu/federation/{register,heartbeat,unregister}`，QoS 1/0/1）
  + PG（`federation_backends`）双通道自注册；30s 心跳、90s 无心跳标
  offline（stale，工具保留）、优雅停机注销；默认关，不影响现有 demo。
- **开发铁律**：
  - 注册/心跳/注销 payload 与 PG 表结构改动**必须双侧同步**：
    `src/flowmind/federation/` ↔ `rak-microservices/services/mcp-federation/`；
  - 工具结果 structuredContent 顶层必须是 object（Python mcp pydantic
    校验约束，裸标量/数组直接 ValidationError）；
  - mcp-federation 侧提交前跑 `go vet ./... && go test ./...`（含
    `go test -race ./...`），命令详见 `rak-microservices/AGENTS.md`；
  - 契约细节（topic 表、指标清单、部署）见 rak-docs `docs/protocols/current.md`。

## 千万别做（Anti-patterns）

| 行为 | 为什么错 |
|---|---|
| 在 `server.py` 加新 tool 注册代码 | 违反"加技能不动 server"不变量 |
| 修改 `SkillResult` 信封字段 | 对外契约变更，所有 Agent 都要适配 |
| 写代码 TODO 留给用户 | 违反"不留 TODO 给下游"约定；可调项走 config |
| 在技能函数里 `try/except: pass` | 违反"错误永不静默"铁律 |
| 在 `diarize_backend=auto` 下静默丢弃说话人标签 | 违反"错误永不静默"，必须把跳过原因写进 `report` / `ReasoningChain` |
| 放宽 TaskManager `workers=1` 或 `gpu_lane` 信号量 | 单卡 8GB 显存预算 ~7.5G，并发即 OOM |
| 升级到 cu128+ 或调整 environment.yml 钉版顺序 | Pascal 6.1 硬约束：仅 cu126 保留 Pascal；torch/torchaudio 必须在 qwen-tts/funasr 之后；cublas/cudnn 已钉 torch 配套版；simple-lama 不在 pip 段（--no-deps 补装） |
| 跳过 `ruff check src` 直接 commit | lint 是合并前唯一的质量门 |
| 拿 `X-Rak-Tenant` 请求头做租户归属 | 归属只认已校验的 `Authorization: Bearer` token；头是可伪造的（ECO-ADR-0011 §4c） |
| 启用鉴权后让无凭证路径“看到全部任务” | 必须 fail-closed：无凭证 = 看不到任何任务（`auth.tenant_scope()` 已定三态） |
| 把 `flowmind.config.toml` / `.env` / 集群凭证提交进 git | 用户私有配置 + 安全红线 |

## 提交前 Checklist

- [ ] `conda run -n flowmind ruff check src` 全绿
- [ ] 若改了技能行为：对应 `examples/*_demo.py` 跑通（22 个全 PASS 为准）
- [ ] 提交信息 `<type>: <中文描述>`
- [ ] 若改了 `environment.yml`：确认已 `conda env update` 且 demo 通过、torch 栈未破坏
- [ ] 若改了 `config.py` / `skills/__init__.py`：留意 merge conflict hotspot

## 给 Claude Code 的额外提示

- **优先用 LSP** 查定义 / 重构（rename / go-to-impl / find-refs），比 grep 准
- **改架构前先读 `CLAUDE.md`**「关键约定」段 —— 那里有不变量
- **大改动先给方案**让用户确认再下手
- **改完跑 `examples/*_demo.py`** —— demo 跑通 = 技能没被破坏（最快冒烟测试）

## 🤖 第一次拿到这个项目（FRESH AGENT）

如果你刚被用户部署到这个 repo：**先读 README.md 顶部的「🤖 如果你是一个 AI Agent
第一次读到这个文件」段**——装依赖 → 起服务 → health 探活 → MCP 接入三步，
字段 schema 一律 `GET /api/v1/manifest/<skill_id>` 查询，不猜不读源码。
架构与不变量见 `CLAUDE.md`。

## Code Review 规范

- 重构期（ECO-ADR-0029）：任何改动先过代码 review（`/code-review` 或等价流程）再合；review 未通过 / P1 未收口不得合并。契约类变更（MCP wire、工具名、SkillResult、REST 状态机、PG 表语义、联邦注册）须先立 ADR。
- 合并走 GitHub PR；推送**只推 GitHub `origin`**，GitLab 由 sync Action 镜像，禁止直推 GitLab。
