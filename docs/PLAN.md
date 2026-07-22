# 观鸟图片AI分析 + 小红书自动发布 Agent — 完整设计方案

> 版本: v1.0 | 更新日期: 2026-03-27

## TL;DR

构建一个"麻雀虽小五脏俱全"的 Python AI Agent 项目，覆盖 **LangChain + LangGraph + MCP (Server & Client) + Skill 系统** 全栈技术。

**核心流程**：输入鸟类照片 → 视觉大模型分析 → RAG 知识增强 → 自审循环优化 → 生成小红书文案 → 半自动/全自动发布。

**技术栈分工**：

| 技术 | 角色 |
|------|------|
| **LangChain** | LLM 调用、Tool Calling、RAG Pipeline、结构化输出 |
| **LangGraph** | 多步工作流（条件分支、自审循环、Human-in-the-loop） |
| **MCP Server** | 将项目能力暴露为标准化工具（供 Claude Desktop/Cursor 等调用） |
| **MCP Client** | 消费外部 MCP Server（天气、地理编码等） |
| **Skill 系统** | 可插拔技能注册/发现/组合，Agent 自主选择调用 |

---

## 整体架构图

```
外部 MCP Servers               本项目 MCP Server
 (天气/地图/搜索)               (供 Claude Desktop 等调用)
       ↓                              ↑
   MCP Client ←──── autobirderxhs ────→ MCP Server
                          │
         ┌────── LangGraph StateGraph ──────┐
         │                                   │
         │  [图片处理]                        │
         │      ↓                            │
         │  [Skill: 图片分析] ───┐            │
         │                       ├→ merge    │
         │  [Skill: RAG鸟类知识] ┘           │
         │      ↓                            │
         │  [条件分支: 鸟种稀有度]             │
         │      ↓                            │
         │  [Skill: 文案撰写] ←─ loop        │
         │      ↓                ↑           │
         │  [Skill: 质量评审] ──→ 不合格      │
         │      ↓ 合格                       │
         │  [Human-in-the-loop: 用户确认]     │
         │      ↓                            │
         │  [Skill: 小红书发布]               │
         │      ↓                            │
         │     Done                          │
         └───────────────────────────────────┘
                    ↕
              Gradio Web UI (5 Tabs)
```

---

## 项目结构

```
agent-autobirderxhs/
├── pyproject.toml                       # uv 项目配置 + 依赖
├── .env.example                         # 环境变量模板
├── .gitignore
├── README.md                            # 项目文档（中文）
├── docs/
│   └── PLAN.md                          # 本文档
├── .github/
│   └── copilot-instructions.md          # Copilot 自动读取的项目指引
├── src/
│   └── autobirderxhs/                   # 主包（import: autobirderxhs.xxx）
│       ├── __init__.py
│       ├── __main__.py                  # python -m autobirderxhs 入口
│       ├── config.py                    # Pydantic Settings 配置管理
│       │
│       ├── skills/                      # ===== Skill 系统 =====
│       │   ├── __init__.py
│       │   ├── base.py                  # Skill 基类 + SkillRegistry
│       │   ├── bird_analysis.py         # 图片分析技能
│       │   ├── rag_knowledge.py         # RAG 鸟类知识检索技能
│       │   ├── copywriting.py           # 文案撰写技能
│       │   ├── review.py               # 文案质量评审技能
│       │   └── xhs_publish.py           # 小红书发布技能
│       │
│       ├── graph/                       # ===== LangGraph 工作流 =====
│       │   ├── __init__.py
│       │   ├── state.py                 # AgentState TypedDict
│       │   ├── nodes.py                 # 各节点函数（调用 Skills）
│       │   ├── edges.py                 # 条件边函数
│       │   └── workflow.py              # StateGraph 构建 + 编译
│       │
│       ├── tools/                       # ===== LangChain Tools =====
│       │   ├── __init__.py
│       │   ├── weather.py               # 天气查询 (via MCP Client)
│       │   ├── geocoding.py             # 地理编码 (via MCP Client)
│       │   └── bird_db.py               # 鸟种数据库查询
│       │
│       ├── rag/                         # ===== RAG Pipeline =====
│       │   ├── __init__.py
│       │   ├── indexer.py               # 文档加载 + 向量化 → ChromaDB
│       │   └── retriever.py             # 检索器
│       │
│       ├── vision/                      # ===== 图片处理 =====
│       │   ├── __init__.py
│       │   └── image_processor.py       # 加载/HEIC转换/EXIF/压缩/GPS提取
│       │
│       ├── posting/                     # ===== 小红书发布 =====
│       │   ├── __init__.py
│       │   ├── playwright_poster.py     # Playwright 全自动模式
│       │   ├── manual_poster.py         # 半自动模式
│       │   └── auth.py                  # Cookie/登录管理
│       │
│       ├── mcp_server.py                # ===== MCP Server =====
│       ├── mcp_client.py                # ===== MCP Client =====
│       └── app.py                       # ===== Gradio Web UI =====
│
├── data/
│   ├── knowledge/                       # 鸟类知识库文档（PDF/MD/TXT）
│   ├── vectorstore/                     # ChromaDB 持久化存储
│   └── browser_state/                   # Playwright cookie（不入 git）
│
└── tests/
    ├── test_skills.py
    ├── test_graph.py
    ├── test_image_processor.py
    ├── test_mcp_server.py
    └── test_config.py
```

---

## Phase 1: 项目骨架搭建

### Step 1 — 初始化项目结构 + uv 配置

- 创建 `pyproject.toml`（uv 项目），定义 Python >= 3.10
- Script 入口：
  - `autobirderxhs = "autobirderxhs.app:main"` — Web UI
  - `autobirderxhs-mcp = "autobirderxhs.mcp_server:main"` — MCP Server
  - `autobirderxhs-index = "autobirderxhs.rag.indexer:main"` — 知识库索引
- 创建 `src/autobirderxhs/__main__.py`（支持 `python -m autobirderxhs`）

**核心依赖**：

| 类别 | 包名 |
|------|------|
| LLM/Agent | `langchain`, `langchain-openai`, `langchain-anthropic`, `langchain-community`, `langgraph` |
| MCP | `mcp[server]`, `mcp[client]` 或 `fastmcp` |
| RAG | `chromadb`, `langchain-chroma` |
| UI | `gradio` |
| 浏览器自动化 | `playwright`, `playwright-stealth` |
| 图片 | `pillow`, `pillow-heif` |
| 基础 | `pydantic`, `pydantic-settings`, `python-dotenv`, `loguru`, `pyperclip`, `tenacity` |
| 开发 | `pytest`, `pytest-asyncio` |

### Step 2 — 配置管理 (`config.py`)

- 使用 pydantic-settings 读取 `.env`
- 配置项：LLM provider、API keys、模型名称、HTTP proxy（国内访问 OpenAI/Anthropic）、RAG 知识库路径、MCP server 地址列表、发布模式、cookie 路径
- 所有敏感信息通过环境变量传入，绝不硬编码

---

## Phase 2: Skill 系统（可插拔技能框架）

### Step 3 — Skill 基类 + 注册表 (`skills/base.py`)

```python
class Skill(ABC):
    name: str                    # 技能名称
    description: str             # 描述（供 Agent 理解何时调用）
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]

    @abstractmethod
    def execute(self, input) -> output: ...

class SkillRegistry:
    def register(self, skill): ...          # 注册（支持装饰器 @registry.skill）
    def get(self, name) -> Skill: ...       # 按名称获取
    def list() -> list[SkillInfo]: ...      # 列出所有已注册技能
    def match(query) -> list[Skill]: ...    # 语义匹配合适的技能
    # 运行时动态注册/禁用
```

### Step 4 — 各技能实现

| 技能 | 文件 | 输入 | 输出 | 备注 |
|------|------|------|------|------|
| 图片分析 | `bird_analysis.py` | 图片列表 + 提示词 | 鸟种名/特征/环境/稀有度 | LangChain ChatModel with vision; >4张自动降分辨率 |
| RAG知识 | `rag_knowledge.py` | 鸟种名称 | 学名/保护等级/栖息地/习性 | 调用 RAG retriever |
| 文案撰写 | `copywriting.py` | 分析结果+知识+提示词+(天气/地点) | `XHSPost(title≤20字, body≤1000字, tags×3-10)` | LangChain PydanticOutputParser |
| 质量评审 | `review.py` | XHSPost | `ReviewResult(passed, score, feedback)` | 标题/正文/标签各10分, ≥21分通过 |
| 发布 | `xhs_publish.py` | XHSPost + 图片 + 模式 | `PostResult(success, url, error)` | 调度 ManualPoster/PlaywrightPoster |

---

## Phase 3: LangChain 集成（LLM + Tools + RAG）

### Step 5 — LangChain LLM 配置

- `langchain-openai` (GPT-4o) / `langchain-anthropic` (Claude) / `langchain-community` (通义千问)
- 工厂方法根据 config 创建 ChatModel
- 统一 proxy 配置

### Step 6 — LangChain Tools (`tools/`)

| 工具 | 来源 | 功能 |
|------|------|------|
| `weather.py` | MCP Client → 外部天气 MCP Server | 日期+地点 → 天气描述 |
| `geocoding.py` | MCP Client → 外部地图 MCP Server | GPS坐标(EXIF) → 地名 |
| `bird_db.py` | 本地数据 | 鸟种名 → 保护等级/分布 |

这些 Tools 通过 LLM tool calling 自主选择调用（文案撰写 Skill 中）。

### Step 7 — RAG Pipeline (`rag/`)

- **indexer.py**：
  - LangChain `DirectoryLoader` + `RecursiveCharacterTextSplitter`
  - `OpenAIEmbeddings` / `HuggingFaceEmbeddings`（可配置）
  - ChromaDB 持久化到 `data/vectorstore/`
  - CLI: `uv run autobirderxhs-index`
- **retriever.py**：
  - ChromaDB retriever, MMR / similarity search
  - 返回 LangChain `Document` 列表

### Step 8 — 图片处理 (`vision/image_processor.py`)

- 格式：jpg/png/webp/**heic/heif**（pillow-heif 自动转 JPEG）
- EXIF：旋转修正（`ImageOps.exif_transpose`）+ GPS 坐标提取
- **双输出设计**：
  - `ImageData`（压缩后 base64） → LLM 分析用
  - `original_path`（原图路径） → 小红书上传用
- 批量处理，兼容 Gradio 临时路径
- 各 LLM 限制适配：OpenAI 20MB, Anthropic 5MB

---

## Phase 4: LangGraph 工作流

### Step 9 — AgentState 定义 (`graph/state.py`)

```python
class AgentState(TypedDict):
    images: list[ImageData]           # 处理后的图片
    original_paths: list[str]         # 原图路径（发布用）
    user_prompt: str                  # 用户提示词
    bird_analysis: BirdAnalysis       # 图片分析结果
    rag_knowledge: str                # RAG 检索的知识
    weather_info: str | None          # 天气（可选）
    location_info: str | None         # 地点（可选）
    draft_post: XHSPost | None        # 文案草稿
    review_result: ReviewResult|None  # 评审结果
    revision_count: int               # 修改次数
    final_post: XHSPost | None        # 最终文案
    publish_result: PostResult|None   # 发布结果
    publish_mode: str                 # semi-auto / auto / preview
```

### Step 10 — Graph 节点 (`graph/nodes.py`)

每个节点调用对应 Skill：

| 节点 | 调用 | 说明 |
|------|------|------|
| `process_images` | image_processor | 图片加载/转换 |
| `analyze_birds` | bird_analysis Skill | LLM 视觉分析 |
| `retrieve_knowledge` | rag_knowledge Skill | RAG 检索 |
| `enrich_context` | LangChain tools | LLM tool calling 自主决定查天气/地点 |
| `generate_copy` | copywriting Skill | 文案生成 |
| `review_copy` | review Skill | 质量评审 |
| `human_review` | LangGraph interrupt | 暂停等待用户编辑 |
| `publish` | xhs_publish Skill | 发布 |

### Step 11 — 条件边 + 工作流构建

**条件边**：
- `should_retry_copy(state)` — 评审不通过 & revision_count < 3 → 回到 generate_copy
- `select_copy_strategy(state)` — 根据稀有度选择不同 prompt template

**并行分支**：`analyze_birds` || `retrieve_knowledge` → 汇合 → `enrich_context`

**Checkpoint**：LangGraph `MemorySaver` 支持暂停/恢复

---

## Phase 5: MCP 双端

### Step 12 — MCP Server (`mcp_server.py`)

使用 `fastmcp` 或 `mcp` SDK 实现标准 MCP Server（stdio 模式）。

**暴露的 Tools**：

| Tool | 功能 |
|------|------|
| `analyze_bird_photos` | 图片路径列表 → 鸟类分析结果 |
| `generate_xhs_post` | 分析结果 + 提示词 → 小红书文案 |
| `run_full_pipeline` | 完整工作流（图片→文案→返回） |
| `list_skills` | 列出可用技能 |

**暴露的 Resources**：
- `bird-knowledge://` — 鸟类知识库

启动：`uv run autobirderxhs-mcp`

附 `claude_desktop_config.json` 示例。

### Step 13 — MCP Client (`mcp_client.py`)

- 连接外部 MCP Server（`.env` 配置地址列表）
- 自动将外部 MCP Server 工具转为 LangChain `Tool`
- 启动时自动发现并连接

---

## Phase 6: 小红书发布模块

### Step 14 — Playwright 全自动 (`posting/playwright_poster.py`)

- **sync API + 独立线程**（避免与 Gradio 事件循环冲突）
- `playwright-stealth` 反检测 + `persistent_context` 持久化
- 真实 User-Agent + viewport
- `set_input_files()` 上传原图（跨平台兼容）
- 随机延迟 2-5秒
- 可配置"保存草稿"（默认）或直接发布
- 发布前弹出确认（可跳过）

### Step 15 — 半自动 (`posting/manual_poster.py`)

- `pyperclip` 复制文案到剪贴板
- `webbrowser` 打开小红书创作者中心

### Step 16 — Cookie 管理 (`posting/auth.py`)

- 启动 Playwright 浏览器让用户手动登录
- 保存 browser state 到 `data/browser_state/`（.gitignore 排除）
- 检测 cookie 过期并提示重新登录

---

## Phase 7: Gradio Web UI

### Step 17 — Gradio 界面 (`app.py`)

**安全**：强制 `share=False`，仅绑定 `127.0.0.1`。

| Tab | 功能 |
|-----|------|
| **发布工作台** | 图片上传（≤9张）→ 提示词 → 配置(LLM/发布模式/自审开关) → `gr.Progress` 分步进度 → 预览编辑(标题/正文/标签) → 评审分数 → 重新生成/发布 |
| **知识库管理** | 上传鸟类文档(PDF/MD/TXT) → 触发索引 → 已索引列表 |
| **小红书登录** | 一键启动浏览器登录 → 登录状态显示 |
| **技能管理** | 已注册技能列表 → 启用/禁用 |
| **工作流可视化** | LangGraph Mermaid 图 + 当前节点高亮 |

---

## Phase 8: 测试 + 文档

### Step 18 — 单元测试

| 测试文件 | 覆盖 |
|----------|------|
| `test_skills.py` | 各 Skill execute 方法（mock LLM） |
| `test_graph.py` | LangGraph 端到端（mock Skills） |
| `test_image_processor.py` | 图片加载/HEIC/EXIF/压缩 |
| `test_mcp_server.py` | MCP Server 工具调用 |
| `test_config.py` | 配置加载 |

### Step 19 — README 文档

- 项目介绍（中文）+ 技术栈概览
- 架构图（Mermaid）
- 快速开始（`uv sync` + `playwright install chromium` + `.env` 配置）
- 各模块使用指南
- MCP Server 集成指南（Claude Desktop 配置）
- 知识库文档格式说明
- 开发指南

---

## Verification Checklist

- [ ] `uv run pytest tests/` — 单元测试通过
- [ ] Skill 测试：每个 Skill 单独调用，输入输出 schema 正确
- [ ] LangGraph 工作流：完整流程跑通
- [ ] 自审循环：Mock 低分评审，验证循环 ≤3 次
- [ ] RAG：放入测试文档 → 索引 → 查询能召回相关段落
- [ ] MCP Server：`uv run autobirderxhs-mcp`，MCP Inspector 调用成功
- [ ] MCP Client：外部天气 MCP Server 连接正常
- [ ] Gradio UI：上传图片 → 完整流程 → 预览正确
- [ ] 半自动发布：剪贴板复制 + 浏览器打开
- [ ] 全自动发布：Cookie 登录 → 保存草稿测试
- [ ] 跨平台：Windows + Mac 各跑一遍

---

## Key Decisions

| 决策 | 选择 |
|------|------|
| 框架 | LangChain + LangGraph + MCP (双端) + Skill 系统 |
| LLM | 默认 GPT-4o，可切换 Claude / 通义千问 |
| RAG | ChromaDB，Embeddings 可配置 |
| MCP Server | stdio 模式，兼容 Claude Desktop / Cursor |
| MCP Client | 连接多个外部 MCP Server |
| UI | Gradio Web UI（5 Tabs） |
| 发布 | 默认半自动，可选全自动（Playwright），默认存草稿 |
| Skill | 运行时可插拔注册表 |
| 安全 | Cookie/API Key 不入 git；share=False |
| 范围 | 第一阶段不含图片裁剪/视频剪辑 |
| 语言 | 代码注释英文，文档/UI 中文 |
| 包管理 | uv |

---

## 技术栈覆盖一览

| 技术 | 场景 | 关键模块 |
|------|------|----------|
| LangChain ChatModel | 统一 LLM 调用 | `skills/*` |
| LangChain Tool Calling | LLM 自主调用外部工具 | `tools/*`, `skills/copywriting.py` |
| LangChain RAG | 鸟类知识增强 | `rag/*`, `skills/rag_knowledge.py` |
| LangChain Structured Output | XHSPost Pydantic 解析 | `skills/copywriting.py` |
| LangGraph StateGraph | 多步工作流编排 | `graph/*` |
| LangGraph Conditional Edge | 稀有度分支 + 自审循环 | `graph/edges.py` |
| LangGraph Human-in-the-loop | 发布前用户确认 | `graph/nodes.py` |
| LangGraph Checkpoint | 工作流暂停/恢复 | `graph/workflow.py` |
| MCP Server | 暴露项目工具 | `mcp_server.py` |
| MCP Client | 消费外部工具 | `mcp_client.py` |
| Skill Registry | 可插拔技能管理 | `skills/base.py` |
| Playwright | 浏览器自动化 | `posting/playwright_poster.py` |
| Gradio | Web UI | `app.py` |
| ChromaDB | 向量存储 | `rag/indexer.py` |

---

## 建议实施顺序

```
Phase 1 (骨架)
  → Phase 2 (Skill 系统)
    → Phase 3 (LangChain: LLM + Tools + RAG)
      → Phase 4 (LangGraph 工作流)
        → Phase 6 (小红书发布)
          → Phase 5 (MCP 双端)
            → Phase 7 (Gradio UI)
              → Phase 8 (测试 + 文档)
```

> MCP 放在发布之后，因为 MCP Server 需要 Skill 和 Graph 就绪后才能暴露完整能力。
