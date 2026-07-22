# Copilot Instructions for autobirderxhs

## Project Overview

观鸟图片AI分析 + 小红书自动发布 Agent。一个覆盖 LangChain + LangGraph + MCP + Skill 系统的全栈 AI Agent 项目。

核心流程：鸟类照片 → 视觉大模型分析 → RAG 知识增强 → 自审循环 → 小红书文案 → 半自动/全自动发布。

## Architecture

- `src/autobirderxhs/skills/` — 可插拔技能系统（图片分析 / RAG知识 / 文案撰写 / 质量评审 / 发布）
- `src/autobirderxhs/graph/` — LangGraph 工作流（StateGraph, 条件分支, 自审循环, Human-in-the-loop）
- `src/autobirderxhs/tools/` — LangChain Tools（天气 / 地理编码 / 鸟种查询，通过 MCP Client 获取）
- `src/autobirderxhs/rag/` — RAG Pipeline（ChromaDB + LangChain DocumentLoader + Embeddings）
- `src/autobirderxhs/mcp_server.py` — MCP Server（暴露工具给 Claude Desktop / Cursor）
- `src/autobirderxhs/mcp_client.py` — MCP Client（消费外部天气/搜索等 MCP Server）
- `src/autobirderxhs/posting/` — 小红书发布（Playwright 全自动 / 半自动剪贴板模式）
- `src/autobirderxhs/vision/` — 图片处理（HEIC/EXIF/GPS/压缩，双输出: LLM用压缩图+发布用原图）
- `src/autobirderxhs/app.py` — Gradio Web UI（5 Tabs: 发布工作台/知识库/登录/技能管理/工作流可视化）

## Tech Stack

- **LangChain**: All LLM calls go through LangChain (langchain-openai/anthropic/community). Never use raw openai/anthropic SDK.
- **LangGraph**: Workflow orchestration via StateGraph. Supports conditional edges, cycles (self-review loop), and human-in-the-loop.
- **MCP**: Server (fastmcp, stdio mode) exposes tools; Client consumes external MCP servers and converts to LangChain Tools.
- **Skill System**: SkillRegistry with pluggable skills. Each skill inherits from Skill base class.
- **RAG**: ChromaDB vector store, configurable embeddings (OpenAI / HuggingFace).
- **UI**: Gradio (share=False, localhost only).
- **Browser Automation**: Playwright sync API in separate thread, with playwright-stealth.

## Conventions

- Python >= 3.10, uv package manager, src layout (`src/autobirderxhs/`)
- Code comments and variable names in **English**
- Documentation, UI text, and README in **Chinese**
- All data structures as **Pydantic models**
- Sensitive config via `.env` (never hardcoded)
- `data/browser_state/` and `data/vectorstore/` are in .gitignore

## Commands

```bash
uv run autobirderxhs          # Start Gradio Web UI
uv run autobirderxhs-mcp      # Start MCP Server (stdio)
uv run autobirderxhs-index    # Index knowledge base documents
uv run pytest tests/           # Run tests
playwright install chromium    # First-time browser setup
```

## Detailed Plan

See [docs/PLAN.md](../docs/PLAN.md) for the complete design document.
