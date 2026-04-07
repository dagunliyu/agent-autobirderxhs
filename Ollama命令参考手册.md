# Ollama 命令参考手册

> 最后更新：2026-04-07

---

## 一、模型管理

| 命令 | 说明 | 示例 |
|------|------|------|
| `ollama list` | 查看已安装的模型 | `ollama list` |
| `ollama pull <model>` | 下载模型 | `ollama pull qwen2.5` |
| `ollama rm <model>` | 删除模型 | `ollama rm qwen2.5` |
| `ollama cp <src> <dst>` | 复制模型 | `ollama cp qwen2.5 my-qwen` |
| `ollama push <model>` | 推送模型到仓库（需登录） | `ollama push my-model` |
| `ollama show <model>` | 查看模型详情 | `ollama show llama3` |

### `ollama show` 子命令

| 命令 | 说明 |
|------|------|
| `ollama show <model>` | 显示完整模型信息 |
| `ollama show --modelfile <model>` | 只显示 Modelfile |
| `ollama show --license <model>` | 只显示许可证 |
| `ollama show --system <model>` | 只显示系统提示词 |

---

## 二、运行与交互

| 命令 | 说明 | 示例 |
|------|------|------|
| `ollama run <model>` | 运行模型（交互式聊天） | `ollama run qwen2.5` |
| `ollama run <model> "prompt"` | 运行模型（单次提问） | `ollama run llama3 "你好"` |
| `ollama serve` | 启动 API 服务 | `ollama serve` |
| `ollama ps` | 查看正在运行的模型 | `ollama ps` |

### 管道输入

```bash
# 通过管道传入输入
echo "解释相对论" | ollama run qwen2.5

# 从文件读取
cat input.txt | ollama run llama3
```

---

## 三、交互模式内置命令

进入 `ollama run` 交互模式后，可使用以下 `/` 命令：

| 命令 | 说明 |
|------|------|
| `/help` | 显示帮助信息 |
| `/exit` | 退出交互模式 |
| `/bye` | 退出交互模式 |
| `/set <key> <value>` | 设置参数（如 `/set temperature 0.9`） |
| `/unset <key>` | 取消参数设置 |
| `/show` | 显示当前模型信息 |
| `/show system` | 显示系统提示词 |
| `/show license` | 显示许可证 |
| `/show modelfile` | 显示 Modelfile |
| `/save <name>` | 保存当前会话为新模型 |
| `/load <name>` | 加载已保存的会话 |
| `/clear` | 清除上下文历史 |
| `/context` | 显示当前上下文 Token 数 |
| `/history` | 显示会话历史 |
| `Ctrl+D` | 退出交互模式 |
| `Ctrl+C` | 中断当前生成 |

### 可设置的参数

在交互模式中通过 `/set` 设置：

| 参数 | 说明 | 示例 |
|------|------|------|
| `temperature` | 生成随机性（0-2，默认 0.8） | `/set temperature 0.7` |
| `top_p` | 核采样阈值（默认 0.9） | `/set top_p 0.95` |
| `top_k` | Top-K 采样（默认 40） | `/set top_k 50` |
| `num_predict` | 最大生成 Token 数 | `/set num_predict 2048` |
| `num_ctx` | 上下文窗口大小 | `/set num_ctx 8192` |
| `repeat_penalty` | 重复惩罚系数 | `/set repeat_penalty 1.1` |
| `seed` | 随机种子 | `/set seed 42` |
| `stop` | 停止序列 | `/set stop "<|im_end|>"` |

---

## 四、自定义模型（Modelfile）

### 创建自定义模型

1. 创建 `Modelfile` 文件：

```
FROM qwen2.5

# 系统提示词
SYSTEM "你是一个专业的编程助手，只回答技术问题。"

# 生成参数
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
PARAMETER repeat_penalty 1.1

# 停止序列
PARAMETER stop "<|im_end|>"

# 自定义模板（可选）
TEMPLATE """{{- if .System }}
System: {{ .System }}
{{- end }}
{{- if .Prompt }}
User: {{ .Prompt }}
{{- end }}
Assistant: {{ .Response }}"""
```

2. 构建模型：

```bash
ollama create mycoder -f Modelfile
```

3. 运行自定义模型：

```bash
ollama run mycoder
```

### Modelfile 指令参考

| 指令 | 说明 | 示例 |
|------|------|------|
| `FROM` | 基础模型 | `FROM qwen2.5:7b` |
| `SYSTEM` | 系统提示词 | `SYSTEM "你是一个助手"` |
| `PARAMETER` | 设置模型参数 | `PARAMETER temperature 0.7` |
| `TEMPLATE` | 自定义提示模板 | 见上方示例 |
| `MESSAGE` | 添加示例对话 | `MESSAGE user 你好` |
| `ADAPTER` | 使用 LoRA 适配器 | `ADAPTER ./my-lora.bin` |
| `LICENSE` | 设置许可证 | `LICENSE MIT` |

### 从 GGUF 文件导入

```
FROM ./my-model.gguf
PARAMETER temperature 0.7
SYSTEM "你是一个有帮助的AI助手。"
```

```bash
ollama create my-model -f Modelfile
```

---

## 五、API 调用

Ollama 默认监听 `http://localhost:11434`。

### 测试服务状态

```bash
curl http://localhost:11434
# 返回: Ollama is running
```

### 生成接口（`/api/generate`）

```bash
curl http://localhost:11434/api/generate -d '{
  "model": "qwen2.5",
  "prompt": "什么是量子计算？",
  "stream": false
}'
```

### 对话接口（`/api/chat`）

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "qwen2.5",
  "messages": [
    {"role": "user", "content": "你好"}
  ],
  "stream": true
}'
```

### OpenAI 兼容接口

```bash
curl http://localhost:11434/v1/chat/completions -d '{
  "model": "qwen2.5",
  "messages": [
    {"role": "system", "content": "你是一个助手"},
    {"role": "user", "content": "你好"}
  ]
}'
```

### Python 调用示例

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"  # 任意值
)

response = client.chat.completions.create(
    model="qwen2.5",
    messages=[{"role": "user", "content": "你好"}]
)
print(response.choices[0].message.content)
```

---

## 六、环境变量配置

### 核心配置

| 变量 | 说明 | 示例 |
|------|------|------|
| `OLLAMA_HOST` | API 监听地址和端口 | `set OLLAMA_HOST=0.0.0.0:8080` |
| `OLLAMA_MODELS` | 模型存储路径 | `set OLLAMA_MODELS=D:\models` |
| `OLLAMA_ORIGINS` | 允许的跨域来源 | `set OLLAMA_ORIGINS=*` |
| `OLLAMA_KEEP_ALIVE` | 模型保持加载时间 | `set OLLAMA_KEEP_ALIVE=5m` |

### 性能配置

| 变量 | 说明 | 示例 |
|------|------|------|
| `OLLAMA_NUM_PARALLEL` | 最大并行请求数 | `set OLLAMA_NUM_PARALLEL=4` |
| `OLLAMA_MAX_LOADED_MODELS` | 最大同时加载模型数 | `set OLLAMA_MAX_LOADED_MODELS=3` |
| `OLLAMA_FLASH_ATTENTION` | 启用 Flash Attention | `set OLLAMA_FLASH_ATTENTION=1` |

### GPU 配置

| 变量 | 说明 | 示例 |
|------|------|------|
| `CUDA_VISIBLE_DEVICES` | 指定 NVIDIA GPU | `set CUDA_VISIBLE_DEVICES=0,1` |
| `OLLAMA_GPU_OVERHEAD` | GPU 显存预留量 | `set OLLAMA_GPU_OVERHEAD=2048` |

### 代理配置

| 变量 | 说明 | 示例 |
|------|------|------|
| `HTTP_PROXY` | HTTP 代理 | `set HTTP_PROXY=http://127.0.0.1:7890` |
| `HTTPS_PROXY` | HTTPS 代理 | `set HTTPS_PROXY=http://127.0.0.1:7890` |
| `NO_PROXY` | 不走代理的地址 | `set NO_PROXY=localhost,127.0.0.1` |

> Windows 环境变量设置后需**重启终端**或 Ollama 服务才生效。

---

## 七、热门模型速查

| 模型 | 拉取命令 | 参数量 | 特点 |
|------|---------|--------|------|
| Llama 3.1 | `ollama pull llama3.1` | 8B | Meta 通用模型 |
| Qwen 2.5 | `ollama pull qwen2.5` | 7B | 通义千问，中文能力强 |
| Qwen 3 | `ollama pull qwen3` | 多版本 | 支持混合思维推理 |
| DeepSeek-R1 | `ollama pull deepseek-r1` | 14B | 推理能力强 |
| Gemma 3 | `ollama pull gemma3` | 多版本 | Google 开源 |
| Mistral | `ollama pull mistral` | 7B | 轻量高效 |
| Phi-4 | `ollama pull phi4` | 14B | Microsoft 小模型 |
| CodeLlama | `ollama pull codellama` | 7B/13B/34B | 代码生成专用 |
| Nomic Embed | `ollama pull nomic-embed-text` | 137M | 文本嵌入模型 |
| Llava | `ollama pull llava` | 多版本 | 多模态（图片+文本） |

> 更多模型查看：[https://ollama.com/library](https://ollama.com/library)

---

## 八、系统命令

| 命令 | 说明 |
|------|------|
| `ollama --version` | 查看版本号 |
| `ollama --help` | 显示帮助信息 |

---

## 九、常见问题排查

| 问题 | 排查方法 |
|------|---------|
| 服务未启动 | `curl http://localhost:11434` 检查 |
| GPU 未使用 | 检查 `nvidia-smi` 和驱动版本 |
| 模型下载失败 | 检查网络/代理配置 |
| 显存不足 | 减小 `num_ctx` 或使用量化模型 |
| 端口被占用 | 修改 `OLLAMA_HOST` 端口 |
| 查看日志 | Windows: 事件查看器 / Linux: `journalctl -u ollama` |
