# Nova · 陪伴型语音 Agent

**一个面向大学生日常陪伴与学科学习的本地优先 AI Agent 原型。**

Nova 将语音通话、情绪建模、长期记忆、学科辅助和工具调用整合到一个浏览器交互界面中。项目希望探索：如何让 Agent 不仅回答当下的问题，也能在多轮交互中保留有价值的上下文，并提供更自然的语音体验。

> 当前为开发原型（10.5 版本）。它不是心理咨询或医疗服务，也不应直接作为公网生产服务部署。

## 主要功能

| 模块 | 实现 |
|---|---|
| 💬 自然对话 | 支持离线规则式 StubLLM 和可选 OpenAI 兼容 LLM；使用 SSE 流式输出 |
| 🎙️ 连续语音交互 | 浏览器拾音、VAD 断句、本地 ASR；通话过程中支持语音播放打断 |
| 🧠 长期记忆 | SQLite 持久化、结构化记忆提取、召回、更新、忘记及对话摘要 |
| 💗 情绪与人设 | 情绪状态更新、语气调整和角色立绘切换 |
| 📚 学科辅助 | 12 个学科的思考框架、专业热词和语音输入纠错 |
| ⏰ 工具调用 | 包含记忆管理、提醒与工具执行轨迹展示 |

## 系统架构

```mermaid
flowchart TD
    U["用户"] --> UI["浏览器交互界面"]
    UI -->|"文字输入 / 麦克风采样"| ASR["ASR：Whisper / sherpa-onnx"]
    UI -->|"文字消息"| API["FastAPI / SSE / WebSocket"]
    ASR -->|"转写文本"| API
    API --> Agent["Agent 调度与工具调用"]
    Agent --> Context["上下文构建"]
    Context <--> DB[("SQLite：记忆、对话、摘要")]
    Context --> LLM["StubLLM / OpenAI 兼容 LLM"]
    LLM --> Agent
    Agent -->|"情绪及记忆更新"| DB
    Agent -->|"流式回复"| API
    API --> UI
    UI --> TTS["浏览器语音合成 / edge-tts"]
    TTS -->|"语音播放"| U
```

通话链路采用可选的 WebSocket 流式语音识别；未安装相关依赖或未准备模型时，可回退到 HTTP 整段识别方式。对于语音合成，浏览器方案无需额外后端依赖，edge-tts 是可选的联网增强。

### Agent 记忆机制

每次对话大致经历以下步骤：

1. 根据用户输入，从 SQLite 中召回相关的长期记忆。
2. 结合人设、情绪、学科上下文、历史摘要、最近对话与当前输入，构建上下文。
3. 由 LLM 决定直接回复还是调用工具；生成回复并通过 SSE 输出。
4. 分析并更新情绪状态、写入结构化记忆和对话记录，必要时压缩历史。

记忆召回的具体规则与优化分析见 [记忆算法分析](记忆算法分析与优化点.md)；该文档包含开发过程中的历史分析，当前实现以源码为准。

## 快速开始

推荐 Python 3.10 或更高版本，优先在 Windows 下使用（项目原始开发环境）。语音相关第三方依赖是否支持当前 Python 版本取决于其发布情况。

### 1. 克隆项目

```bash
git clone https://github.com/ziqbx/nova-agent.git
cd nova-agent
```

私有仓库需要登录具有访问权限的 GitHub 账号。

### 2. 安装核心依赖

Windows PowerShell：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 3. 启动服务

```powershell
.venv\Scripts\python.exe run.py
```

macOS / Linux 使用：

```bash
.venv/bin/python run.py
```

默认访问地址：[http://127.0.0.1:8000](http://127.0.0.1:8000)。也可以运行 `python -m uvicorn app:app --host 127.0.0.1 --port 8000`。

**不需要 API Key 也可运行离线 StubLLM 演示**；这是规则式原型，不等同于完整大语言模型能力。语音模型的首次下载、云端 LLM 和 edge-tts 可能需要网络。

### 4. 启用真实大模型（可选）

将 `.env.example` 复制为 `.env`，仅填写必要的配置：

```dotenv
OPENAI_API_KEY=你的API密钥
# OPENAI_BASE_URL=https://api.openai.com/v1
# OPENAI_MODEL=gpt-4o-mini
```

根据所用服务提供商填写兼容 API 地址和模型名称；不配置 API 密钥则使用 StubLLM。不要把 `.env` 或实际 API 密钥提交到 Git。

### 5. 启用语音增强（可选）

在已激活的虚拟环境中，按需安装：

```bash
# 本地 Whisper 整段语音识别
python -m pip install -r requirements-voice.txt

# WebSocket 流式语音识别
python -m pip install -r requirements-stream-asr.txt

# 联网后端语音合成
python -m pip install -r requirements-tts.txt
```

本地流式识别需要 `models/sherpa-streaming-zipformer-zh-14M/` 下的 encoder、decoder、joiner 和 tokens 文件。为适应上传接口的大小限制，encoder 权重无损拆为两个 `.part01` / `.part02` 文件。克隆仓库后，首次启用流式识别前执行：

```bash
python restore_model.py
```

脚本将两部分按顺序合并，并校验原始 ONNX 文件的 SHA-256；不会覆盖不同内容的现有模型。若模型不完整，应用仍可回退到 HTTP 整段识别。

在浏览器通过 localhost 访问，点击通话按钮并授予麦克风权限；无需直接打开 `index.html`。建议佩戴耳机，减少外放回声对语音打断的影响。

## 项目目录

```text
nova-agent/
├── app.py                 # FastAPI 后端、SSE、WebSocket、语音接口
├── agent_skeleton.py      # Agent 核心、记忆、情绪、人设与工具
├── index.html             # 交互界面、通话流程及立绘切换
├── asr.py                 # faster-whisper 本地语音识别
├── stream_asr.py          # sherpa-onnx 流式语音识别
├── tts.py                 # 可选 edge-tts 语音合成
├── subjects.py            # 学科思考框架
├── run.py                 # 启动脚本
├── hotwords/              # 各学科专业热词
├── hotwords.txt           # 通用热词
├── corrections.json       # 语音转写纠错
├── emotions/             # 情绪立绘资源
├── models/               # 可选流式 ASR 模型
├── docs/                 # 使用说明与技术设计
├── requirements*.txt     # 核心与可选依赖
├── .env.example          # 安全配置示例
└── .gitignore            # 排除本地密钥、数据库、缓存等
```

## API 概览

| 接口 | 用途 |
|---|---|
| `GET /api/state` | Agent 当前状态 |
| `POST /chat/stream` | 发送对话并接收流式回复 |
| `GET /api/memories` | 查看结构化记忆 |
| `GET /api/memories/search` | 查询记忆 |
| `PATCH /api/memories/{mem_id}` | 修改记忆 |
| `DELETE /api/memories/{mem_id}` | 删除或忘记记忆 |
| `POST /api/asr` | 整段语音识别 |
| `WS /ws/asr` | 流式语音识别 |
| `POST /api/tts` | 可选后端语音合成 |
| `GET /api/trace/recent` | 最近执行轨迹 |

启动后可在 [FastAPI 接口文档](http://127.0.0.1:8000/docs) 查看接口详情。

## 技术文档

- [使用指南](docs/使用指南.md)
- [通话模式及全双工设计](docs/通话模式说明.md)
- [语音链路延迟优化](docs/通话延时优化-落地说明.md)
- [记忆算法分析与优化点](记忆算法分析与优化点.md)
- [记忆输入纠错方案](记忆输入纠错方案.md)
- [历史修改说明](docs/修改说明.md)

## 数据与安全

- 默认数据库 `agent.db` 由应用在本地创建；原项目的历史对话、用户记忆和密钥不属于仓库内容。
- 云端 LLM 和 edge-tts 会向相应服务提供方发送完成任务所需的数据；不是全部链路都离线。
- 当前 FastAPI 服务面向本机开发，未针对公网鉴权、多租户隔离、限流等生产要求完成加固。不要直接开放到公网。
- 本仓库包含开发原型，尚未完成系统化性能评估与跨平台兼容性验证。模型及角色素材在公开发布前需要核实分发授权。

## 后续方向

- 完善中文长期记忆检索与冲突更新的测试。
- 为语音端到端延迟、打断准确性和记忆召回建立可重复评估。
- 增加自动化测试、依赖版本约束与更完善的部署文档。
- 强化私有数据保护、资源授权和安全边界。
