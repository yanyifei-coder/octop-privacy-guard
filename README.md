# Privacy Guard Plugin for Octop

参考 [AstrLink](https://github.com/Calcium-Ion/AstrLink) 隐私保护机制实现的 Octop `hook` 插件：在消息与工具结果发往上游云端 LLM 之前进行本地敏感信息扫描与策略执行（`redact` / `block` / `warn`），并在模型流式响应及工具调用参数中自动还原占位符，确保本地体验无缝且敏感原文不离开本机。

## 核心能力

- **双层本地检测引擎**：
  - **L1 内置高精度规则引擎**（纯 Python、零额外依赖、开箱即用）：支持 `private_key`（PEM 私钥）、`api_key`（OpenAI / Anthropic / AWS / GitHub / Google / HuggingFace / Slack / Stripe 及显式密钥赋值）、`dsn`（含密码数据库连接串）、`jwt`、`email`、`cn_phone`（中国大陆手机号）、`cn_id_card`（18 位身份证 + MOD 11-2 校验）、`credit_card`（Luhn 校验）、`private_ip`（RFC1918 内网 IP），以及自定义正则与白名单。
  - **L2 原生 AstrLink Guard（ONNX，推荐，默认关闭）**：直接运行 Hugging Face 开源的 [`QuantumNous/astrlink-guard`](https://huggingface.co/QuantumNous/astrlink-guard)（INT8 仅 ~35 MB、Apache-2.0），纯 CPU 毫秒级（~7 ms）识别中英文及代码混合文本中的人名（`private_person`）、地址（`private_address`）、日期（`private_date`）、账号（`account`）、密钥（`common_secret`）等 10 类敏感实体；无需 PyTorch，也无需启动独立模型服务。
  - **L2 可选本地对话模型（Ollama / vLLM，默认关闭）**：对接本地 OpenAI-compatible 端点识别人名、地址、机构名等语义级 PII，支持文本哈希缓存与超时优雅降级。
- **不污染本地会话历史**：仅在 `awrap_model_call` 中对发往上游的消息副本脱敏，LangGraph Checkpoint 与本地历史保持原样。
- **会话级稳定占位符 + 实时流式还原**：同一 `thread_id` 内相同敏感词始终映射到同一 `[[PRIV:<CATEGORY>_<N>]]`，保护上游 Prompt Prefix Cache；内置 `RestoringChatModelProxy` 与前缀缓冲 `StreamRestorer`，即使占位符被流式 token 切开也能实时无感还原。
- **零明文审计日志**：可选记录 JSONL 审计日志，仅保存 SHA-256 哈希前缀与元数据，绝不写入敏感原文。

## 安装

### 方式一：通过 Octop Dashboard 一键安装（推荐）

打开 Octop Dashboard → **Admin → Plugins → 安装**，直接粘贴 GitHub Release 的 ZIP 直链：

```text
https://github.com/yanyifei-coder/octop-privacy-guard/releases/latest/download/privacy-guard.zip
```

### 方式二：通过 CLI 本地安装

```bash
git clone https://github.com/yanyifei-coder/octop-privacy-guard.git
octop plugin install ./octop-privacy-guard --force
octop plugin list
```

安装并全局启用后，插件会自动挂载到 Agent 中间件链（`priority=80`），无需修改 Octop 核心代码。

## 配置（YAML + 环境变量）

默认读取 `~/.octop/privacy-guard.yaml`（可通过 `OCTOP_PRIVACY_CONFIG` 指定其他路径），支持基于文件修改时间（`mtime`）的热重载，修改配置后下一轮对话自动生效。

### `~/.octop/privacy-guard.yaml` 示例

```yaml
enabled: true
default_policy: redact  # redact | block | warn | ignore

# 按敏感类别覆盖策略
category_policies:
  private_key: block
  api_key: redact
  dsn: redact
  jwt: redact
  email: redact
  cn_phone: redact
  cn_id_card: block
  credit_card: redact
  private_ip: warn

# 禁用不需要检测的类别
disabled_categories: []

# 白名单（精确匹配 + 正则匹配）
allowlist:
  exact:
    - "demo@example.com"
    - "192.168.1.1"
  patterns:
    - "@example\\.com$"

# 自定义正则规则（支持命名分组 (?P<value>...) 只脱敏值本身）
custom_rules:
  - name: internal_employee_id
    category: employee_id
    pattern: "\\bEMP-\\d{6}\\b"
    policy: redact
    enabled: true

# 还原与扫描选项
restore_in_response: true
restore_in_tool_calls: true
scan_system_message: false
inject_placeholder_hint: true

# 零明文审计日志（留空则不写文件）
audit_log_path: "~/.octop/logs/privacy-guard-audit.jsonl"

# L2 原生 AstrLink Guard ONNX 模型（推荐，需安装 onnxruntime tokenizers huggingface_hub）
# 国内网络首次自动下载可先设置环境变量：HF_ENDPOINT=https://hf-mirror.com
astrlink_guard:
  enabled: false
  model_dir: ""                           # 可选：指定已下载的本地 int8/ 目录以完全离线运行
  repo_id: "QuantumNous/astrlink-guard"
  variant: "int8"                         # int8 (~35MB CPU 推荐) | fp32
  local_files_only: false
  min_confidence: 0.65
  fail_open: true
  entities:
    - email
    - phone
    - account
    - payment_card
    - ip_address
    - common_secret
    - private_address
    - private_date
    - private_person

# L2 可选本地对话模型（兼容 Ollama / vLLM / LM Studio）
local_model:
  enabled: false
  base_url: "http://127.0.0.1:11434/v1"
  model: "qwen2.5:1.5b"
  api_key: "ollama"
  timeout_seconds: 2.0
  categories:
    - person_name
    - address
    - org_name
  fail_open: true   # 超时或异常时降级为仅 L1 规则检测；设为 false 则阻断请求
  max_chars: 4000
```

### 环境变量覆盖

| 环境变量 | 说明 |
|----------|------|
| `OCTOP_PRIVACY_CONFIG` | 自定义 YAML 配置文件路径 |
| `OCTOP_PRIVACY_ENABLED` | 总开关（`true` / `false`） |
| `OCTOP_PRIVACY_DEFAULT_POLICY` | 默认策略（`redact` / `block` / `warn` / `ignore`） |
| `OCTOP_PRIVACY_RESTORE_RESPONSE` | 是否在模型回复中还原占位符 |
| `OCTOP_PRIVACY_RESTORE_TOOL_CALLS` | 是否在工具调用参数中还原占位符 |
| `OCTOP_PRIVACY_SCAN_SYSTEM_MESSAGE` | 是否扫描 `system_message` |
| `OCTOP_PRIVACY_INJECT_HINT` | 是否注入占位符保留提示词 |
| `OCTOP_PRIVACY_AUDIT_LOG` | JSONL 审计日志路径 |
| `OCTOP_PRIVACY_ASTRLINK_GUARD_ENABLED` | 是否开启原生 AstrLink Guard ONNX 模型 |
| `OCTOP_PRIVACY_ASTRLINK_GUARD_DIR` | 本地 AstrLink Guard 模型目录（离线运行） |
| `OCTOP_PRIVACY_ASTRLINK_GUARD_VARIANT` | 模型精度变体（`int8` / `fp32`） |
| `OCTOP_PRIVACY_ASTRLINK_GUARD_OFFLINE` | 仅使用本地缓存（不访问网络） |
| `OCTOP_PRIVACY_ASTRLINK_GUARD_MIN_CONFIDENCE` | 实体置信度阈值（默认 `0.65`） |
| `OCTOP_PRIVACY_ASTRLINK_GUARD_FAIL_OPEN` | 模型异常或缺少依赖时是否降级放行 |
| `OCTOP_PRIVACY_LOCAL_MODEL_ENABLED` | 是否开启 L2 本地对话模型 |
| `OCTOP_PRIVACY_LOCAL_MODEL_URL` | 本地模型 OpenAI-compatible Base URL |
| `OCTOP_PRIVACY_LOCAL_MODEL_NAME` | 本地模型名称 |
| `OCTOP_PRIVACY_LOCAL_MODEL_API_KEY` | 本地模型 API Key |
| `OCTOP_PRIVACY_LOCAL_MODEL_TIMEOUT` | 本地模型超时时间（秒） |
| `OCTOP_PRIVACY_LOCAL_MODEL_FAIL_OPEN` | 本地模型异常时是否降级放行 |

## 测试

```bash
uv run pytest plugins/privacy-guard/tests/test_privacy_guard.py -v
```
