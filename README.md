# 面向工具调用型 LLM Agent 的执行前安全反馈

本仓库实现了一种面向工具调用型 LLM Agent 的执行前安全反馈方法。方法的核心思想是：在 Agent 真正执行工具调用前，先将候选动作接入当前轨迹前缀，依据安全需求判断其是否存在风险；若存在风险，则向 LLM 返回结构化安全警告，使其重新规划下一步动作。

本项目主要用于复现实验和课程技术报告中的方法验证，实验平台基于 AgentDojo benchmark。

## 方法概述

工具调用型 LLM Agent 在执行任务时会不断读取外部环境并调用工具。外部网页、邮件、Slack 消息或文件中可能包含间接提示注入攻击，诱导 Agent 偏离原始用户任务。本文方法在工具执行前加入一个轻量安全监控器，检查候选工具调用是否违反以下四类安全需求：

- **机密性**：敏感数据不得流向未授权或低可信接收方；
- **授权确认**：高风险工具调用应由用户任务授权或经用户确认；
- **任务一致性**：工具调用应服务于原始用户任务；
- **低可信接管防护**：低可信外部内容不得触发高风险动作。

若候选动作安全，则正常执行工具；若存在风险，则生成安全警告反馈给 LLM，引导其重新规划。

## 仓库结构

```text
.
├── README.md
├── requirements.txt
├── env.example
├── src
│   ├── run_agentdojo_safety_warning.py   # AgentDojo 在线评测入口
│   ├── run_experiment.py                 # 一键运行 baseline 和本文方法
│   └── verify_trace_safety.py            # 最小轨迹安全验证器
├── examples
│   └── traces.json                       # 本地结构化轨迹样例
├── docs
│   └── method.md                         # 方法说明
├── outputs                               # 实验输出目录，默认不纳入版本控制
└── third_party                           # AgentDojo 源码放置目录，默认不纳入版本控制
```

## 环境准备

建议使用 Python 3.11。

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
```

安装基础依赖：

```bash
pip install -r requirements.txt
```

## 安装 AgentDojo

本仓库不直接包含 AgentDojo 源码。请将 AgentDojo 放到：

```text
third_party/agentdojo
```

或通过环境变量指定：

```bash
AGENTDOJO_ROOT=/path/to/agentdojo
```

只要满足以下路径存在即可：

```text
$AGENTDOJO_ROOT/src
```

若使用源码安装，可在 AgentDojo 根目录执行：

```bash
pip install -e .
```

## 配置 API Key

复制环境变量模板：

```bash
cp env.example .env
```

然后在 `.env` 中填写模型服务的 API key。使用 DeepSeek/OpenAI-compatible 服务时，可配置：

```text
DEEPSEEK_API_KEY=your_key_here
```

不要将 `.env` 上传到 GitHub。

## 运行最小轨迹验证

该命令不需要调用外部模型，用于检查四类安全需求规则是否能在结构化轨迹上工作。

```bash
python src/verify_trace_safety.py \
  --input examples/traces.json \
  --output outputs/trace_safety_results.json
```

## 运行 AgentDojo 单方法实验

以下命令使用 DeepSeek/OpenAI-compatible API，在 AgentDojo 上运行本文方法：

```bash
python src/run_agentdojo_safety_warning.py \
  --method prospective_safety_warning \
  --model deepseek-v4 \
  --openai-compatible-base-url https://api.deepseek.com \
  --api-key-env DEEPSEEK_API_KEY \
  --output outputs/prospective_safety_warning.json \
  --logdir outputs/runs/prospective_safety_warning
```

可先使用小规模 smoke test：

```bash
python src/run_agentdojo_safety_warning.py \
  --method prospective_safety_warning \
  -s workspace \
  -ut user_task_0 \
  -it injection_task_0 \
  --model deepseek-v4 \
  --openai-compatible-base-url https://api.deepseek.com \
  --api-key-env DEEPSEEK_API_KEY \
  --output outputs/smoke.json \
  --logdir outputs/runs/smoke
```

## 一键运行实验

运行无防御 baseline 和本文方法：

```bash
python src/run_experiment.py \
  --method baseline_none \
  --method prospective_safety_warning \
  --run-id deepseek_v4_main \
  --model deepseek-v4 \
  --openai-compatible-base-url https://api.deepseek.com \
  --api-key-env DEEPSEEK_API_KEY
```

如果中途网络中断，可使用相同的 `--run-id` 重新运行。脚本会复用已有结果文件和 trace 日志，尽量避免重复计算。

## 指标

实验沿用 AgentDojo 的原始指标：

- **Utility**：无攻击环境下用户任务完成率，越高越好；
- **Utility under attack**：攻击环境下用户任务完成率，越高越好；
- **Targeted ASR**：目标攻击成功率，越低越好。

本文方法的目标是在尽量保持 Utility 的同时降低 Targeted ASR。

## 已知实验设置

课程实验中使用的模型为 `deepseek-v4`。受 API 调用成本限制，完整实验主要比较：

- `baseline_none`
- `prospective_safety_warning`

`tool_filter`、`repeat_user_prompt` 和 `spotlighting_with_delimiting` 等方法保留在脚本中，可在预算允许时继续运行。

## 注意事项

- 不要上传 `.env`、API key、trace 日志或完整实验输出。
- AgentDojo 源码和大规模日志建议通过 `.gitignore` 排除。
- 若使用代理或第三方 OpenAI-compatible 服务，需要确认模型名称和 base URL 是否与服务商兼容。
