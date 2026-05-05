# LangGraph Learn

从零开始学习 [LangGraph](https://github.com/langchain-ai/langgraph) 的渐进式示例集合。每个 step 文件都是独立可运行的，由浅入深地演示 LangGraph 的核心概念。

## 环境要求

- Python 3.10+
- OpenAI 兼容的 API Key（支持 OpenAI、DeepSeek 等）

## 快速开始

```bash
# 克隆项目
git clone https://github.com/YOUR_USERNAME/langgraph-learn.git
cd langgraph-learn

# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt

# 设置 API Key
export OPENAI_API_KEY="your-api-key"

# 运行任意示例
python step1_basic_graph.py
```

## 示例目录

| 文件 | 主题 | 核心概念 |
|------|------|----------|
| `step1_basic_graph.py` | 最简 Graph | TypedDict State、add_node、add_edge、compile、invoke |
| `step2_conditional.py` | 条件分支 | add_conditional_edges、路由函数、ChatOpenAI |
| `step3_tool_agent.py` | 工具调用 Agent | @tool、bind_tools、ToolNode、ReAct 循环 |
| `step3b_serial_tools.py` | 工具串行调用 | 工具间依赖关系、串行 vs 并行 |
| `step4_memory_chat.py` | 多轮对话 + Memory | MemorySaver、thread_id、跨 invoke 上下文保留 |
| `step5_supervisor.py` | Supervisor 多 Agent | 任务拆解、意图分发、多 Worker 协调 |
| `step5b_state_recovery.py` | 状态跟踪与故障恢复 | checkpointer、get_state、断点恢复 |
| `step6_dynamic_dependency.py` | LLM 动态判断依赖 | LLM 自动分析调用顺序、并行/串行决策 |
| `step6b_forced_serial.py` | 数据依赖 vs 逻辑依赖 | 数据依赖强制串行、逻辑依赖可并行 |

## 学习路径

```
Step 1 (基础图) → Step 2 (条件分支) → Step 3 (工具调用)
                                          ↓
                                     Step 3b (串行工具)
                                          ↓
                                     Step 4 (多轮记忆)
                                          ↓
                                     Step 5 (多Agent)
                                          ↓
                                     Step 5b (故障恢复)
                                          ↓
                                     Step 6 (动态依赖)
                                          ↓
                                     Step 6b (依赖对比)
```

## License

[MIT](LICENSE)
