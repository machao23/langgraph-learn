"""
LangGraph Step 3: 工具调用 Agent
================================
核心概念:
  - @tool 装饰器: 定义可供 LLM 调用的工具
  - llm.bind_tools(): 将工具绑定到 LLM，让 LLM 知道有哪些工具可用
  - ToolNode: LangGraph 内置的工具执行节点，自动执行 LLM 请求的工具调用
  - tools_condition: LangGraph 内置的路由函数，检查 LLM 输出是否包含 tool_calls

流程（ReAct 模式）:
  [START] --> agent --有 tool_call--> tools --> agent（循环，直到不再调用工具）
                    \\--无 tool_call--> [END]

和 Step 2 的区别:
  Step 2 的条件分支是"走一次就结束"
  这里的条件分支形成了循环: agent 可以多次调用工具，每次结果返回后再判断
"""

import os
from datetime import datetime
from typing import Annotated
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# ====== 配置 ======
BASE_URL = "http://ada-cli-golang.ctripcorp.com/coding-plan/v1"
MODEL = "gpt-5.4"

# ====== 1. 定义工具 ======
# @tool 装饰器将普通函数变成 LangChain 工具
# docstring 会作为工具描述发送给 LLM
MOCK_WEATHER = {
    "北京": {"temperature": 25, "condition": "晴朗", "humidity": 45},
    "上海": {"temperature": 28, "condition": "多云", "humidity": 65},
    "广州": {"temperature": 32, "condition": "雷阵雨", "humidity": 80},
}


@tool
def get_weather(city: str) -> str:
    """获取指定城市的当前天气信息。参数 city: 城市名称，如北京、上海、广州。"""
    weather = MOCK_WEATHER.get(city, {"temperature": 22, "condition": "晴", "humidity": 50})
    return f"{city}: {weather['temperature']}°C, {weather['condition']}, 湿度{weather['humidity']}%"


@tool
def get_current_time() -> str:
    """获取当前日期和时间。不需要参数。"""
    return datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")


tools = [get_weather, get_current_time]

# ====== 2. 初始化 LLM 并绑定工具 ======
llm = ChatOpenAI(
    base_url=BASE_URL,
    model=MODEL,
    api_key=os.environ.get("OPENAI_API_KEY", "not-set"),
)
# bind_tools 让 LLM 知道有哪些工具可用，LLM 会在回复中包含 tool_calls
llm_with_tools = llm.bind_tools(tools)


# ====== 3. 定义 State ======
# 使用 Annotated + add_messages 让 messages 自动追加而不是覆盖
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ====== 4. 定义 Agent 节点 ======
def agent_node(state: AgentState) -> dict:
    """调用 LLM（已绑定工具），返回回复或工具调用请求"""
    print(f"\n{'='*60}")
    print(f"[agent] 发送给 LLM 的原始消息:")
    print(f"{'='*60}")
    for msg in state["messages"]:
        print(msg)
        print()
    response = llm_with_tools.invoke(state["messages"])
    print(f"[agent] LLM 返回:")
    print(response)
    print(f"{'='*60}\n")
    return {"messages": [response]}


# ====== 5. 构建 Graph ======
graph_builder = StateGraph(AgentState)

# 添加节点
graph_builder.add_node("agent", agent_node)
# ToolNode 自动执行 LLM 请求的工具调用，并将结果作为 ToolMessage 返回
# 注意: 节点名必须叫 "tools"，因为 tools_condition 硬编码返回 "tools" 或 "__end__"
graph_builder.add_node("tools", ToolNode(tools))

# 边
graph_builder.add_edge(START, "agent")
# tools_condition 是 LangGraph 内置路由函数，检查最后一条 AIMessage:
#   - 有 tool_calls → 返回 "tools"（必须与上面的节点名一致）
#   - 无 tool_calls → 返回 "__end__"（即 END，图结束）
graph_builder.add_conditional_edges("agent", tools_condition)
# 工具执行完后，回到 agent 让 LLM 看到结果并决定下一步
graph_builder.add_edge("tools", "agent")

# 编译
graph = graph_builder.compile()


# ====== 6. 运行 ======
if __name__ == "__main__":
    print("=" * 50)
    print("LangGraph Step 3: 工具调用 Agent")
    print("=" * 50)
    print()

    test_questions = [
        "北京现在天气怎么样？",
        "现在几点了？",
        "先告诉我上海天气，再告诉我现在时间",
    ]

    for question in test_questions:
        print(f"用户: {question}")
        print()
        result = graph.invoke({"messages": [HumanMessage(content=question)]})
        # 最后一条消息就是 LLM 的最终回复
        final_message = result["messages"][-1]
        print()
        print(f"回复: {final_message.content}")
        print(f"(总共经过 {len(result['messages'])} 条消息)")
        print("-" * 50)
        print()
