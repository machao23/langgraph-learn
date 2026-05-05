"""
LangGraph Step 3b: 工具串行调用（依赖关系）
==========================================
核心概念:
  和 Step 3 一样使用 ReAct 循环，但演示工具之间有依赖关系的场景。

对比:
  Step 3 最后一个例子: "先告诉我上海天气，再告诉我现在时间"
    → LLM 可能一次性并行调用 get_weather 和 get_current_time（两者互不依赖）

  本例: "查一下北京天气，然后根据天气推荐穿搭"
    → LLM 必须先调用 get_weather 拿到天气数据
    → 再把天气数据传给 suggest_outfit 获取穿搭建议
    → 两次工具调用是串行的，第二次依赖第一次的结果

流程:
  第一轮: [START] → agent(调用 get_weather) → tools(执行 get_weather) → agent
  第二轮: agent(调用 suggest_outfit，传入天气结果) → tools(执行 suggest_outfit) → agent
  第三轮: agent(生成最终回复，不调用工具) → [END]
"""

import os
from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.globals import set_debug
set_debug(True)  # 打印完整的 LLM 请求和响应，包括 tools 列表

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# ====== 配置 ======
BASE_URL = "http://ada-cli-golang.ctripcorp.com/coding-plan/v1"
MODEL = "gpt-5.4"

# ====== 1. 定义工具（有依赖关系） ======
MOCK_WEATHER = {
    "北京": {"temperature": 5, "condition": "大风降温", "humidity": 30},
    "上海": {"temperature": 28, "condition": "闷热潮湿", "humidity": 85},
    "广州": {"temperature": 35, "condition": "暴晒高温", "humidity": 70},
    "哈尔滨": {"temperature": -10, "condition": "暴雪严寒", "humidity": 60},
}


@tool
def get_weather(city: str) -> str:
    """获取指定城市的当前天气信息。参数 city: 城市名称。"""
    weather = MOCK_WEATHER.get(city, {"temperature": 22, "condition": "晴", "humidity": 50})
    return f"{city}: 气温{weather['temperature']}°C, {weather['condition']}, 湿度{weather['humidity']}%"


@tool
def suggest_outfit(temperature: int, condition: str) -> str:
    """根据天气信息推荐穿搭。
    参数:
      temperature: 气温（摄氏度）
      condition: 天气状况描述，如"大风降温"、"暴晒高温"等
    """
    # 根据温度推荐基础穿搭
    if temperature <= 0:
        base = "羽绒服 + 保暖内衣 + 厚毛衣 + 围巾手套"
    elif temperature <= 10:
        base = "厚外套 + 毛衣 + 长裤"
    elif temperature <= 20:
        base = "薄外套 + 长袖 + 长裤"
    elif temperature <= 28:
        base = "T恤 + 薄长裤或短裤"
    else:
        base = "短袖短裤 + 凉鞋"

    # 根据天气状况追加建议
    extras = []
    if "雨" in condition or "潮湿" in condition:
        extras.append("带伞，穿防水鞋")
    if "风" in condition:
        extras.append("加防风外套")
    if "晒" in condition or "高温" in condition:
        extras.append("戴帽子墨镜，涂防晒霜")
    if "雪" in condition or "严寒" in condition:
        extras.append("穿雪地靴，戴帽子护耳")

    result = f"基础穿搭: {base}"
    if extras:
        result += f"\n额外建议: {'; '.join(extras)}"
    return result


tools = [get_weather, suggest_outfit]

# ====== 2. 初始化 LLM 并绑定工具 ======
llm = ChatOpenAI(
    base_url=BASE_URL,
    model=MODEL,
    api_key=os.environ.get("OPENAI_API_KEY", "not-set"),
)
llm_with_tools = llm.bind_tools(tools)


# ====== 3. 定义 State ======
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ====== 4. 定义 Agent 节点（增加轮次计数便于观察） ======
call_count = 0


def agent_node(state: AgentState) -> dict:
    """调用 LLM（已绑定工具），返回回复或工具调用请求"""
    global call_count
    call_count += 1
    print(f"\n{'='*60}")
    print(f"[agent 第{call_count}轮] 发送给 LLM 的原始消息:")
    print(f"{'='*60}")
    for msg in state["messages"]:
        print(msg)
        print()
    response = llm_with_tools.invoke(state["messages"])
    print(f"[agent 第{call_count}轮] LLM 返回:")
    print(response)
    print(f"{'='*60}\n")
    return {"messages": [response]}


# ====== 5. 构建 Graph（结构和 Step 3 完全一致） ======
graph_builder = StateGraph(AgentState)
graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", ToolNode(tools))
graph_builder.add_edge(START, "agent")
graph_builder.add_conditional_edges("agent", tools_condition)
graph_builder.add_edge("tools", "agent")
graph = graph_builder.compile()


# ====== 6. 运行 ======
if __name__ == "__main__":
    test_questions = [
        # 例1: 必须串行 —— suggest_outfit 需要 get_weather 的结果
        "查一下哈尔滨的天气，然后根据天气帮我推荐穿搭",
        # 例2: 多步串行 —— 先查天气，再根据结果推荐
        "我要去广州出差，那边天气怎么样？我该穿什么？",
    ]

    for question in test_questions:
        call_count = 0  # 重置轮次计数
        print(f"用户: {question}")
        print()
        result = graph.invoke({"messages": [HumanMessage(content=question)]})
        final_message = result["messages"][-1]
        print()
        print(f"回复: {final_message.content}")
        print(f"(总共经过 {len(result['messages'])} 条消息, agent 被调用 {call_count} 次)")
        print("-" * 60)
        print()
