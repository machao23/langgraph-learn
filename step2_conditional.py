"""
LangGraph Step 2: 条件分支
=========================
核心概念:
  - add_conditional_edges: 根据路由函数的返回值动态选择下一个节点
  - 路由函数: 读取当前 State，返回字符串表示目标节点名
  - ChatOpenAI: 通过 OpenAI 兼容接口接入 LLM

流程:
  [START] --> classifier --"weather"--> weather_handler --> [END]
                         \\--"chat"----> chat_handler    --> [END]

和 Step 1 的区别:
  Step 1 用 add_edge（固定走向），这里用 add_conditional_edges（运行时决定走向）
"""

import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
import httpx

# ====== 配置 ======
BASE_URL = "http://ada-cli-golang.ctripcorp.com/coding-plan/v1"
MODEL = "gpt-5.4"

# ====== 1. 初始化 LLM ======
# 使用自定义 http_client 解决 httpx 默认传输与内部网关的兼容问题
http_client = httpx.Client(transport=httpx.HTTPTransport())
llm = ChatOpenAI(
    base_url=BASE_URL,
    model=MODEL,
    api_key=os.environ.get("OPENAI_API_KEY", "not-set"),
    http_client=http_client,
)


# ====== 2. 定义 State ======
class ClassifierState(TypedDict):
    user_input: str   # 用户输入
    intent: str       # 意图分类结果: "weather" 或 "chat"
    response: str     # 最终回复


# ====== 3. 定义节点 ======
def classifier_node(state: ClassifierState) -> dict:
    """调用 LLM 判断用户意图"""
    user_input = state["user_input"]
    print(f"  [classifier] 分析用户输入: {user_input}")

    result = llm.invoke(
        f"判断以下用户输入的意图，只回复一个词：'weather' 或 'chat'。\n"
        f"如果用户在问天气、温度、下雨等天气相关问题，回复 weather。\n"
        f"否则回复 chat。\n\n"
        f"用户输入: {user_input}"
    )

    intent = result.content.strip().lower()
    # 确保结果只有 weather 或 chat
    if "weather" in intent:
        intent = "weather"
    else:
        intent = "chat"

    print(f"  [classifier] 判断意图: {intent}")
    return {"intent": intent}


def weather_handler(state: ClassifierState) -> dict:
    """处理天气相关问题"""
    user_input = state["user_input"]
    print(f"  [weather_handler] 处理天气问题")

    result = llm.invoke(
        f"用户问了一个天气相关的问题，请用中文简短回答。\n"
        f"（注意：你没有实时天气数据，就编一个合理的回复即可）\n\n"
        f"用户问题: {user_input}"
    )
    return {"response": result.content}


def chat_handler(state: ClassifierState) -> dict:
    """处理闲聊"""
    user_input = state["user_input"]
    print(f"  [chat_handler] 处理闲聊")

    result = llm.invoke(
        f"用户在跟你闲聊，请用中文简短友好地回复。\n\n"
        f"用户说: {user_input}"
    )
    return {"response": result.content}


# ====== 4. 路由函数 ======
def route_by_intent(state: ClassifierState) -> str:
    """根据 intent 决定下一个节点"""
    intent = state["intent"]
    print(f"  [router] intent={intent}，路由到 {intent}_handler")
    return intent  # 返回 "weather" 或 "chat"，对应下面 path_map 的 key


# ====== 5. 构建 Graph ======
graph_builder = StateGraph(ClassifierState)

# 添加节点
graph_builder.add_node("classifier", classifier_node)
graph_builder.add_node("weather", weather_handler)
graph_builder.add_node("chat", chat_handler)

# 固定边：START -> classifier
graph_builder.add_edge(START, "classifier")

# 条件边：classifier 之后，根据 route_by_intent 的返回值选择下一个节点
graph_builder.add_conditional_edges(
    "classifier",           # 起始节点
    route_by_intent,        # 路由函数
    {                       # path_map: 路由函数返回值 -> 目标节点名
        "weather": "weather",
        "chat": "chat",
    }
)

# 固定边：两个处理节点都指向 END
graph_builder.add_edge("weather", END)
graph_builder.add_edge("chat", END)

# 编译
graph = graph_builder.compile()


# ====== 6. 运行 ======
if __name__ == "__main__":
    test_inputs = [
        "北京今天天气怎么样？",
        "你好呀，最近在忙什么？",
        "明天会下雨吗？",
    ]

    for user_input in test_inputs:
        print(f"用户: {user_input}")
        print()
        result = graph.invoke({
            "user_input": user_input,
            "intent": "",
            "response": "",
        })
        print()
        print(f"回复: {result['response']}")
        print("-" * 50)
        print()
