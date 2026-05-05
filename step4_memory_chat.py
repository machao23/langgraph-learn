"""
LangGraph Step 4: 多轮对话 + Memory
===================================
核心概念:
  - MemorySaver: 内存 checkpointer，在每次 invoke 后保存图的完整状态
  - thread_id: 对话线程标识，同一个 thread_id 共享上下文
  - config: invoke 时传入 {"configurable": {"thread_id": "xxx"}}

和 Step 3 的区别:
  Step 3 每次 invoke 都是独立的，没有上下文记忆
  这里通过 checkpointer 保存 messages 历史，实现连续对话

流程: 和 Step 3 相同的 Agent 循环，但 messages 会跨 invoke 保留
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
from langgraph.checkpoint.memory import MemorySaver  # 内存 checkpointer

# ====== 配置 ======
BASE_URL = "http://ada-cli-golang.ctripcorp.com/coding-plan/v1"
MODEL = "gpt-5.4"

# ====== 1. 工具定义（复用 Step 3） ======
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

# ====== 2. LLM ======
llm = ChatOpenAI(
    base_url=BASE_URL,
    model=MODEL,
    api_key=os.environ.get("OPENAI_API_KEY", "not-set"),
)
llm_with_tools = llm.bind_tools(tools)


# ====== 3. State ======
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ====== 4. Agent 节点 ======
def agent_node(state: AgentState) -> dict:
    """调用 LLM"""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


# ====== 5. 构建 Graph（和 Step 3 结构相同） ======
graph_builder = StateGraph(AgentState)
graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", ToolNode(tools))
graph_builder.add_edge(START, "agent")
graph_builder.add_conditional_edges("agent", tools_condition)
graph_builder.add_edge("tools", "agent")

# ====== 关键区别：编译时传入 checkpointer ======
# MemorySaver 在内存中保存每次 invoke 后的完整 State
# 下次 invoke 同一个 thread_id 时，会从上次保存的 State 继续
memory = MemorySaver()
graph = graph_builder.compile(checkpointer=memory)


# ====== 6. 交互式运行 ======
if __name__ == "__main__":
    # 先用预设对话演示多轮上下文
    print("--- 演示：多轮上下文保持 ---")
    print()

    # 同一个 thread_id 的对话共享上下文
    config = {"configurable": {"thread_id": "demo-thread-1"}}

    demo_questions = [
        "北京天气怎么样？",
        "那上海呢？",         # "那"指代天气查询——需要上下文才能理解
        "哪个城市更热？",     # 需要记住前两次查询结果
    ]

    for question in demo_questions:
        print(f"用户: {question}")
        # invoke 时传入 config，包含 thread_id
        result = graph.invoke(
            {"messages": [HumanMessage(content=question)]},
            config=config,  # 同一个 thread_id，共享上下文
        )
        print(f"助手: {result['messages'][-1].content}")
        print()

    # 演示不同 thread_id 互不干扰
    print("--- 演示：不同 thread_id 互不干扰 ---")
    print()

    config2 = {"configurable": {"thread_id": "demo-thread-2"}}
    result = graph.invoke(
        {"messages": [HumanMessage(content="哪个城市更热？")]},
        config=config2,  # 新的 thread_id，没有上下文
    )
    print(f"用户 (thread-2): 哪个城市更热？")
    print(f"助手 (thread-2): {result['messages'][-1].content}")
    print("(注意：新线程没有上下文，助手不知道在比较哪些城市)")
    print()

    # 交互模式
    print("=" * 50)
    print("进入交互模式（输入 quit 退出，输入 new 开启新对话）")
    print("=" * 50)
    print()

    thread_id = "interactive-1"
    thread_count = 1

    while True:
        try:
            user_input = input("你: ").strip()
            if not user_input:
                continue
            if user_input.lower() == "quit":
                break
            if user_input.lower() == "new":
                thread_count += 1
                thread_id = f"interactive-{thread_count}"
                print(f"(已开启新对话，thread_id={thread_id})")
                continue

            config = {"configurable": {"thread_id": thread_id}}
            result = graph.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
            )
            print(f"助手: {result['messages'][-1].content}")
            print()
        except KeyboardInterrupt:
            break

    print("\n再见！")
