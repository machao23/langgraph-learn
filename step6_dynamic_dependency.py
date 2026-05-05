"""
LangGraph Step 6: LLM 动态判断工具依赖关系
==========================================
核心概念:
  LLM 自动分析用户请求中的隐含依赖关系，决定工具调用顺序。
  开发者不需要硬编码依赖关系，LLM 根据语义理解自行判断：
    - 哪些工具可以并行调用（无依赖）
    - 哪些工具必须串行调用（有数据依赖）
    - 调用顺序是什么

场景: 航空公司客服助手
  用户问: "帮我查南航从北京到广州的行李政策，如果不带行李能省多少钱？"
  LLM 需要:
    1. 先调用 query_baggage_policy 获取行李政策
    2. 拿到政策后，调用 calculate_ticket_price 对比含行李/不含行李的价格
    3. 最后综合回答

  对比无依赖的情况:
    "帮我查南航和国航从北京到广州的行李政策"
    → LLM 可能一次性并行调用两次 query_baggage_policy

关键观察点:
  - 同样的工具集，LLM 会根据问题语义动态决定串行还是并行
  - 打印每轮 tool_calls 可以清楚看到 LLM 的决策过程
"""

import os
from typing import Annotated
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# ====== 配置 ======
BASE_URL = "http://ada-cli-golang.ctripcorp.com/coding-plan/v1"
MODEL = "gpt-5.4"

# ====== 1. 模拟数据 ======
BAGGAGE_POLICIES = {
    "南航": {
        "免费行李额": "经济舱23kg×1件",
        "超重费用": "200元/kg",
        "无行李折扣": "可选无托运行李票，票价减150元",
        "随身行李": "7kg以内免费",
    },
    "国航": {
        "免费行李额": "经济舱23kg×1件",
        "超重费用": "250元/kg",
        "无行李折扣": "暂不支持无行李优惠",
        "随身行李": "5kg以内免费",
    },
    "东航": {
        "免费行李额": "经济舱20kg×1件",
        "超重费用": "180元/kg",
        "无行李折扣": "可选轻享票，票价减100元",
        "随身行李": "7kg以内免费",
    },
}

FLIGHT_PRICES = {
    ("南航", "北京", "广州"): {"标准票": 1580, "无行李票": 1430},
    ("南航", "上海", "广州"): {"标准票": 1200, "无行李票": 1050},
    ("国航", "北京", "广州"): {"标准票": 1650, "无行李票": 1650},  # 国航不支持
    ("国航", "北京", "上海"): {"标准票": 1100, "无行李票": 1100},
    ("东航", "北京", "上海"): {"标准票": 980, "无行李票": 880},
    ("东航", "上海", "广州"): {"标准票": 1150, "无行李票": 1050},
}

SEAT_INFO = {
    ("南航", "北京", "广州"): {"剩余座位": 23, "舱位": "经济舱Y/B/M"},
    ("国航", "北京", "广州"): {"剩余座位": 8, "舱位": "经济舱Y/B"},
    ("东航", "北京", "上海"): {"剩余座位": 45, "舱位": "经济舱Y/B/M/H"},
}


# ====== 2. 定义工具 ======
@tool
def query_baggage_policy(airline: str) -> str:
    """查询指定航空公司的行李政策。
    参数:
      airline: 航空公司名称，如"南航"、"国航"、"东航"
    返回行李额度、超重费、无行李折扣等信息。
    """
    policy = BAGGAGE_POLICIES.get(airline)
    if not policy:
        return f"未找到 {airline} 的行李政策信息"
    lines = [f"【{airline} 行李政策】"]
    for key, value in policy.items():
        lines.append(f"  - {key}: {value}")
    return "\n".join(lines)


@tool
def calculate_ticket_price(airline: str, departure: str, destination: str) -> str:
    """查询并计算航班票价，包括标准票和无行李票的价格对比。
    参数:
      airline: 航空公司名称
      departure: 出发城市
      destination: 目的地城市
    返回标准票价、无行李票价及差额。
    """
    key = (airline, departure, destination)
    prices = FLIGHT_PRICES.get(key)
    if not prices:
        return f"未找到 {airline} 从{departure}到{destination}的航班价格"
    diff = prices["标准票"] - prices["无行李票"]
    result = f"【{airline} {departure}→{destination} 票价】\n"
    result += f"  - 标准票（含行李）: ¥{prices['标准票']}\n"
    result += f"  - 无行李票: ¥{prices['无行李票']}\n"
    if diff > 0:
        result += f"  - 不带行李可省: ¥{diff}"
    else:
        result += f"  - 该航司暂不支持无行李优惠票"
    return result


@tool
def query_seat_availability(airline: str, departure: str, destination: str) -> str:
    """查询航班的剩余座位情况。
    参数:
      airline: 航空公司名称
      departure: 出发城市
      destination: 目的地城市
    返回剩余座位数和可用舱位。
    """
    key = (airline, departure, destination)
    info = SEAT_INFO.get(key)
    if not info:
        return f"未找到 {airline} 从{departure}到{destination}的座位信息"
    return f"【{airline} {departure}→{destination} 座位】剩余{info['剩余座位']}个, 舱位: {info['舱位']}"


tools = [query_baggage_policy, calculate_ticket_price, query_seat_availability]

# ====== 3. 初始化 LLM ======
llm = ChatOpenAI(
    base_url=BASE_URL,
    model=MODEL,
    api_key=os.environ.get("OPENAI_API_KEY", "not-set"),
)
llm_with_tools = llm.bind_tools(tools)


# ====== 4. 定义 State ======
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ====== 5. Agent 节点（带详细日志） ======
call_count = 0


def agent_node(state: AgentState) -> dict:
    global call_count
    call_count += 1
    print(f"\n{'='*60}")
    print(f"🔄 [Agent 第{call_count}轮]")
    print(f"{'='*60}")

    response = llm_with_tools.invoke(state["messages"])

    # 打印 LLM 的决策
    if response.tool_calls:
        print(f"  📋 LLM 决定调用 {len(response.tool_calls)} 个工具:")
        for tc in response.tool_calls:
            print(f"     → {tc['name']}({tc['args']})")
        print(f"  💡 判断逻辑: ", end="")
        if len(response.tool_calls) > 1:
            print("并行调用（LLM 判断这些工具之间无依赖）")
        else:
            print("单次调用（可能是串行链的一环）")
    else:
        print(f"  ✅ LLM 不再调用工具，生成最终回复")

    return {"messages": [response]}


# ====== 6. 构建 Graph ======
graph_builder = StateGraph(AgentState)
graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", ToolNode(tools))
graph_builder.add_edge(START, "agent")
graph_builder.add_conditional_edges("agent", tools_condition)
graph_builder.add_edge("tools", "agent")
graph = graph_builder.compile()


# ====== 7. 运行测试 ======
if __name__ == "__main__":
    print("=" * 60)
    print("LangGraph Step 6: LLM 动态判断工具依赖关系")
    print("=" * 60)

    test_cases = [
        {
            "question": "帮我查南航从北京到广州的行李政策，如果不带行李能省多少钱？",
            "expected": "串行: 先查政策 → 再查价格（第二步依赖第一步确认该航司支持无行李优惠）",
        },
        {
            "question": "帮我同时查一下南航和东航的行李政策",
            "expected": "并行: 两次 query_baggage_policy 无依赖，可能一次性调用",
        },
        {
            "question": "我想从北京去广州，帮我看看南航有没有座位，顺便查一下行李政策，如果不带行李买票多少钱？",
            "expected": "混合: 座位+政策可并行 → 价格查询依赖前两者确认信息",
        },
    ]

    for i, case in enumerate(test_cases, 1):
        call_count = 0
        print(f"\n{'#'*60}")
        print(f"# 测试 {i}: {case['question']}")
        print(f"# 预期依赖模式: {case['expected']}")
        print(f"{'#'*60}")

        result = graph.invoke({"messages": [HumanMessage(content=case["question"])]})
        final_message = result["messages"][-1]

        print(f"\n{'─'*60}")
        print(f"📝 最终回复:\n{final_message.content}")
        print(f"\n📊 统计: 共 {len(result['messages'])} 条消息, Agent 被调用 {call_count} 次")
        print(f"   (Agent调用次数 = 工具调用轮次 + 1次最终回复)")
        print(f"{'─'*60}")
