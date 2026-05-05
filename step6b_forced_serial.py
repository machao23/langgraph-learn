"""
LangGraph Step 6b: 数据依赖 vs 逻辑依赖对比
============================================
核心观点:
  LLM 是否串行调用工具，取决于"数据依赖"而非"逻辑依赖":
    - 数据依赖: 工具 B 的参数必须从工具 A 的输出中获取 → 必须串行
    - 逻辑依赖: 根据 A 的结果决定"要不要"调 B → LLM 可能并行（更高效）

本 Demo 对比两种工具设计:
  场景 A: calculate_price 参数中包含 discount_code（必须从 baggage_policy 获取）
    → LLM 被迫先查政策拿到 discount_code，再传给价格计算
    → 真正的串行

  场景 B: calculate_price 只需 airline/departure/destination（用户问题中都有）
    → LLM 可以并行调两个工具
    → 这就是 step6 中观察到的行为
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


# ====== 场景 A: 强制数据依赖 ======
# 设计思路: 让第二个工具的参数必须来自第一个工具的输出

BAGGAGE_POLICIES_A = {
    "南航": {
        "免费行李额": "经济舱23kg×1件",
        "无行李折扣码": "CZ-NOBAG-150",  # 这个 code 必须传给下一个工具
        "折扣描述": "使用折扣码可减150元",
    },
    "东航": {
        "免费行李额": "经济舱20kg×1件",
        "无行李折扣码": "MU-LITE-100",
        "折扣描述": "使用折扣码可减100元",
    },
    "国航": {
        "免费行李额": "经济舱23kg×1件",
        "无行李折扣码": "无",
        "折扣描述": "暂不支持无行李优惠",
    },
}


@tool
def query_baggage_policy_a(airline: str) -> str:
    """查询航空公司行李政策，返回行李额度和无行李折扣码。
    参数:
      airline: 航空公司名称，如"南航"、"国航"、"东航"
    注意: 如果需要计算无行李票价，必须先调用此工具获取折扣码，
    然后将折扣码传给 calculate_discounted_price 工具。
    """
    policy = BAGGAGE_POLICIES_A.get(airline)
    if not policy:
        return f"未找到 {airline} 的行李政策"
    return (
        f"【{airline} 行李政策】\n"
        f"  免费行李额: {policy['免费行李额']}\n"
        f"  无行李折扣码: {policy['无行李折扣码']}\n"
        f"  折扣说明: {policy['折扣描述']}"
    )


@tool
def calculate_discounted_price(
    airline: str, departure: str, destination: str, discount_code: str
) -> str:
    """根据折扣码计算无行李票价。
    参数:
      airline: 航空公司名称
      departure: 出发城市
      destination: 目的地城市
      discount_code: 从行李政策查询中获得的折扣码（如 CZ-NOBAG-150）
    注意: discount_code 必须从 query_baggage_policy_a 的返回结果中获取，不能自行编造。
    """
    # 解析折扣码中的折扣金额
    base_prices = {
        ("南航", "北京", "广州"): 1580,
        ("南航", "上海", "广州"): 1200,
        ("东航", "北京", "上海"): 980,
        ("东航", "上海", "广州"): 1150,
    }

    key = (airline, departure, destination)
    base = base_prices.get(key)
    if not base:
        return f"未找到 {airline} {departure}→{destination} 的航班"

    if discount_code == "无":
        return f"{airline} 暂不支持无行李优惠，标准票价 ¥{base}"

    # 从 code 解析金额 (如 CZ-NOBAG-150 → 150)
    try:
        discount = int(discount_code.split("-")[-1])
    except (ValueError, IndexError):
        return f"无效的折扣码: {discount_code}"

    discounted = base - discount
    return (
        f"【{airline} {departure}→{destination}】\n"
        f"  标准票价: ¥{base}\n"
        f"  折扣码 {discount_code} 生效: -¥{discount}\n"
        f"  无行李票价: ¥{discounted}\n"
        f"  节省: ¥{discount}"
    )


tools_a = [query_baggage_policy_a, calculate_discounted_price]


# ====== 场景 B: 无数据依赖（和 step6 一样） ======
@tool
def query_baggage_policy_b(airline: str) -> str:
    """查询航空公司行李政策。
    参数:
      airline: 航空公司名称
    """
    policies = {
        "南航": "免费行李额: 经济舱23kg×1件, 支持无行李优惠减150元",
        "东航": "免费行李额: 经济舱20kg×1件, 支持轻享票减100元",
    }
    return policies.get(airline, f"未找到 {airline} 的行李政策")


@tool
def calculate_ticket_price_b(airline: str, departure: str, destination: str) -> str:
    """查询航班票价，自动对比含行李和无行李的价格。
    参数:
      airline: 航空公司名称
      departure: 出发城市
      destination: 目的地城市
    """
    prices = {
        ("南航", "北京", "广州"): (1580, 1430),
        ("东航", "北京", "上海"): (980, 880),
    }
    key = (airline, departure, destination)
    p = prices.get(key)
    if not p:
        return f"未找到 {airline} {departure}→{destination} 的航班"
    return f"{airline} {departure}→{destination}: 标准票¥{p[0]}, 无行李票¥{p[1]}, 省¥{p[0]-p[1]}"


tools_b = [query_baggage_policy_b, calculate_ticket_price_b]


# ====== 构建两个 Graph ======
def build_graph(tools_list, label: str):
    llm = ChatOpenAI(
        base_url=BASE_URL,
        model=MODEL,
        api_key=os.environ.get("OPENAI_API_KEY", "not-set"),
    )
    llm_with_tools = llm.bind_tools(tools_list)

    class State(TypedDict):
        messages: Annotated[list, add_messages]

    call_count = {"n": 0}

    def agent_node(state: State) -> dict:
        call_count["n"] += 1
        n = call_count["n"]
        response = llm_with_tools.invoke(state["messages"])

        if response.tool_calls:
            tool_names = [tc["name"] for tc in response.tool_calls]
            print(f"  第{n}轮 → 调用: {tool_names}")
            for tc in response.tool_calls:
                print(f"         参数: {tc['args']}")
        else:
            print(f"  第{n}轮 → 生成最终回复")

        return {"messages": [response]}

    builder = StateGraph(State)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools_list))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    return builder.compile(), call_count


# ====== 运行对比 ======
if __name__ == "__main__":
    question = "帮我查南航从北京到广州的行李政策，如果不带行李能省多少钱？"

    print("=" * 60)
    print("对比实验: 同一个问题，不同的工具参数设计")
    print(f"问题: {question}")
    print("=" * 60)

    # 场景 A: 有数据依赖
    print(f"\n{'─'*60}")
    print("【场景 A】calculate_discounted_price 需要 discount_code 参数")
    print("         → discount_code 只能从 query_baggage_policy_a 获取")
    print("         → LLM 被迫串行")
    print(f"{'─'*60}")

    graph_a, count_a = build_graph(tools_a, "A")
    result_a = graph_a.invoke({"messages": [HumanMessage(content=question)]})
    print(f"\n  结果: Agent 调用 {count_a['n']} 轮")
    print(f"  回复: {result_a['messages'][-1].content[:100]}...")

    # 场景 B: 无数据依赖
    print(f"\n{'─'*60}")
    print("【场景 B】calculate_ticket_price_b 只需 airline/departure/destination")
    print("         → 所有参数从用户问题中即可获取")
    print("         → LLM 可以并行")
    print(f"{'─'*60}")

    graph_b, count_b = build_graph(tools_b, "B")
    result_b = graph_b.invoke({"messages": [HumanMessage(content=question)]})
    print(f"\n  结果: Agent 调用 {count_b['n']} 轮")
    print(f"  回复: {result_b['messages'][-1].content[:100]}...")

    # 总结
    print(f"\n{'='*60}")
    print("结论:")
    print("  场景 A: LLM 被迫串行（3轮: 查政策 → 带折扣码查价格 → 回复）")
    print("  场景 B: LLM 选择并行（2轮: 同时查政策+价格 → 回复）")
    print()
    print("  LLM 的判断依据是工具的参数签名:")
    print("    - 如果所有参数用户已给出 → 可以并行")
    print("    - 如果某个参数必须从另一工具获取 → 只能串行")
    print("=" * 60)
