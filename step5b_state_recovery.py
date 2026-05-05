"""
LangGraph Step 5b: Supervisor 状态跟踪与故障恢复
================================================
核心概念:
  - checkpointer: 每执行完一个节点，自动保存完整 State 快照
  - thread_id: 标识一个任务的执行线程，同一 thread_id 共享状态
  - get_state(): 查看当前 checkpoint 保存了什么
  - invoke(None): 从上次 checkpoint 断点继续执行

本示例演示:
  1. 逐步执行图，观察每一步 state 的变化
  2. 模拟 Supervisor crash，观察 checkpointer 保留了什么
  3. 从断点恢复执行，已完成的 Worker 不会重跑

和 Step 4 的关系:
  Step 4 用 checkpointer 保存对话历史（messages），实现多轮记忆
  这里用 checkpointer 保存调度进度（dispatch_history + worker_results），实现故障恢复
  底层机制完全相同：每个节点执行后自动 checkpoint
"""

import os
import operator
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
import httpx

# ====== 配置 ======
BASE_URL = "http://ada-cli-golang.ctripcorp.com/coding-plan/v1"
MODEL = "gpt-5.4"

http_client = httpx.Client(transport=httpx.HTTPTransport())
llm = ChatOpenAI(
    base_url=BASE_URL,
    model=MODEL,
    api_key=os.environ.get("OPENAI_API_KEY", "sk-not-used"),
    http_client=http_client,
)


# ====== 1. State 定义（与 step5 相同） ======
def merge_dicts(a: dict, b: dict) -> dict:
    merged = a.copy()
    merged.update(b)
    return merged


class SupervisorState(TypedDict):
    user_request: str
    dispatch_history: Annotated[list[str], operator.add]
    worker_results: Annotated[dict, merge_dicts]
    next_worker: str
    final_answer: str


# ====== 2. Mock 数据 ======
CITY_WEATHER = {"成都": "气温 22°C，阴天有小雨，建议带伞"}
CITY_ATTRACTIONS = {"成都": "大熊猫基地（半天）、宽窄巷子（2h）、锦里（2h）"}
CITY_FOOD = {"成都": "火锅（小龙坎）、担担面、串串香"}


# ====== 3. 节点定义 ======
# 用全局变量模拟"第 N 次调用时 crash"
supervisor_call_count = 0
CRASH_ON_CALL = None  # 设为数字时，在第 N 次调用 supervisor 时抛异常


def supervisor_node(state: SupervisorState) -> dict:
    global supervisor_call_count
    supervisor_call_count += 1

    # 模拟故障
    if CRASH_ON_CALL and supervisor_call_count == CRASH_ON_CALL:
        raise RuntimeError(
            f"模拟 Supervisor crash！(第 {supervisor_call_count} 次调用)"
        )

    done = state.get("dispatch_history", [])
    prompt = (
        f"旅行规划主管。用户请求: {state['user_request']}\n"
        f"可用助手: weather, attraction, food\n"
        f"已完成: {done if done else '无'}\n"
        f"只回复一个词: weather / attraction / food / FINISH"
    )
    response = llm.invoke(prompt)
    decision = response.content.strip().upper()

    if "WEATHER" in decision:
        next_worker = "weather"
    elif "ATTRACTION" in decision:
        next_worker = "attraction"
    elif "FOOD" in decision:
        next_worker = "food"
    else:
        next_worker = "FINISH"

    if next_worker != "FINISH" and next_worker in done:
        next_worker = "FINISH"

    print(f"  [Supervisor 第{supervisor_call_count}次] 已完成={done} → 决策={next_worker}")
    return {"next_worker": next_worker}


def weather_worker(state: SupervisorState) -> dict:
    result = CITY_WEATHER.get("成都", "天气晴好")
    print(f"  [weather_worker] → {result}")
    return {"worker_results": {"weather": result}, "dispatch_history": ["weather"]}


def attraction_worker(state: SupervisorState) -> dict:
    result = CITY_ATTRACTIONS.get("成都", "景点众多")
    print(f"  [attraction_worker] → {result}")
    return {"worker_results": {"attraction": result}, "dispatch_history": ["attraction"]}


def food_worker(state: SupervisorState) -> dict:
    result = CITY_FOOD.get("成都", "美食丰富")
    print(f"  [food_worker] → {result}")
    return {"worker_results": {"food": result}, "dispatch_history": ["food"]}


def synthesizer_node(state: SupervisorState) -> dict:
    results = state.get("worker_results", {})
    summary = " | ".join(results.values())
    print(f"  [Synthesizer] 汇总 {len(results)} 个结果")
    return {"final_answer": f"旅行规划: {summary}"}


def route(state: SupervisorState) -> str:
    return "synthesizer" if state["next_worker"] == "FINISH" else state["next_worker"]


# ====== 4. 构建 Graph ======
graph_builder = StateGraph(SupervisorState)
graph_builder.add_node("supervisor", supervisor_node)
graph_builder.add_node("weather", weather_worker)
graph_builder.add_node("attraction", attraction_worker)
graph_builder.add_node("food", food_worker)
graph_builder.add_node("synthesizer", synthesizer_node)
graph_builder.add_edge(START, "supervisor")
graph_builder.add_conditional_edges(
    "supervisor", route,
    {"weather": "weather", "attraction": "attraction",
     "food": "food", "synthesizer": "synthesizer"}
)
graph_builder.add_edge("weather", "supervisor")
graph_builder.add_edge("attraction", "supervisor")
graph_builder.add_edge("food", "supervisor")
graph_builder.add_edge("synthesizer", END)

# ====== 关键：编译时传入 checkpointer ======
# checkpointer 使每个节点执行后自动保存 state 快照
# 生产环境可替换为 SqliteSaver / PostgresSaver 实现持久化
checkpointer = MemorySaver()
graph = graph_builder.compile(checkpointer=checkpointer)


# ====== 5. 演示 ======
if __name__ == "__main__":
    initial_input = {
        "user_request": "成都旅游三天",
        "dispatch_history": [],
        "worker_results": {},
        "next_worker": "",
        "final_answer": "",
    }

    # ========================================
    # 演示 1: 逐步执行，观察 state 变化
    # ========================================
    print("=" * 60)
    print("演示 1: 逐步执行，观察每一步的 state 快照")
    print("=" * 60)

    # config 的核心是 thread_id —— 告诉 checkpointer "这次执行属于哪个任务"
    # 同一个 thread_id 的多次 invoke 共享状态（能恢复断点）
    # 不同 thread_id 的执行完全隔离（互不干扰）
    config1 = {"configurable": {"thread_id": "demo-stream"}}
    supervisor_call_count = 0
    CRASH_ON_CALL = None

    step = 0
    # graph.stream() 是 graph.invoke() 的"逐步版":
    #   invoke() — 一口气跑完，只返回最终 state
    #   stream() — 每执行完一个节点 yield 一次，可以观察中间状态
    # stream_mode="values" 表示每次 yield 完整的 state 字典（而不是增量 diff）
    for event in graph.stream(initial_input, config=config1, stream_mode="values"):
        step += 1
        print(f"\n  [快照 {step}]")
        print(f"    dispatch_history: {event.get('dispatch_history', [])}")
        print(f"    worker_results:   {list(event.get('worker_results', {}).keys())}")
        print(f"    next_worker:      {event.get('next_worker', '')}")
        has_answer = bool(event.get("final_answer", ""))
        print(f"    final_answer:     {'(已生成)' if has_answer else '(空)'}")

    print(f"\n  总共 {step} 个 state 快照，每个都被 checkpointer 保存")

    # ========================================
    # 演示 2: 模拟 crash + 恢复
    # ========================================
    print("\n")
    print("=" * 60)
    print("演示 2: 模拟 Supervisor crash 后从断点恢复")
    print("=" * 60)

    # 同一个 thread_id "demo-crash"，crash 后再次 invoke 能从断点恢复
    config2 = {"configurable": {"thread_id": "demo-crash"}}
    supervisor_call_count = 0
    CRASH_ON_CALL = 3  # 第 3 次调用 supervisor 时 crash

    # --- 第一次运行：会 crash ---
    print("\n--- 第一次运行（第 3 次调 supervisor 时会 crash）---")
    try:
        result = graph.invoke(initial_input, config=config2)
    except RuntimeError as e:
        print(f"\n  CRASH: {e}")

    # --- 查看 crash 时保存的 state ---
    print("\n--- Crash 后，checkpointer 里保存了什么？ ---")
    # 实现原理很简单——就是一个以 thread_id 为 key 的字典
    saved = graph.get_state(config2)
    print(f"  dispatch_history: {saved.values.get('dispatch_history', [])}")
    print(f"  worker_results:   {saved.values.get('worker_results', {})}")
    print(f"  next_worker:      {saved.values.get('next_worker', '')}")
    print(f"  下一步应执行:      {saved.next}")
    print()
    print("  结论: 前 2 个 Worker 的结果完好保存，不会丢失！")

    # --- 第二次运行：从断点恢复 ---
    print("\n--- 重启后：从断点恢复 ---")
    supervisor_call_count = 0
    CRASH_ON_CALL = None  # 不再 crash

    # invoke(None) = 不给新输入，从 config2 对应的 thread_id 的上次 checkpoint 继续执行
    # checkpointer 根据 thread_id 找到之前保存的 state，从 saved.next 指示的节点继续
    result = graph.invoke(None, config=config2)
    print(f"\n  最终结果: {result['final_answer']}")
    print(f"  完整调度: {result['dispatch_history']}")
    print()
    print("  结论: 重启后从断点继续，已完成的 Worker 没有重跑！")

    # ========================================
    # 演示 3: 多个 thread 互不干扰
    # ========================================
    print("\n")
    print("=" * 60)
    print("演示 3: 不同 thread_id 跟踪各自独立的进度")
    print("=" * 60)

    # 查看两个 thread 的状态
    state1 = graph.get_state(config1)
    state2 = graph.get_state(config2)

    print(f"\n  thread 'demo-stream':")
    print(f"    dispatch_history: {state1.values.get('dispatch_history', [])}")
    print(f"    final_answer:     {state1.values.get('final_answer', '')[:50]}")

    print(f"\n  thread 'demo-crash':")
    print(f"    dispatch_history: {state2.values.get('dispatch_history', [])}")
    print(f"    final_answer:     {state2.values.get('final_answer', '')[:50]}")

    print("\n  结论: 不同 thread_id 的状态完全隔离，互不影响")

    # ========================================
    # 补充说明
    # ========================================
    print("\n")
    print("=" * 60)
    print("关键 API 总结")
    print("=" * 60)
    print("""
  # 编译时挂载 checkpointer（选一个）
  from langgraph.checkpoint.memory import MemorySaver     # 内存，开发用
  # from langgraph.checkpoint.sqlite import SqliteSaver   # SQLite，单机持久化
  # from langgraph.checkpoint.postgres import PostgresSaver # PG，分布式

  graph = graph_builder.compile(checkpointer=checkpointer)

  # 执行时指定 thread_id
  config = {"configurable": {"thread_id": "unique-task-id"}}
  graph.invoke(input, config=config)

  # 查看当前进度（不执行）
  state = graph.get_state(config)
  state.values   # 完整 state 数据
  state.next     # 下一步该执行哪个节点

  # 从断点恢复（传 None）
  graph.invoke(None, config=config)
""")
