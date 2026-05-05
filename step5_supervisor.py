"""
LangGraph Step 5: Supervisor 多 Agent 协调
==========================================
核心概念:
  - Supervisor 模式: 一个"主管"节点用 LLM 进行任务拆解、意图分发和结果汇总
  - 多 Worker Agent: 各自负责不同领域的专业任务（天气/景点/美食）
  - 循环调度: Supervisor 反复决策"下一步交给谁"，直到所有子任务完成
  - 结果汇总: Synthesizer 将各 Worker 结果整合为连贯的最终回复

Supervisor 的三大关键能力:
  1. 任务拆解 (Planning)     — 分析用户请求，识别需要调用哪些 Worker
  2. 意图分发 (Dispatching)  — 每轮选择一个 Worker，按需传递上下文
  3. 完成判断 (Termination)  — 判断何时所有信息已收集完毕，发出 FINISH

流程:
  [START] --> supervisor --"weather"------> weather_worker ------+
                 ^        |--"attraction"--> attraction_worker ---+--> supervisor
                 |        |--"food"---------> food_worker --------+     (循环)
                 |                                                |
                 +------------------------------------------------+
                          |--"FINISH"-------> synthesizer ---------> [END]

和 Step 2 的区别:
  Step 2 是静态条件分支：classifier 判断一次意图，走一条路就结束
  这里是动态循环调度：Supervisor 反复判断还需要做什么，可能调度多个 Worker

和 Step 3 的区别:
  Step 3 的循环是 agent ↔ tools，LLM 直接调用工具
  这里的循环是 supervisor ↔ workers，Supervisor 调度的是独立的 Agent 节点
  每个 Worker 可以有自己的专业逻辑，甚至嵌套自己的子图
"""

import os
import operator
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
import httpx

# ====== 配置 ======
BASE_URL = "http://ada-cli-golang.ctripcorp.com/coding-plan/v1"
MODEL = "gpt-5.4"


# ====== 1. 定义 State ======
# Supervisor 模式需要额外的字段来跟踪调度状态
def merge_dicts(existing: dict, new: dict) -> dict:
    """自定义 reducer: 合并字典而不是覆盖。
    普通 TypedDict 字段赋值是"覆盖"语义，但 worker_results 需要"累积"——
    每个 Worker 只写自己的 key，通过 merge 保留其他 Worker 的结果。
    """
    merged = existing.copy()
    merged.update(new)
    return merged


class SupervisorState(TypedDict):
    user_request: str                                       # 用户原始请求
    # Annotated[list, operator.add] — 追加语义:
    #   Worker 返回 {"dispatch_history": ["weather"]}
    #   不会覆盖列表，而是 append 到已有列表
    dispatch_history: Annotated[list[str], operator.add]    # 已调度的 Worker
    # Annotated[dict, merge_dicts] — 合并语义:
    #   Worker 返回 {"worker_results": {"weather": "..."}}
    #   不会覆盖整个 dict，而是 merge 进已有 dict
    worker_results: Annotated[dict, merge_dicts]            # Worker 名 → 结果
    next_worker: str                                        # Supervisor 的路由决策
    final_answer: str                                       # 最终汇总回复


# ====== 2. Mock 数据（模拟各领域知识库） ======
CITY_WEATHER = {
    "北京": "气温 25°C，晴朗，空气质量良好，适合户外活动",
    "上海": "气温 28°C，多云转阴，湿度较大，午后可能有阵雨",
    "成都": "气温 22°C，阴天，空气湿润，建议带一把伞",
    "西安": "气温 30°C，晴，紫外线强，外出注意防晒",
    "杭州": "气温 26°C，晴转多云，体感舒适，适合出行",
}

CITY_ATTRACTIONS = {
    "北京": "故宫（半天）、长城（一天）、颐和园（半天）、南锣鼓巷（2h）、天坛（半天）",
    "上海": "外滩（2h）、豫园（半天）、东方明珠（2h）、田子坊（2h）、迪士尼（一天）",
    "成都": "大熊猫基地（半天）、宽窄巷子（2h）、锦里（2h）、都江堰（一天）、青城山（一天）",
    "西安": "兵马俑（半天）、大雁塔（2h）、回民街（2h）、华清池（半天）、古城墙骑行（2h）",
    "杭州": "西湖（半天）、灵隐寺（半天）、宋城（半天）、千岛湖（一天）、河坊街（2h）",
}

CITY_FOOD = {
    "北京": "烤鸭（推荐大董/四季民福）、炸酱面、卤煮火烧、豆汁焦圈、涮羊肉",
    "上海": "小笼包（南翔馒头店）、生煎（小杨生煎）、本帮红烧肉、蟹粉豆腐、排骨年糕",
    "成都": "火锅（小龙坎/蜀大侠）、担担面、麻婆豆腐、钟水饺、串串香",
    "西安": "肉夹馍、羊肉泡馍、凉皮、biangbiang面、甑糕",
    "杭州": "西湖醋鱼、东坡肉、龙井虾仁、叫化鸡、片儿川",
}


# ====== 3. 初始化 LLM ======
# 使用自定义 http_client 解决 httpx 默认传输与内部网关的兼容问题
http_client = httpx.Client(transport=httpx.HTTPTransport())
llm = ChatOpenAI(
    base_url=BASE_URL,
    model=MODEL,
    api_key=os.environ.get("OPENAI_API_KEY", "sk-not-used"),
    http_client=http_client,
)


# ====== 4. 辅助函数 ======
def extract_city(request: str) -> str:
    """从用户请求中提取城市名（简单匹配）"""
    for city in CITY_WEATHER:
        if city in request:
            return city
    return "北京"


# ====== 5. Supervisor 节点 — 核心调度逻辑 ======
def supervisor_node(state: SupervisorState) -> dict:
    """
    Supervisor 的核心职责：
    1. 审视用户请求 + 已完成的工作
    2. 用 LLM 决策下一步交给哪个 Worker
    3. 所有必要信息收集完毕后返回 FINISH

    这就是 Supervisor 作为"中央协调者"的体现：
    - 它不做具体工作（不查天气、不推荐景点）
    - 它只做决策：谁来做、做什么、够不够
    """
    user_request = state["user_request"]
    done = state.get("dispatch_history", [])
    results = state.get("worker_results", {})

    print(f"\n{'='*60}")
    print(f"[Supervisor] 正在分析和决策...")
    print(f"  用户请求: {user_request}")
    print(f"  已调度:   {done if done else '(尚无)'}")
    print(f"  已收集:   {list(results.keys()) if results else '(尚无)'}")

    # ---- 关键能力 1: 任务拆解 + 意图分发 ----
    # Supervisor 用 LLM 来判断：用户到底需要哪些信息？
    # 已经收集了哪些？还缺什么？
    prompt = f"""你是一个旅行规划助理的主管(Supervisor)。
你的职责是分析用户请求，决定接下来应该调用哪个专业助手。

用户请求: {user_request}

可用的专业助手（每个只能调用一次）:
- weather: 查询目的地天气和穿衣建议
- attraction: 推荐当地景点和游玩路线
- food: 推荐当地特色美食和餐厅

已经完成的助手: {done if done else '尚无'}

请决定下一步:
- 如果用户请求还需要某个未调用的助手，回复该助手名称
- 如果用户需要的信息已经全部收集完毕，回复 FINISH
- 只回复一个词: weather / attraction / food / FINISH"""

    response = llm.invoke(prompt)
    decision = response.content.strip().upper()

    # 规范化 LLM 的返回值
    if "WEATHER" in decision:
        next_worker = "weather"
    elif "ATTRACTION" in decision:
        next_worker = "attraction"
    elif "FOOD" in decision:
        next_worker = "food"
    else:
        next_worker = "FINISH"

    # ---- 安全检查：防止重复调度 ----
    # LLM 有时会无视"已完成"列表，这里做兜底
    if next_worker != "FINISH" and next_worker in done:
        print(f"  [安全检查] {next_worker} 已调度过，强制 FINISH")
        next_worker = "FINISH"

    print(f"  >>> 决策: {next_worker}")
    print(f"{'='*60}")

    return {"next_worker": next_worker}


# ====== 6. Worker 节点 ======
# 每个 Worker 是一个独立的专业 Agent
# 在真实系统中，Worker 可以有自己的工具、子图甚至独立的 LLM
# 这里用 Mock 数据模拟，重点展示 Supervisor 的调度逻辑

def weather_worker(state: SupervisorState) -> dict:
    """天气查询 Worker — 专注于天气领域"""
    city = extract_city(state["user_request"])
    weather = CITY_WEATHER.get(city, "气温适中，天气晴好")
    result = f"【{city}天气】{weather}"

    print(f"  [weather_worker] 执行天气查询 → {result}")

    # 返回两个字段:
    # - worker_results: 通过 merge_dicts reducer 累积
    # - dispatch_history: 通过 operator.add 追加
    return {
        "worker_results": {"weather": result},
        "dispatch_history": ["weather"],
    }


def attraction_worker(state: SupervisorState) -> dict:
    """景点推荐 Worker — 专注于旅游景点领域"""
    city = extract_city(state["user_request"])
    attractions = CITY_ATTRACTIONS.get(city, "当地有很多值得游览的景点")
    result = f"【{city}景点推荐】{attractions}"

    print(f"  [attraction_worker] 执行景点查询 → {result}")

    return {
        "worker_results": {"attraction": result},
        "dispatch_history": ["attraction"],
    }


def food_worker(state: SupervisorState) -> dict:
    """美食推荐 Worker — 专注于美食领域"""
    city = extract_city(state["user_request"])
    food = CITY_FOOD.get(city, "当地有很多特色美食值得品尝")
    result = f"【{city}必吃美食】{food}"

    print(f"  [food_worker] 执行美食查询 → {result}")

    return {
        "worker_results": {"food": result},
        "dispatch_history": ["food"],
    }


# ====== 7. Synthesizer 节点 — 结果汇总 ======
def synthesizer_node(state: SupervisorState) -> dict:
    """
    关键能力 3: 结果汇总
    将多个 Worker 各自独立产出的结果整合为一份连贯的最终回复。
    这也是用 LLM 完成的——因为"汇总"不是简单拼接，而是需要理解和组织。
    """
    results = state.get("worker_results", {})
    user_request = state["user_request"]
    dispatched = state.get("dispatch_history", [])

    print(f"\n[Synthesizer] 汇总 {len(results)} 个 Worker 的结果...")

    results_text = "\n".join(f"- {v}" for v in results.values())

    prompt = f"""请根据以下收集到的信息，为用户生成一份简洁友好的回复。

用户请求: {user_request}

收集到的信息:
{results_text}

要求:
- 用自然流畅的语气组织信息
- 信息之间要有逻辑衔接，不要简单罗列
- 如果是完整旅行规划，可以按天/按主题组织
- 简洁明了，不要啰嗦"""

    response = llm.invoke(prompt)

    print(f"[Synthesizer] 汇总完成 ✓")

    return {"final_answer": response.content}


# ====== 8. 路由函数 ======
def route_from_supervisor(state: SupervisorState) -> str:
    """
    根据 Supervisor 的决策，路由到对应 Worker 或 Synthesizer。
    这是 add_conditional_edges 的路由函数。
    """
    next_worker = state["next_worker"]
    if next_worker == "FINISH":
        return "synthesizer"  # 所有子任务完成 → 汇总
    return next_worker        # 继续调度 Worker


# ====== 9. 构建 Graph ======
graph_builder = StateGraph(SupervisorState)

# 注册所有节点
graph_builder.add_node("supervisor", supervisor_node)
graph_builder.add_node("weather", weather_worker)
graph_builder.add_node("attraction", attraction_worker)
graph_builder.add_node("food", food_worker)
graph_builder.add_node("synthesizer", synthesizer_node)

# 入口: START → Supervisor
graph_builder.add_edge(START, "supervisor")

# Supervisor 的条件路由 — 核心调度机制
# Supervisor 每次决策后，图根据 next_worker 的值走不同的边
graph_builder.add_conditional_edges(
    "supervisor",               # 起始节点
    route_from_supervisor,      # 路由函数
    {                           # path_map: 路由函数返回值 → 目标节点
        "weather": "weather",
        "attraction": "attraction",
        "food": "food",
        "synthesizer": "synthesizer",
    }
)

# 所有 Worker 完成后回到 Supervisor（形成循环）
# 这是 Supervisor 模式的关键: Worker → Supervisor → 再决策
graph_builder.add_edge("weather", "supervisor")
graph_builder.add_edge("attraction", "supervisor")
graph_builder.add_edge("food", "supervisor")

# 汇总完毕 → 图结束
graph_builder.add_edge("synthesizer", END)

# 编译（设置 recursion_limit 防止无限循环）
graph = graph_builder.compile()


# ====== 10. 运行 ======
if __name__ == "__main__":
    print("=" * 60)
    print("LangGraph Step 5: Supervisor 多 Agent 协调")
    print("=" * 60)

    test_requests = [
        # 例 1: 完整旅行规划 — Supervisor 应调度全部 3 个 Worker
        "我打算去成都旅游三天，帮我规划一下",

        # 例 2: 只问天气 — Supervisor 应只调度 weather Worker
        "西安这几天天气怎么样？适合出行吗？",

        # 例 3: 两个领域 — Supervisor 应调度 attraction + food
        "杭州有什么好玩的好吃的？",
    ]

    for i, request in enumerate(test_requests, 1):
        print(f"\n{'#'*60}")
        print(f"测试 {i}: {request}")
        print(f"{'#'*60}")

        result = graph.invoke(
            {
                "user_request": request,
                "dispatch_history": [],
                "worker_results": {},
                "next_worker": "",
                "final_answer": "",
            },
            {"recursion_limit": 20},  # 安全上限，防止 Supervisor 死循环
        )

        print(f"\n{'─'*60}")
        print(f"最终回复:")
        print(f"{'─'*60}")
        print(result["final_answer"])
        print(f"\n调度记录: {result['dispatch_history']}")
        print(f"共调度 {len(result['dispatch_history'])} 个 Worker")
        print(f"{'#'*60}\n")
