"""
LangGraph Step 1: 最简 Graph
============================
核心概念:
  - TypedDict 定义 State（图中所有节点共享的数据结构）
  - StateGraph 创建图
  - add_node 添加节点（节点 = Python 函数，接收 State，返回 State 更新字典）
  - add_edge 添加边（固定顺序执行）
  - compile() 编译图为可执行对象
  - invoke() 运行图

流程:
  [START] --> greeting_node --> farewell_node --> [END]
"""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END


# ====== 1. 定义 State ======
# State 是一个 TypedDict，图中所有节点共享这个数据结构
# 每个节点可以读取 State 中的字段，并返回需要更新的字段
class GreetingState(TypedDict):
    name: str       # 用户名字（输入）
    greeting: str   # 问候语（greeting_node 生成）
    farewell: str   # 告别语（farewell_node 生成）


# ====== 2. 定义节点函数 ======
# 节点函数接收当前 State，返回一个字典表示要更新的字段
def greeting_node(state: GreetingState) -> dict:
    """生成问候语"""
    name = state["name"]
    print(f"  [greeting_node] 收到 name={name}，生成问候语")
    return {"greeting": f"你好，{name}！欢迎来到 LangGraph 的世界！"}


def farewell_node(state: GreetingState) -> dict:
    """生成告别语"""
    name = state["name"]
    print(f"  [farewell_node] 收到 name={name}，生成告别语")
    return {"farewell": f"再见，{name}！祝你学习愉快！"}


# ====== 3. 构建 Graph ======
# StateGraph 以 State 类型作为参数
graph_builder = StateGraph(GreetingState)

# add_node(节点名, 节点函数) — 注册节点
graph_builder.add_node("greeting", greeting_node)
graph_builder.add_node("farewell", farewell_node)

# add_edge(起点, 终点) — 添加固定边
# START 是内置的起始节点，END 是内置的结束节点
graph_builder.add_edge(START, "greeting")      # 图开始 -> greeting
graph_builder.add_edge("greeting", "farewell")  # greeting -> farewell
graph_builder.add_edge("farewell", END)          # farewell -> 图结束

# compile() — 编译为可执行对象
graph = graph_builder.compile()


# ====== 4. 运行 ======
if __name__ == "__main__":
    print("=" * 50)
    print("LangGraph Step 1: 最简 Graph")
    print("=" * 50)
    print()

    # invoke() 传入初始 State
    initial_state = {"name": "小明", "greeting": "", "farewell": ""}
    print(f"初始 State: {initial_state}")
    print()
    print("开始执行图...")
    print()

    result = graph.invoke(initial_state)

    print()
    print(f"最终 State: {result}")
    print()
    print("--- 结果 ---")
    print(f"问候语: {result['greeting']}")
    print(f"告别语: {result['farewell']}")
