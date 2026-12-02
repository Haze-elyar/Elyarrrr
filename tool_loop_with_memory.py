# pip install langgraph langchain-ollama langchain-core pydantic
import os

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


@tool
def get_weather(city: str) -> str:
    """查询城市天气。"""
    return f"{city}今天晴，气温20°C。"


@tool
def add(a: int, b: int) -> int:
    """计算两个整数之和。"""
    return a + b


tools = [get_weather, add]

llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "qwen3.5:9b"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://192.168.1.105:11434"),
).bind_tools(tools)


def call_model(state: MessagesState) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


builder = StateGraph(MessagesState)
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

# checkpointer 按 thread_id 保存会话状态，实现多轮记忆
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "tool-loop-demo"}}


def main() -> None:
    while True:
        user_input = input("你: ").strip()
        if user_input.lower() == "exit":
            break
        if not user_input:
            continue
        result = graph.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )
        print("助手:", result["messages"][-1].content)


if __name__ == "__main__":
    main()
