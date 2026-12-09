"""
作业：用 create_agent + 中间件（middleware）重写老师给的「主从结构」

原版（主从结构.py）是手搭 StateGraph：自己写 master 节点、tools 节点、route 条件边，
再自己拼 system prompt、自己数轮次塞提醒。
本版全部交给 create_agent 的中间件来做，图的搭建代码一行都不用写。

对照表：
    原版 master 节点              -> create_agent 内置的模型节点
    原版 tools 节点 / route       -> create_agent 内置的工具节点与循环
    原版 todo_write 工具          -> 内置 TodoListMiddleware（工具名 write_todos）
    原版 task 工具（调从智能体）  -> 自定义 SubAgentMiddleware（往主智能体注册 task）
    原版 master() 里手拼任务看板  -> 自定义 TodoBoardMiddleware（wrap_model_call）
    原版 rounds_since_todo 提醒   -> 自定义 TodoReminderMiddleware（wrap_model_call）
    原版 DuoState                 -> AgentState + TodoListMiddleware 的 todos
"""

import json
import os
from typing import Callable
from urllib.request import urlopen

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse, TodoListMiddleware
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

try:  # 老师环境里是 langgraph 里的 ToolRuntime，新版 langchain 也导出了一份
    from langgraph.prebuilt import ToolRuntime
except ImportError:  # pragma: no cover
    from langchain.tools import ToolRuntime

# 老师机器上的 .env 路径；本机没有就退回脚本旁边的 .env，再退回当前目录的 .env
_HERE = os.path.dirname(os.path.abspath(__file__))
for _env_path in ("/teacher_data/wtb/教学文档/大模型教学文档/.env", os.path.join(_HERE, ".env"), ".env"):
    load_dotenv(_env_path)

api_key = os.getenv("API_KEY") or os.getenv("DEEPSEEK_API_KEY")

# 默认走 DeepSeek；没有 key 想用本机 Ollama 跑，就设环境变量 OLLAMA_MODEL=qwen3:8b
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "").strip()

if OLLAMA_MODEL:
    ds_model = ChatOpenAI(
        model=OLLAMA_MODEL,
        api_key="ollama",  # Ollama 不校验 key，但不能为空
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        temperature=0,
        timeout=600,
        # Qwen3 默认会先生成一大段“思考”，本地 CPU 上慢得没法用；Ollama 认这个字段可以关掉
        extra_body={"reasoning_effort": "none"},
    )
else:
    ds_model = ChatOpenAI(
        model="deepseek-flash",
        api_key=api_key or "sk-placeholder",  # 没有 key 也要能 import 进来做语法/编译检查
        base_url="https://api.deepseek.com",
    )

PENDING = "pending"
RUNNING = "in_progress"
DONE = "completed"


# ----------------------------------------------------------------------------
# 1. 从智能体的工具（和原版一致）
# ----------------------------------------------------------------------------
# 常用城市坐标，用来查实况；不在表里的城市退回模拟数据
_CITY_COORDS = {
    "北京": (39.9042, 116.4074),
    "上海": (31.2304, 121.4737),
    "广州": (23.1291, 113.2644),
}

# open-meteo 的天气代码翻译
_WMO = {
    0: "晴", 1: "晴间多云", 2: "多云", 3: "阴", 45: "雾", 48: "雾凇",
    51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨", 61: "小雨", 63: "中雨", 65: "大雨",
    71: "小雪", 73: "中雪", 75: "大雪", 80: "阵雨", 81: "强阵雨", 82: "暴雨",
    95: "雷阵雨", 96: "雷阵雨伴冰雹", 99: "强雷暴伴冰雹",
}


@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气（优先查实时数据，网络不通时退回模拟数据）。"""
    coords = _CITY_COORDS.get(city.strip())
    if coords:
        try:
            query = (
                f"https://api.open-meteo.com/v1/forecast?latitude={coords[0]}&longitude={coords[1]}"
                "&current=temperature_2m,weather_code,wind_speed_10m"
            )
            with urlopen(query, timeout=8) as resp:
                current = json.loads(resp.read().decode("utf-8"))["current"]
            desc = _WMO.get(current["weather_code"], "未知天气")
            return (
                f"{city}：{desc}，{current['temperature_2m']:.0f}°C，"
                f"风速 {current['wind_speed_10m']:.0f} km/h（实时数据）"
            )
        except Exception:
            pass  # 没网就往下走，用模拟数据

    data = {
        "北京": "晴，18°C，北风 2 级（模拟数据）",
        "上海": "多云，22°C，东风 3 级（模拟数据）",
        "广州": "小雨，26°C，南风 2 级（模拟数据）",
    }
    return data.get(city, f"{city}：晴，20°C（模拟数据，未联网）")


@tool
def calculate(expression: str) -> str:
    """计算只含数字和 + - * / 括号的算术表达式。"""
    allowed = set("0123456789+-*/(). ")
    if not expression or any(ch not in allowed for ch in expression):
        return "无法计算：表达式只允许数字和 + - * / 括号"
    return str(eval(expression, {"__builtins__": {}}, {}))


# ----------------------------------------------------------------------------
# 2. 从智能体：同样是 create_agent，只是工具少、不能再派活
# ----------------------------------------------------------------------------
SUB_SYSTEM = "你是从智能体。完成交给你的这一项任务，然后用简短中文给出最终答案。你不能再派发任务。"

worker_agent = create_agent(
    model=ds_model,
    tools=[get_weather, calculate],
    system_prompt=SUB_SYSTEM,
)


def _final_text(messages: list) -> str:
    """子智能体内部的工具过程不返回，只取最后一条没有工具调用的回复。"""
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            return content if isinstance(content, str) else str(content)
    return "(no summary)"


def render_todos(todos: list[dict]) -> str:
    if not todos:
        return "No todos."
    lines = []
    for todo in todos:
        marker = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}[todo["status"]]
        lines.append(f"{marker} {todo['content']}")
    done = sum(todo["status"] == DONE for todo in todos)
    lines.append(f"\n({done}/{len(todos)} completed)")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# 3. 中间件一：SubAgentMiddleware —— 给主智能体装上 task 工具
#    中间件的 self.tools 会作为额外工具注册给智能体，这就是原版 task 工具的替代
# ----------------------------------------------------------------------------
class SubAgentMiddleware(AgentMiddleware):
    """把从智能体包装成 task 工具，注册给主智能体。"""

    def __init__(self, worker, recursion_limit: int = 60) -> None:
        super().__init__()
        self.worker = worker
        self.recursion_limit = recursion_limit
        self.tools = [self._make_task_tool()]

    def _make_task_tool(self):
        worker = self.worker
        recursion_limit = self.recursion_limit

        @tool("task")
        def task(prompt: str, runtime: ToolRuntime) -> str:
            """把当前 in_progress 的一项任务派给从智能体执行，只返回它的最终文字。"""
            if not prompt.strip():
                return "Error: prompt is required"

            # 和原版一致：必须先有且只有一个 in_progress 的任务
            todos = list(runtime.state.get("todos") or [])
            running = [item for item in todos if item.get("status") == RUNNING]
            if not running:
                return "没有 in_progress 的任务。请先用 write_todos 把一项标为 in_progress。"
            if len(running) > 1:
                return "in_progress 的任务超过一个，无法执行。"

            print("\n[Subagent started]")
            try:
                result = worker.invoke(
                    {"messages": [HumanMessage(content=prompt)]},
                    config={"recursion_limit": recursion_limit},
                )
            except Exception as exc:  # 从智能体崩了，不能把主对话一起带崩
                print("[Subagent failed]")
                return (
                    f"从智能体执行失败：{type(exc).__name__}: {exc}\n"
                    "可以改写 prompt 后重试，或把这项改回 pending。"
                )
            for message in result["messages"]:
                for call in getattr(message, "tool_calls", None) or []:
                    print(f"  [sub] {call['name']}: {call['args']}")
            print("[Subagent done]")
            return _final_text(result["messages"])

        return task


# ----------------------------------------------------------------------------
# 4. 中间件二：TodoBoardMiddleware —— 每次调模型前把任务看板拼进 system prompt
#    替代原版 master() 里 f"{MASTER_PROMPT}\n\n当前任务列表：\n{render_todos(...)}"
# ----------------------------------------------------------------------------
class TodoBoardMiddleware(AgentMiddleware):
    """wrap_model_call：拦下模型调用，把最新任务列表追加到系统提示词后面。"""

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        board = f"\n\n当前任务列表：\n{render_todos(request.state.get('todos') or [])}"
        if request.system_message is None:
            system_message = SystemMessage(content=board.strip())
        else:
            system_message = SystemMessage(
                content=[*request.system_message.content_blocks, {"type": "text", "text": board}]
            )
        return handler(request.override(system_message=system_message))


# ----------------------------------------------------------------------------
# 5. 中间件三：TodoReminderMiddleware —— 连续 N 轮没动过任务列表就提醒
#    替代原版 tools 节点里 rounds_since_todo 的计数逻辑
# ----------------------------------------------------------------------------
class TodoReminderMiddleware(AgentMiddleware):
    """wrap_model_call：数一数上次 write_todos 之后模型已经跑了几轮。"""

    def __init__(self, every: int = 3) -> None:
        super().__init__()
        self.every = every

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        rounds = self._rounds_since_todo(request.messages)
        if rounds and rounds % self.every == 0:
            reminder = HumanMessage(content="<reminder>Update your todos.</reminder>")
            return handler(request.override(messages=[*request.messages, reminder]))
        return handler(request)

    @staticmethod
    def _rounds_since_todo(messages: list) -> int:
        last_todo_index = -1
        for index, message in enumerate(messages):
            if isinstance(message, ToolMessage) and getattr(message, "name", "") == "write_todos":
                last_todo_index = index
        return sum(1 for message in messages[last_todo_index + 1 :] if isinstance(message, AIMessage))


# ----------------------------------------------------------------------------
# 6. 主智能体：create_agent + 一串中间件
# ----------------------------------------------------------------------------
MASTER_PROMPT = """你是主智能体，自己不查天气、不算数。
用 write_todos 维护任务列表。每次调用都提交完整列表，每一项包含 content 和 status。
status 只能是 pending（未进行）、in_progress（正在进行）、completed（完成）。
同时只能有一个 in_progress。列表最多 20 项。
用 task 把当前 in_progress 的任务派给从智能体。从智能体有一份全新对话，只能查天气和做算术，不能再调用 task，也不能改任务列表。你只能看到它的最终文字，看不到它的工具过程。

规则：
- 多步任务开始前，先 write_todos。一项设为 in_progress，其余设为 pending。
- 然后调用 task。prompt 必须自包含：从智能体看不到主对话，前面已经得到的数字要写进 prompt。
- 看到最终文字后，再 write_todos 提交整表。结果足够就改为 completed，并把下一项改为 in_progress；结果不够就改回 pending。
- 一次回复里只调用一个工具。
- 如果收到 <reminder>Update your todos.</reminder>，下一动作必须是 write_todos。
- 全部 completed 后，用中文汇总最终答案，不要再调用工具。
"""

TODO_PROMPT = """## write_todos

用 write_todos 维护整份任务列表：每次提交完整列表，不存在的任务会被直接删掉。
状态只有三种：pending 未进行、in_progress 正在进行、completed 完成。
同一时间只允许一个 in_progress；列表最多 20 项。
每完成一步要立刻把状态改掉，不要攒着一起改。
全部任务完成后，答案要写在最后一次 write_todos 之后的那条消息里，不要和 write_todos 挤在同一轮。
"""

TODO_TOOL_DESCRIPTION = (
    "提交完整任务列表并更新每项状态。根据最新执行结果改写整表，不要只改一条。"
    "status 只能是 pending / in_progress / completed，同时只能有一个 in_progress。"
)

master_agent = create_agent(
    model=ds_model,
    system_prompt=MASTER_PROMPT,
    tools=[],
    middleware=[
        TodoListMiddleware(system_prompt=TODO_PROMPT, tool_description=TODO_TOOL_DESCRIPTION),
        TodoBoardMiddleware(),
        SubAgentMiddleware(worker_agent),
        TodoReminderMiddleware(every=3),
    ],
)


# ----------------------------------------------------------------------------
# 7. 跑一个和原版相同的问题
# ----------------------------------------------------------------------------
def _show(message) -> None:
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        for call in tool_calls:
            print(f"  -> {call['name']}({call['args']})")
        return
    if getattr(message, "type", "") == "tool":
        print(f"  <- {message.name}: {message.content}")
        return
    print(f"  {message.content}")


def main() -> None:
    if not api_key and not OLLAMA_MODEL:
        raise SystemExit(
            "没有读到 API_KEY：请在 .env 里写 API_KEY=sk-xxx，"
            "或设 OLLAMA_MODEL=qwen3:8b 改用本机 Ollama。"
        )

    question = "北京今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"
    for event in master_agent.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode="updates",
    ):
        for node, update in event.items():
            update = update or {}
            messages = update.get("messages") or []
            todos = update.get("todos") or []
            if not messages and not todos:  # after_model 这类空更新不打印，免得满屏空标题
                continue
            print(f"\n[{node}]")
            if todos:
                print(render_todos(todos))
            if messages:
                _show(messages[-1])


if __name__ == "__main__":
    main()
