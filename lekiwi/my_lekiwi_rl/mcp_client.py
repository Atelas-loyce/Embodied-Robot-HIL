"""Local MCP inspector, using only server-advertised read tools."""
import argparse
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import sys
import re

from .ollama_api import ask

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .robot_snapshot import DEFAULT


@asynccontextmanager
async def connect(path=DEFAULT, actions=None):
    params = StdioServerParameters(command=sys.executable,
        args=["-m", "my_lekiwi_rl.robot_mcp", "--snapshot", str(path.resolve())] + (["--actions", actions] if actions else []),
        cwd=str(Path(__file__).resolve().parents[1]))
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        yield session


def route(question, tools):
    if not 0 < len(question.strip()) <= 500:
        raise ValueError("请提供 1 至 500 字的问题")
    descriptions = "\n".join(t.name + " " + t.description for t in tools)
    prompt = ("只选择一个工具查询状态。要求执行动作或没有对应工具时选 unsupported。"
              "问某个编号方块用 get_object_info，问有哪些方块用 list_discoveries。"
              "问完成几个用 get_task_progress。工具列表：\n" + descriptions + "\n问题：" + question)
    name = ask(prompt, {"tool": ["unsupported"] + [t.name for t in tools]})["tool"]
    if name == "unsupported":
        raise ValueError("当前仅支持只读查询")
    params = {}
    if name == "get_object_info":
        numbers = re.findall(r"[0-9]+", question)
        if len(numbers) != 1 or not 0 < int(numbers[0]) < 1000000:
            raise ValueError("请给出一个明确的数字编号，例如 2 号方块")
        params["object_id"] = int(numbers[0])
    return name, params


async def query(args):
    path = DEFAULT
    if args.session:
        if not re.fullmatch("[0-9a-f]{32}", args.session):
            raise ValueError("invalid session id")
        path = DEFAULT.parent / args.session / "state.json"
    async with connect(path, actions=args.session if args.cancel else None) as session:
        if args.cancel:
            reply = await session.call_tool("observe_scene", {})
            if not reply.isError:
                import json
                seq = json.loads(reply.content[0].text)["seq"]
                reply = await session.call_tool("cancel_task", {"seq": seq})
            print(reply.content[0].text)
            return int(reply.isError)
        tools = (await session.list_tools()).tools
        if args.ask is not None:
            try:
                args.tool, parameters = await asyncio.to_thread(route, args.ask, tools)
            except (OSError, ValueError, KeyError) as exc:
                print(str(exc), file=sys.stderr)
                return 1
            args.object_id = parameters.get("object_id")
            print("工具", args.tool)
        if not args.tool:
            for tool in tools:
                print(tool.name, tool.description)
            return
        if args.tool not in {t.name for t in tools}:
            print("Unknown tool", file=sys.stderr)
            return 1
        params = {} if args.object_id is None else {"object_id": args.object_id}
        result = await session.call_tool(args.tool, params)
        print(result.content[0].text)
        return int(result.isError)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tool", nargs="?")
    parser.add_argument("--object-id", type=int)
    parser.add_argument("--ask", help="只读中文问题")
    if "--ask" in sys.argv and "--object-id" in sys.argv:
        parser.error("请在问题中直接指定编号")
    parser.add_argument("--session", help="ReAct session id")
    parser.add_argument("--cancel", action="store_true", help="Cancel current pre-grasp action")
    args = parser.parse_args()
    if args.cancel and (not args.session or args.tool or args.ask or args.object_id is not None):
        parser.error("use --session ID --cancel alone")
    raise SystemExit(asyncio.run(query(args)))
