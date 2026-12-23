"""Local stdio only. Expose the explicit read-only registry, no arbitrary RPC."""
import argparse
import inspect
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .robot_snapshot import DEFAULT, read_view
from .robot_tools import TOOLS


def bind(skill, path):
    def invoke(**kwargs):
        state = read_view(path)
        metadata = {k: state[k] for k in ("session", "timestamp", "age_s", "frame_id")}
        return {**metadata, **skill(state, **kwargs)}

    signature = inspect.signature(skill)
    invoke.__signature__ = signature.replace(parameters=list(signature.parameters.values())[1:])
    return invoke


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, default=DEFAULT)
    parser.add_argument("--actions")
    args = parser.parse_args()
    server = FastMCP("LeKiwi", log_level="WARNING")
    for name, skill in TOOLS.items():
        server.add_tool(bind(skill, args.snapshot), name=name, description=skill.__doc__,
                        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    if args.actions:
        from .action_tools import register
        register(server, args.snapshot, args.actions)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
