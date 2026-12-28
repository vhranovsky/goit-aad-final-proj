# Синхронний граф працює з однією асинхронною stdio-сесією через портал AnyIO.
import sys
import os
from contextlib import contextmanager, asynccontextmanager
from pathlib import Path
from anyio.from_thread import start_blocking_portal
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langsmith import traceable

from guardrails import tool_guardrail
from tools_legacy import (V_RetentionInput, V_LevelFunnelInput, V_Query,
                          V_AdjustBudgetInput, V_UnitEconomicsInput)

ROOT = Path(__file__).resolve().parent
SCHEMAS = dict(retention=V_RetentionInput, funnel=V_LevelFunnelInput, economics=V_UnitEconomicsInput,
               search_knowledge=V_Query, adjust_ua_budget=V_AdjustBudgetInput)
RISK = "adjust_ua_budget"
ARGS = ["-X", "utf8", str(ROOT / "mcp_server.py")]


@asynccontextmanager
async def session(approved=None):
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "PATH") if k in os.environ}
    env.update(PYTHONUTF8="1", ANONYMIZED_TELEMETRY="False")
    if approved is not None:
        env["APPROVED_DEMO"] = approved.model_dump_json()
    client = MultiServerMCPClient({"liveops": {"command": sys.executable, "args": ARGS,
                                             "transport": "stdio", "env": env}})
    async with client.session("liveops", auto_initialize=True) as channel:
        yield {tool.name: tool for tool in await load_mcp_tools(channel)}


def check_call(role, name, args, approved=None):
    if not tool_guardrail(role, name):
        raise PermissionError("Недоступний інструмент для ролі")
    request = SCHEMAS[name].model_validate(args)
    if name == RISK and request != approved:
        raise PermissionError("Потрібне погодження")
    return request


@contextmanager
def connection():
    with start_blocking_portal() as portal, portal.wrap_async_context_manager(session()) as tools:
        @traceable(name="MCP", run_type="tool")
        def call(role, name, args, approved=None):
            request = check_call(role, name, args, approved)

            async def invoke():
                import asyncio
                async with asyncio.timeout(75):
                    if name == RISK:
                        # Окремий процес отримує дозвіл тільки на погоджені параметри.
                        async with session(approved) as writer:
                            return await writer[name].ainvoke(request.model_dump())
                    return await tools[name].ainvoke(request.model_dump())

            result = portal.call(invoke)
            if isinstance(result, list):
                return "\n".join(item["text"] for item in result if item.get("type") == "text")
            return result
        yield call


