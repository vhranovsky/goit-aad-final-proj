import pytest
from mcp_server import mcp
from mcp.server.fastmcp.exceptions import ToolError

pytestmark = pytest.mark.asyncio


async def invoke(name, **args):
    result = await mcp.call_tool(name, args)
    return result[0][0].text if isinstance(result, tuple) else result[0].text


async def test_catalog():
    tools = await mcp.list_tools()
    assert len(tools) == 5 and all(t.description and t.inputSchema for t in tools)


async def test_resources():
    assert {str(r.uri).rstrip("/") for r in await mcp.list_resources()} == {"liveops://games", "liveops://limits"}
    assert "marble_out" in next(iter(await mcp.read_resource("liveops://games"))).content


async def test_prompt():
    assert [p.name for p in await mcp.list_prompts()] == ["analyst_reply"]
    answer = await mcp.get_prompt("analyst_reply", {"game": "marble_out", "topic": "D7"})
    assert "D7" in answer.messages[0].content.text


async def test_retention():
    assert "42.5%" in await invoke("retention", game_id="marble_out")


async def test_funnel():
    assert "19.4%" in await invoke("funnel", game_id="marble_out", end_level=5)


async def test_economics():
    assert "125.0%" in await invoke("economics", cpi=2, arpu_d7=1)


async def test_search():
    assert "KB-07" in await invoke("search_knowledge", query="DDA")


@pytest.mark.parametrize("name,args", [
    ("economics", dict(cpi=0, arpu_d7=1)),
    ("retention", dict(game_id="marble_out", country="ZZ")),
    ("funnel", dict(game_id="marble_out", start_level=9, end_level=2)),
    ("adjust_ua_budget", dict(campaign_id="UA_US_IOS_01", new_daily_budget_usd=115, reason="тест")),
])
async def test_reject(name, args):
    with pytest.raises(ToolError):
        await invoke(name, **args)
