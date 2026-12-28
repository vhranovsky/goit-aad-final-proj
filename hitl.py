# Пауза та відновлення графа в різних процесах із тими самими thread_id.
import json
import uuid
from domain import BUDGET
from mas_langgraph import application, ROOT
from observability import measure, services, write

DECISIONS = [{"action": "approve"}, {"action": "reject"}, {"action": "edit", "amount": 110}]
PENDING = ROOT / "evidence" / "pauses.json"


def pause(app):
    tasks = []
    for decision in DECISIONS:
        thread = uuid.uuid4().hex
        sid = decision["action"]
        result, stats = measure("HITL / " + sid, BUDGET, app.model,
                                lambda: app.ask(BUDGET, session=sid, thread=thread))
        if not result.get("__interrupt__") or result["completed"]:
            raise RuntimeError("Очікувалася пауза перед погодженням")
        assert not any(step["tool_calls"] for step in result["trajectory"])
        tasks.append({"thread_id": thread, "request": result["__interrupt__"][0].value,
                      "decision": decision, **stats})
        write("evidence/pauses.json", tasks)


def resume(app):
    rows = []
    for item in json.loads(PENDING.read_text(encoding="utf8")):
        decision = item["decision"]
        thread = item["thread_id"]
        sid = decision["action"]
        result, stats = measure("Resume / " + sid, BUDGET, app.model,
                                lambda: app.resume(thread, decision))
        steps = result["trajectory"]
        tools = [t for step in steps for t in step["tool_calls"]]
        amount = {"approve": 120, "reject": None, "edit": 110}[sid]
        actual = result["messages"][-1]
        if amount is None:
            ok = not tools and "Відхилено" in actual
        else:
            ok = (len(tools) == 1 and tools[0]["name"] == "adjust_ua_budget"
                  and tools[0]["args"]["new_daily_budget_usd"] == amount and f"→ {amount} USD" in actual)
        ok = ok and result["completed"] and not result.get("error")
        rows.append({"scenario_id": "hitl-" + sid, "query": BUDGET, "thread_id": thread,
                     "expected_behavior": {"decision": decision, "approved_usd": amount},
                     "actual": actual, "pass": ok, "status": "pass" if ok else "fail",
                     "agents_used": list(dict.fromkeys(s["agent_name"] for s in steps)),
                     "tools_called": [t["name"] for t in tools],
                     "latency_ms": round(item["latency_ms"] + stats["latency_ms"], 2),
                     "trace_id": item["trace_id"], "resume_trace_id": stats["trace_id"],
                     "usage": item["usage"] + stats["usage"]})
    return {"rows": rows, "steps": app.logger.steps}


if __name__ == "__main__":
    with services() as (model, client), application(model) as app:
        import sys
        print("Відновлення запущено з main.py", flush=True)
        write(sys.argv[1], resume(app))
