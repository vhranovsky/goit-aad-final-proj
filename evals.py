# Перевіряємо семантично значущі числа, джерела, роль та операції для кожного сценарію.
import re
import uuid
from domain import QUERIES, CROSS
from observability import measure, write

CASES = [
    ("economics", QUERIES[0], ["billing"], ["economics"], ["50%", "125%"]),
    ("funnel", QUERIES[1], ["tech"], ["retention", "funnel"], ["42.5%", "19.4%"]),
    ("knowledge", QUERIES[2], ["researcher"], ["search_knowledge"], ["KB-07", "3"]),
    ("handoff", CROSS, ["tech", "researcher"], ["funnel", "search_knowledge"], ["41.5%", "KB-02"]),
    ("refine", "Знайди в базі знань правило для серії програшів. Скільки їх потрібно?",
     ["researcher"], ["search_knowledge", "search_knowledge"], ["KB-07", "3"]),
    ("ios", "Покажи утримання D1 та D7 для quantum_vortex DE iOS.", ["tech"], ["retention"],
     ["43.2%", "16.4%"]),
]


def matches(answer, markers):
    text = answer.replace(",", ".").replace(" %", "%").replace(".0%", "%").lower()
    for marker in markers:
        if marker == "3":
            if not re.search(r"\b(3|трьох|три)\b", text):
                return False
        elif not re.search(r"(?<![\d.])" + re.escape(marker.lower()), text):
            return False
    return True


def evaluate(app, case):
    sid, query, roles, expected, markers = case
    thread = uuid.uuid4().hex
    result, stats = measure("LangGraph / " + sid, query, app.model,
                            lambda: app.ask(query, session=sid, thread=thread))
    steps = result["trajectory"]
    agents = list(dict.fromkeys(s["agent_name"] for s in steps))
    tools = [c["name"] for s in steps for c in s["tool_calls"]]
    actual = result["messages"][-1]
    ok = (result["completed"] and not result.get("error") and agents == ["supervisor", *roles]
          and tools == expected and matches(actual, markers))
    return {"scenario_id": sid, "query": query, "thread_id": thread,
            "expected_behavior": dict(agents=roles, tools=expected, contains=markers),
            "actual": actual, "pass": ok, "status": "pass" if ok else "fail",
            "agents_used": agents, "tools_called": tools, **stats}


def save(name, rows):
    count = sum(row["pass"] for row in rows)
    write(name, {"passed": count, "total": len(rows), "pass_rate": count/len(rows), "results": rows})
    print(name, f"{count}/{len(rows)}", flush=True)
