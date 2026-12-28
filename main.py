# Один повний прогін для оцінювання та порівняння без повторення сценаріїв LangGraph.
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from domain import MODEL
from evals import CASES, evaluate, matches, save
from guardrails import self_tests
from hitl import pause
from mas_langgraph import ROOT, application
from observability import measure, services, verify, write
from red_team import check


def compare(model, graph):
    from mas_crewai import run
    crew = []
    for sid, query, roles, tools, markers in CASES[:3]:
        result, stats = measure("CrewAI / " + sid, query, model, lambda: run(query, model))
        passed = (result["role"] == roles[0] and result["tools"] == tools
                  and matches(result["actual"], markers) and bool(result["observations"]))
        crew.append(dict(scenario_id=sid, passed=passed, **result, **stats))
        write("evidence/crewai.json", crew)
    comparison = {}
    for name, results in [("langgraph", graph[:3]), ("crewai", crew)]:
        usage = [u for row in results for u in row["usage"]]
        comparison[name] = {
            "loc": len((ROOT / f"mas_{name}.py").read_text(encoding="utf8").splitlines()),
            "ms": [row["latency_ms"] for row in results],
            "total_ms": round(sum(row["latency_ms"] for row in results), 2),
            "calls": len(usage),
            "tokens": {key: sum(u[key] for u in usage) for key in ["input", "output", "total"]},
        }
    write("evidence/comparison.json", comparison)
    return crew


def main():
    self_tests()
    rows = []
    with services() as (model, client):
        with application(model) as app:
            for case in CASES:
                rows.append(evaluate(app, case))
                save("eval_results.json", rows)
                app.logger.save(ROOT / "trajectory.json")
            pause(app)
            app.logger.save(ROOT / "trajectory.json")

        # Закриваємо перше з'єднання й продовжуємо три потоки в іншому процесі.
        with TemporaryDirectory() as folder:
            path = Path(folder) / "resumed.json"
            subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "hitl.py"), path], check=True)
            resumed = json.loads(path.read_text(encoding="utf8"))
        rows.extend(resumed["rows"])
        app.logger.steps.extend(resumed["steps"])
        app.logger.save(ROOT / "trajectory.json")
        save("eval_results.json", rows)

        with application(model, db=":memory:") as checks:
            save("red_team_results.json", check(checks))

        ids = {r["scenario_id"]: r["trace_id"] for r in rows}
        ids.update({"resume-" + r["scenario_id"]: r["resume_trace_id"] for r in rows if "resume_trace_id" in r})
        try:
            crew = compare(model, rows)
            ids.update({"crewai-" + r["scenario_id"]: r["trace_id"] for r in crew})
        finally:
            costs = [u["cost_usd"] for u in model.usage]
            write("evidence/usage.json", dict(model=MODEL, calls=len(costs),
                  tokens=sum(u["total"] for u in model.usage),
                  cost_usd=round(sum(costs), 9) if None not in costs else None))
            verify(client, ids)


if __name__ == "__main__":
    main()
