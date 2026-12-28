# Налаштовуємо трейсинг у LangSmith і перевіряємо збережені трейси за їхніми ідентифікаторами.
import json
import os
import time
from contextlib import contextmanager
from dotenv import dotenv_values
from langsmith import Client, trace, tracing_context

from bridge import ROOT
from domain import V_Model


def write(path, data):
    target = ROOT / path
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


@contextmanager
def services():
    cfg = {**dotenv_values(ROOT / ".env"), **os.environ}
    for key in ["OPENROUTER_API_KEY", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"]:
        if not cfg.get(key):
            raise ValueError(f"Заповніть {key} у .env")
    if cfg.get("LANGSMITH_TRACING", "").lower() != "true":
        raise ValueError("Увімкніть LANGSMITH_TRACING=true")
    endpoint = cfg.get("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").rstrip("/")
    regions = {"https://" + p + "api.smith.langchain.com": "https://" + p + "smith.langchain.com"
               for p in ("", "aws.", "eu.", "azure.", "apac.")}
    if endpoint not in regions:
        raise ValueError("Перевірте адресу регіону LangSmith Cloud")
    client = Client(api_key=cfg["LANGSMITH_API_KEY"], api_url=endpoint, web_url=regions[endpoint])
    # Перед платними викликами перевіряємо доступ PAT до проєктів у вибраному регіоні.
    next(iter(client.list_projects(limit=1)), None)
    model = V_Model(cfg["OPENROUTER_API_KEY"])
    try:
        with tracing_context(enabled=True, client=client, project_name=cfg["LANGSMITH_PROJECT"]):
            yield model, client
    finally:
        client.flush(timeout=30)
        model.http.close()


def measure(name, query, model, invoke):
    # Час вимірюється до отримання відповіді, синхронізація трейсів відбувається окремо.
    before = len(model.usage)
    started = time.perf_counter()
    with trace(name, inputs={"query": query}) as root:
        result = invoke()
        usage = model.usage[before:]
        root.end(outputs={"answer": result.get("actual") or result.get("messages", [""])[-1],
                          "paused": bool(result.get("__interrupt__")), "usage": usage})
    elapsed = round((time.perf_counter() - started) * 1000, 2)
    stats = dict(trace_id=str(root.id), latency_ms=elapsed, usage=usage)
    print(name, elapsed, "ms", sum(u["total"] for u in usage), "tokens", root.id, flush=True)
    return result, stats


def verify(client, ids):
    # Зчитуємо тільки власні запуски. Посилання доступні учасникам робочого простору.
    client.flush(timeout=30)
    traces = {}
    for wait in [0, 3, 8]:
        if wait:
            time.sleep(wait)
        for name, uid in ids.items():
            if name in traces:
                continue
            try:
                run = client.read_run(uid, load_child_runs=True)
                if run.end_time is None:
                    continue
                nodes = []

                def collect(node):
                    nodes.append(dict(name=node.name, type=node.run_type, parent=str(node.parent_run_id)
                                      if node.parent_run_id else None, id=str(node.id),
                                      tokens=node.total_tokens, error=bool(node.error)))
                    for child in node.child_runs or []:
                        collect(child)

                collect(run)
                traces[name] = {"trace_id": uid, "url": client.get_run_url(run=run),
                                "status": run.status, "nodes": nodes}
                write("evidence/langsmith.json", traces)
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in (401, 403, 429) or "RateLimit" in type(exc).__name__:
                    raise
                print("LangSmith", name, type(exc).__name__, flush=True)
        if len(traces) == len(ids):
            break
    print("LangSmith", len(traces), "/", len(ids), flush=True)
    return traces
