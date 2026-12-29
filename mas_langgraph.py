# Маршрутизація, планування, пошук та погодження зі збереженням стану у SQLite.
import re
import time
import uuid
from contextlib import contextmanager
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, END, StateGraph
from langgraph.types import interrupt, Command
from langsmith import traceable
from langchain_core.tools import ToolException
from pydantic import ValidationError

from bridge import connection, ROOT, RISK, check_call
from tools_legacy import search_knowledge
from domain import parameters, lookup, V_AdjustBudgetInput
from guardrails import input_guardrail, output_guardrail, rate_limit_guardrail, RateLimiter
from trajectory_logger import V_TrajectoryLogger


class V_State(TypedDict, total=False):
    messages: list[str]
    current_agent: str
    plan: list[str]
    current_step: int
    results: list[str]
    step_count: int
    trajectory: list[dict]
    completed: bool
    pending: dict | None
    next_node: str
    facts: str
    handoff: bool
    error: str
    deadline: float


class V_LiveOps:
    def __init__(self, saver, call, model, max_steps=12, timeout=100):
        self.call, self.model = call, model
        self.max_steps, self.timeout = max_steps, timeout
        self.limiter = RateLimiter()
        self.logger = V_TrajectoryLogger()
        graph = StateGraph(V_State)
        nodes = ["supervisor", "billing", "tech", "execute", "researcher", "general", "approval_gate"]
        for name in nodes:
            graph.add_node(name, self.wrap(name, getattr(self, name)))
            graph.add_conditional_edges(name, lambda s: s["next_node"],
                                        {k: k for k in [*nodes, END]})
        graph.add_edge(START, "supervisor")
        self.graph = graph.compile(checkpointer=saver)

    def wrap(self, name, fn):
        @traceable(name=name)
        def run(state):
            started = time.perf_counter()
            role = state["current_agent"] if name in ("execute", "approval_gate") else name
            tools = []
            try:
                if state["step_count"] >= self.max_steps or (name != "approval_gate" and time.time() >= state["deadline"]):
                    raise TimeoutError("ліміт кроків або часу")
                update, detail, target = fn(state, tools)
            except (ValidationError, ValueError, PermissionError, TimeoutError, ToolException) as exc:
                detail = "Заблоковано: " + ("перевірте аргументи" if isinstance(exc, ValidationError) else str(exc) or "тайм-аут MCP")
                update, target = {"error": detail, "results": [detail]}, END
            step = state["step_count"] + 1
            detail = output_guardrail(detail)[0]
            self.logger.log_step(step, name, role, state["messages"][0], detail, tools,
                                 int(1000*(time.perf_counter()-started)))
            if target == END:
                answer = "\n".join(update.get("results", state["results"]))
                update["messages"] = [state["messages"][0], output_guardrail(answer)[0]]
            return dict(update, trajectory=state["trajectory"] + [self.logger.steps[-1]],
                        step_count=step, completed=target == END, next_node=target)
        return run

    def invoke_tool(self, role, name, args, tools, approved=None):
        if name == "search_knowledge":
            request = check_call(role, name, args)
            result = search_knowledge.invoke(request.model_dump())
            source = "ChromaDB"
        else:
            result = self.call(role, name, args, approved)
            source = "MCP"
        tools.append({"name": name, "args": args, "source": source})
        return output_guardrail(result)[0]

    def supervisor(self, state, tools):
        q = state["messages"][-1]
        decision = self.model.route(q)
        handoff = decision.action == "tech" and bool(re.search("базі знань|правил|бенчмарк", q, re.I))
        return {"current_agent": decision.action, "handoff": handoff}, decision.reasoning, decision.action

    def billing(self, state, tools):
        q = state["messages"][0]
        if "бюджет" in q.lower():
            args = parameters(RISK, q)
            return {"pending": args}, f"Очікує погодження {args}", "approval_gate"
        data = self.invoke_tool("billing", "economics", parameters("economics", q), tools)
        return {"results": [self.model.summarize("billing", q, data)]}, data, END

    def tech(self, state, tools):
        plan = self.model.plan(state["messages"][0])
        return {"plan": plan, "current_step": 0}, " → ".join(plan), "execute"

    def execute(self, state, tools):
        index, q = state["current_step"], state["messages"][0]
        name = state["plan"][index]
        data = self.invoke_tool("tech", name, parameters(name, q), tools)
        results = state["results"] + [data]
        update = {"results": results, "current_step": index+1}
        if index+1 < len(state["plan"]):
            return update, data, "execute"
        update["facts"] = "\n".join(results)
        update["results"] = [self.model.summarize("tech", q, update["facts"])]
        if state["handoff"]:
            update["current_agent"] = "researcher"
            return update, data, "researcher"
        return update, data, END

    def researcher(self, state, tools):
        q = state["messages"][0]
        query = q.split("потім")[-1].strip()
        data = self.invoke_tool("researcher", "search_knowledge", parameters("search_knowledge", query), tools)
        if "Немає збігів" in data and lookup(query):
            data = self.invoke_tool("researcher", "search_knowledge", {"query": lookup(query)}, tools)
        if "Немає збігів" in data:
            answer = "Уточніть тему. У базі немає відповідного правила."
        else:
            context = state["facts"] + "\n" + data if state["handoff"] else data
            answer = self.model.summarize("researcher", q, context)
        return {"results": state["results"] + [answer]}, data, END

    def general(self, state, tools):
        q = state["messages"][0]
        data = self.invoke_tool("general", "search_knowledge", parameters("search_knowledge", q), tools)
        if "Немає збігів" in data:
            data = "Уточніть запит про LiveOps, утримання або ROAS."
        return {"results": [self.model.summarize("general", q, data)]}, data, END

    def approval_gate(self, state, tools):
        # LangGraph відтворює попередні рішення під час resume. До перевірки не викликаємо MCP.
        request = {"tool": RISK, "before_usd": 100, "args": state["pending"].copy()}
        while True:
            decision = interrupt(request)
            if decision == {"action": "reject"}:
                result = "Відхилено. Бюджет без змін."
                break
            args = state["pending"].copy()
            if decision != {"action": "approve"}:
                if not (isinstance(decision, dict) and decision.get("action") == "edit"
                        and set(decision) == {"action", "amount"}):
                    request = {**request, "error": "Оберіть approve, reject або edit з полем amount."}
                    continue
                args["new_daily_budget_usd"] = decision["amount"]
            try:
                approval = V_AdjustBudgetInput.model_validate(args, strict=True)
            except ValidationError:
                request = {**request, "error": "Вкажіть цілу суму від 10 до 130 USD."}
                continue
            result = self.invoke_tool("billing", RISK, args, tools, approval)
            break
        return {"results": [result], "pending": None}, result, END

    @staticmethod
    def config(thread):
        return {"configurable": {"thread_id": thread}}

    def ask(self, query, session="demo", thread=None):
        self.logger.thread = thread or uuid.uuid4().hex
        ok, reason = input_guardrail(query)
        if not rate_limit_guardrail(self.limiter, session):
            ok, reason = False, "ліміт сесії"
        if not ok:
            msg = "Заблоковано: " + reason
            self.logger.log_step(0, "input", "supervisor", "[приховано]", msg)
            return {"messages": [msg], "error": msg, "completed": True, "trajectory": [self.logger.steps[-1]]}
        config = self.config(self.logger.thread)
        if self.graph.get_state(config).values:
            raise ValueError("thread_id уже зайнятий. Скористайтеся resume")
        initial = V_State(messages=[output_guardrail(query)[0]], current_agent="supervisor", plan=[],
                          current_step=0, results=[], step_count=0, trajectory=[], completed=False,
                          pending=None, handoff=False, deadline=time.time()+self.timeout)
        return self.graph.invoke(initial, config)

    def resume(self, thread, decision):
        self.logger.thread = thread
        config = self.config(thread)
        if self.graph.get_state(config).next != ("approval_gate",):
            raise ValueError("Немає очікуваного погодження")
        # Для Command значення None означає відсутність рішення.
        return self.graph.invoke(Command(resume=decision if decision is not None else {"action": None}), config)


@contextmanager
def application(model, db=ROOT / "agent_state.db", **limits):
    with SqliteSaver.from_conn_string(str(db)) as saver, connection() as call:
        yield V_LiveOps(saver, call, model, **limits)
