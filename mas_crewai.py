# Порівняння на тих самих запитах та з тією самою моделлю через CrewAI.
import json
import os
import sys

os.environ.update(CREWAI_DISABLE_TELEMETRY="true", OTEL_SDK_DISABLED="true",
                  CREWAI_TRACING_ENABLED="false", ANONYMIZED_TELEMETRY="False")

from crewai import Agent, BaseLLM, Crew, Process, Task
from crewai.mcp.config import MCPServerStdio
from crewai.mcp.filters import create_static_tool_filter
from crewai.tools import BaseTool
from crewai.utilities.string_utils import sanitize_tool_name
from pydantic import PrivateAttr

from bridge import ARGS, check_call
from domain import PROMPTS, parameters
from tools_legacy import V_Query, search_knowledge


class V_Search(BaseTool):
    name: str = "search_knowledge"
    description: str = "Знайти правило LiveOps у ChromaDB за query."
    args_schema: type = V_Query

    def _run(self, query):
        return search_knowledge.invoke({"query": query})


class V_AgentModel(BaseLLM):
    _predict = PrivateAttr()

    def __init__(self, predict):
        super().__init__(model="liveops", temperature=0)
        self._predict = predict

    def call(self, messages, **kwargs):
        return self._predict(messages)

    def supports_function_calling(self):
        return False

    def get_input_tokens_count(self, messages, **kwargs):
        return (len(str(messages)) + 3) // 4


def run(query, model):
    calls, observations = [], []

    def dispatch(messages):
        return "Final Answer: " + model.route(query).action

    def kickoff(agent, description):
        task = Task(description=description, expected_output="Результат українською або назва ролі", agent=agent)
        return Crew(agents=[agent], tasks=[task], process=Process.sequential,
                    cache=False, tracing=False, verbose=False).kickoff().raw.strip()

    supervisor = Agent(role="supervisor", goal="Вибери одну роль", backstory="Координатор LiveOps",
                       llm=V_AgentModel(dispatch), allow_delegation=False, max_retry_limit=0)
    role = kickoff(supervisor, query)
    if role not in PROMPTS:
        raise ValueError("Невідома роль")
    plan = model.plan(query) if role == "tech" else ["economics" if role == "billing" else "search_knowledge"]
    knowledge = role in ("researcher", "general")
    prefix = "_".join([sys.executable, *ARGS])

    def predict(messages):
        # CrewAI виконує дію та передає її Observation у наступний цикл.
        if calls:
            content = next((m["content"] for m in reversed(messages) if "Observation:" in m["content"] and m["role"] != "system"), messages[-2]["content"])
            observation = content.split("Observation:")[-1].strip().split("\nThought:")[0]
            observations.append(observation)
        if len(calls) < len(plan):
            name = plan[len(calls)]
            args = check_call(role, name, parameters(name, query)).model_dump()
            action = name if knowledge else sanitize_tool_name(f"{prefix}_{name}")
            calls.append(name)
            return f"Thought: Перевірю {name}.\nAction: {action}\nAction Input: {json.dumps(args, ensure_ascii=False)}"
        facts = "\n".join(observations)
        return "Final Answer: " + model.summarize(role, query, facts)

    server = MCPServerStdio(command=sys.executable, args=ARGS,
                            tool_filter=create_static_tool_filter(allowed_tool_names=plan))
    specialist = Agent(role=role, goal=PROMPTS[role], backstory="Аналітик LiveOps",
                       llm=V_AgentModel(predict), allow_delegation=False, max_iter=5, max_retry_limit=0,
                       tools=[V_Search()] if knowledge else [], mcps=[] if knowledge else [server])
    answer = kickoff(specialist, query)
    return dict(query=query, role=role, tools=calls, observations=observations, actual=answer)
