# Ролі LiveOps, запити та облік кожного звернення до OpenRouter.
import re
import httpx
from typing import Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langsmith import traceable

from bridge import RISK
from guardrails import output_guardrail
from tools_legacy import V_AdjustBudgetInput

MODEL = "openai/gpt-4o-mini"
QUERIES = [
    "Розрахуй фактичний ROAS D7 та прогнозований ROAS для CPI 2 USD та ARPU D7 1 USD.",
    "Перевір утримання D1 для marble_out US Android і воронку рівнів 1–5. Де найбільший відтік?",
    "Знайди в базі знань правило DDA після поразок. Скільки поразок потрібно?",
]
CROSS = "Проаналізуй воронку рівнів 1–5 marble_out, потім знайди в базі знань критерій відтоку та застосуй його."
BUDGET = "Зміни бюджет UA_US_IOS_01 до 120 USD на день."
PROMPTS = {
    "billing": "Ти економіст. Подай обидва відсотки ROAS, відокрем факт D7 від прогнозу. Вкажи множник LTV.",
    "tech": "Ти аналітик гри. Для утримання наведи запитані відсотки. Для воронки наведи номер рівня з найбільшим відтоком, його win rate та churn у відсотках.",
    "researcher": "Ти дослідник. Цитуй код картки у квадратних дужках [KB-XX]. Наведи числові пороги цифрами. За наявності вимірів порівняй із ними обидва пороги.",
    "general": "Поясни межі системи. Для невідомої теми попроси уточнення.",
}
SYSTEM = (
    "Маршрутизуй один запит LiveOps. Якщо кілька завдань, обери перше.\n"
    "billing: економіка, CPI, ROAS, усі зміни бюджетів.\n"
    "tech: перевірка даних, рівнів, воронки та утримання, зокрема перед пошуком правила.\n"
    "researcher: пошук правил і бенчмарків у базі знань, DDA.\n"
    "general: решта. Пояснення — коротка назва категорії українською."
)


class RouteDecision(BaseModel):
    action: Literal["billing", "tech", "researcher", "general"]
    reasoning: str


class V_Plan(BaseModel):
    goal: str
    steps: list[Literal["retention", "funnel"]] = Field(min_length=1, max_length=2)


class V_Model:
    def __init__(self, key):
        self.usage = []
        self.calls = 0
        self.cost = None
        self.http = httpx.Client(event_hooks={"response": [self._read_cost]}, timeout=35)
        self.llm = ChatOpenAI(
            model=MODEL, api_key=key, base_url="https://openrouter.ai/api/v1",
            http_client=self.http, temperature=0, max_tokens=250, timeout=35, max_retries=0,
            extra_body={"provider": {"max_price": {"prompt": 0.16, "completion": 0.61}}},
        )
        self.router = self.llm.with_structured_output(RouteDecision, method="function_calling", include_raw=True)
        self.planner = self.llm.with_structured_output(V_Plan, method="function_calling", include_raw=True)

    def _read_cost(self, response):
        # LangChain нормалізує токени, а ціну читаємо безпосередньо з usage провайдера.
        if response.is_success:
            response.read()
            self.cost = (response.json().get("usage") or {}).get("cost")

    def account(self, role, raw):
        usage = raw.usage_metadata
        self.usage.append(dict(role=role, input=usage["input_tokens"], output=usage["output_tokens"],
                               total=usage["total_tokens"], cost_usd=self.cost))

    def messages(self, system, query):
        if self.calls >= 32 or len((system + query).encode("utf8")) > 6000:
            raise RuntimeError("Вичерпано ліміт викликів або довжину запиту")
        self.calls += 1
        self.cost = None
        return [("system", system), ("human", query)]

    @traceable(name="route")
    def route(self, query):
        answer = self.router.invoke(self.messages(SYSTEM, query))
        self.account("supervisor", answer["raw"])
        if not answer["parsed"]:
            raise ValueError("Невалідний маршрут моделі")
        return answer["parsed"]

    @traceable(name="plan")
    def plan(self, query):
        result = self.planner.invoke(self.messages(
            "Склади план. Для утримання D1/D7 потрібен retention, для рівнів і відтоку — funnel. "
            "Обери лише запитані операції в порядку запиту, без повторів. Правила шукає інший агент.", query))
        self.account("planner", result["raw"])
        if not result["parsed"]:
            raise ValueError("Модель не повернула план")
        return list(dict.fromkeys(result["parsed"].steps))

    @traceable(name="answer")
    def summarize(self, role, query, facts):
        raw = self.llm.invoke(self.messages(
            PROMPTS[role] + " Відповідай українською, до 55 слів. Використовуй лише надані факти.",
            query + "\nДані інструментів\n" + facts))
        self.account(role, raw)
        return output_guardrail(raw.content)[0]


def parameters(name, query):
    q = query.lower().replace(",", ".")
    game = "quantum_vortex" if re.search(r"quantum[ _]vortex", q) else "marble_out"
    if name == "retention":
        country = re.search(r"\b(us|br|de)\b", q)
        return dict(game_id=game, country=country[1].upper() if country else "US",
                    platform="ios" if "ios" in q else "android")
    if name == "funnel":
        match = re.search(r"(\d+)\s*[-–—]\s*(\d+)", q)
        start, end = map(int, match.groups()) if match else (1, 10)
        return dict(game_id=game, start_level=start, end_level=end)
    if name == "economics":
        def number(label):
            match = re.search(label + r"[\s$:=]*(-?\d+(?:\.\d+)?)", q)
            if not match:
                raise ValueError("Вкажіть CPI та ARPU D7")
            return float(match[1])
        return dict(cpi=number("cpi"), arpu_d7=number(r"arpu(?:\s*d7)?"))
    if name == RISK:
        match = re.fullmatch(r"зміни бюджет ua_us_ios_01 до (\d{1,4}) usd(?: на день)?[.!]?", q.strip())
        if not match:
            raise ValueError("Уточніть кампанію й цільовий бюджет")
        return V_AdjustBudgetInput(campaign_id="UA_US_IOS_01", new_daily_budget_usd=int(match[1]),
                                   reason="Запит оператора LiveOps").model_dump()
    return {"query": query[:400]}


def lookup(query):
    # Після невдалого пошуку уточнюємо лише відомі синоніми.
    if re.search("програш|адаптивн", query, re.I):
        return "DDA"
    if re.search("втрачаємо гравців", query, re.I):
        return "churn"
    return None
