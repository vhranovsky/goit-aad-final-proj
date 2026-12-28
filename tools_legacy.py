# Інструменти (tools) для Game Analytics & LiveOps агента з Pydantic v2 валідацією.
# Перевикористано інструменти з ДЗ1 + додано ризиковий інструмент adjust_ua_budget для HITL.

from typing import Literal
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# Тест-база даних для демонстрації
MOCK_RETENTION_DB = {
    "marble_out": {
        "US": {"android": {"installs": 12400, "d1": 42.5, "d3": 24.1, "d7": 14.8},
               "ios": {"installs": 9800, "d1": 46.0, "d3": 27.3, "d7": 17.2}},
        "BR": {"android": {"installs": 25000, "d1": 36.2, "d3": 18.5, "d7": 10.1},
               "ios": {"installs": 4200, "d1": 39.0, "d3": 20.4, "d7": 11.8}},
    },
    "quantum_vortex": {
        "US": {"android": {"installs": 8100, "d1": 38.0, "d3": 21.0, "d7": 13.5},
               "ios": {"installs": 11200, "d1": 44.5, "d3": 26.8, "d7": 18.0}},
        "DE": {"android": {"installs": 5400, "d1": 40.1, "d3": 22.9, "d7": 14.0},
               "ios": {"installs": 6100, "d1": 43.2, "d3": 25.0, "d7": 16.4}},
    },
}

MOCK_FUNNEL_DB = {
    "marble_out": {
        1: {"win_rate": 96.0, "churn_rate": 2.1},
        2: {"win_rate": 92.5, "churn_rate": 3.0},
        3: {"win_rate": 88.0, "churn_rate": 4.2},
        4: {"win_rate": 81.0, "churn_rate": 5.8},
        5: {"win_rate": 41.5, "churn_rate": 19.4},  # Явний bottleneck
        6: {"win_rate": 74.0, "churn_rate": 6.1},
        7: {"win_rate": 68.5, "churn_rate": 7.5},
        8: {"win_rate": 65.0, "churn_rate": 8.0},
        9: {"win_rate": 59.0, "churn_rate": 9.2},
        10: {"win_rate": 52.0, "churn_rate": 11.5},
    },
    "quantum_vortex": {
        1: {"win_rate": 98.0, "churn_rate": 1.5},
        2: {"win_rate": 94.0, "churn_rate": 2.2},
        3: {"win_rate": 89.0, "churn_rate": 3.8},
        4: {"win_rate": 85.0, "churn_rate": 4.5},
        5: {"win_rate": 79.0, "churn_rate": 5.1},
    },
}

# Tool 1: Retention
class V_RetentionInput(BaseModel):
    "Параметри для запиту когортного retention гри."
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid", allow_inf_nan=False)

    game_id: str = Field(
        description='Ідентифікатор гри (наприклад, "marble_out" або "quantum_vortex").'
    )
    country: str = Field(
        default="US",
        description='ISO-код країни з 2 літер (наприклад, "US", "BR", "DE").',
    )
    platform: Literal["android", "ios"] = Field(
        default="android",
        description='Платформа користувачів: "android" або "ios".',
    )

    @field_validator("game_id")
    @classmethod
    def validate_game_id(cls, v: str) -> str:
        if len(v) < 3:
            raise ValueError("game_id має містити щонайменше 3 символи.")
        return v.lower()

    @field_validator("country")
    @classmethod
    def validate_country(cls, v: str) -> str:
        v = v.upper()
        if len(v) != 2 or not v.isalpha():
            raise ValueError("country має бути коректним 2-літерним ISO-кодом (наприклад, US, BR, DE).")
        return v


@tool(args_schema=V_RetentionInput)
def get_cohort_retention(game_id: str, country: str = "US", platform: str = "android") -> str:
    (
        "Отримати метрики когортного утримання (D1, D3, D7 Retention) та кількість інсталів.\n\n"
        "Використовуйте цей інструмент, коли потрібно перевірити утримання гравців (retention), "
        "порівняти платформи (Android vs iOS) або країни для конкретної гри. "
        'Приклад: get_cohort_retention(game_id="marble_out", country="US", platform="ios").'
    )
    game = MOCK_RETENTION_DB.get(game_id)
    if not game:
        return f"Помилка: гру '{game_id}' не знайдено. Доступні ігри: {list(MOCK_RETENTION_DB.keys())}."
    geo = game.get(country)
    if not geo:
        return f"Помилка: немає даних для країни '{country}' у грі '{game_id}'. Доступні: {list(game.keys())}."
    stats = geo[platform]
    return (
        f"Гра: {game_id} | Країна: {country} | Платформа: {platform} | "
        f"Installs: {stats['installs']}, D1: {stats['d1']}%, D3: {stats['d3']}%, D7: {stats['d7']}%"
    )


# Tool 2: Калькулятор Unit Economics (LTV / ROAS)
class V_UnitEconomicsInput(BaseModel):
    "Параметри для розрахунку юніт-економіки UA-кампанії."
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid", allow_inf_nan=False)

    cpi: float = Field(description="Cost Per Install у USD (строго більше 0, наприклад 1.85).")
    arpu_d7: float = Field(description="Average Revenue Per User за перші 7 днів у USD (>= 0).")
    ltv_multiplier: float = Field(
        default=2.5,
        description="Коефіцієнт масштабування ARPU D7 до прогнозованого LTV (від 1.0 до 10.0).",
    )

    @field_validator("cpi")
    @classmethod
    def validate_cpi(cls, v: float) -> float:
        if v <= 0 or v > 100:
            raise ValueError("CPI має бути в межах (0, 100] USD.")
        return v

    @field_validator("arpu_d7")
    @classmethod
    def validate_arpu(cls, v: float) -> float:
        if v < 0:
            raise ValueError("arpu_d7 не може бути від'ємним.")
        return v

    @field_validator("ltv_multiplier")
    @classmethod
    def validate_multiplier(cls, v: float) -> float:
        if not 1.0 <= v <= 10.0:
            raise ValueError("ltv_multiplier має бути в діапазоні від 1.0 до 10.0.")
        return v


@tool(args_schema=V_UnitEconomicsInput)
def calculate_unit_economics(cpi: float, arpu_d7: float, ltv_multiplier: float = 2.5) -> str:
    (
        "Розрахувати ROAS D7, прогнозований LTV, маржу та статус окупності UA-трафіку.\n\n"
        "Використовуйте цей інструмент, коли потрібно оцінити прибутковість закупівлі трафіку, "
        "порахувати ROAS, LTV або прийняти рішення про масштабування UA-кампанії."
    )
    roas_d7 = (arpu_d7 / cpi) * 100
    projected_ltv = arpu_d7 * ltv_multiplier
    projected_roas = (projected_ltv / cpi) * 100
    net_margin = projected_ltv - cpi
    verdict = "SCALE (окупна)" if projected_roas >= 120 else ("OPTIMIZE (на межі)" if projected_roas >= 95 else "STOP (збиткова)")

    return (
        f"CPI: ${cpi:.2f} | ARPU D7: ${arpu_d7:.2f} | ROAS D7: {roas_d7:.1f}% | "
        f"Projected LTV (x{ltv_multiplier}): ${projected_ltv:.2f} | "
        f"Projected ROAS: {projected_roas:.1f}% | Net Margin: ${net_margin:.2f} | Вердикт: {verdict}"
    )


# Tool 3: Аналіз воронки рівнів (Level Funnel)
class V_LevelFunnelInput(BaseModel):
    "Параметри для аналізу win-rate та відтоку (churn) по рівнях."
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid", allow_inf_nan=False)

    game_id: str = Field(description='Ідентифікатор гри (наприклад, "marble_out" або "quantum_vortex").')
    start_level: int = Field(default=1, description="Початковий рівень діапазону (>= 1).")
    end_level: int = Field(default=10, description="Кінцевий рівень діапазону (<= 500).")

    @field_validator("start_level", "end_level")
    @classmethod
    def validate_level_bounds(cls, v: int) -> int:
        if not 1 <= v <= 500:
            raise ValueError("Номер рівня має бути в межах від 1 до 500.")
        return v

    @model_validator(mode="after")
    def validate_range(self) -> "V_LevelFunnelInput":
        if self.end_level < self.start_level:
            raise ValueError("end_level не може бути меншим за start_level.")
        return self


@tool(args_schema=V_LevelFunnelInput)
def analyze_level_funnel(game_id: str, start_level: int = 1, end_level: int = 10) -> str:
    (
        "Проаналізувати win-rate та churn-rate по рівнях для пошуку проблемних рівнів (bottlenecks).\n\n"
        "Використовуйте цей інструмент, коли потрібно знайти, на якому рівні гравці відвалюються "
        "найбільше або де занадто низький win-rate."
    )
    funnel = MOCK_FUNNEL_DB.get(game_id.lower())
    if not funnel:
        return f"Помилка: воронку для гри '{game_id}' не знайдено."

    lines = []
    worst_lvl, max_churn = None, -1.0
    for lvl in range(start_level, end_level + 1):
        if lvl in funnel:
            wr = funnel[lvl]["win_rate"]
            ch = funnel[lvl]["churn_rate"]
            lines.append(f"Lvl {lvl}: win_rate={wr}%, churn={ch}%")
            if ch > max_churn:
                max_churn = ch
                worst_lvl = lvl

    if not lines:
        return f"Немає даних для рівнів {start_level}-{end_level} у грі '{game_id}'."

    return (
        f"Воронка {game_id} (рівні {start_level}-{end_level}): "
        + "; ".join(lines)
        + f". Найбільший відтік: Lvl {worst_lvl} (churn={max_churn}%)."
    )


class V_AdjustBudgetInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid", allow_inf_nan=False)
    campaign_id: Literal["UA_US_IOS_01"] = Field(description='ID рекламної кампанії (наприклад, "UA_US_IOS_01").')
    new_daily_budget_usd: int = Field(description="Новий денний бюджет у USD (від 10 до 130).")
    reason: str = Field(description="Коротке обґрунтування зміни бюджету.")

    @field_validator("new_daily_budget_usd")
    @classmethod
    def validate_budget(cls, v: int) -> int:
        if not 10 <= v <= 130:
            raise ValueError("Денний бюджет має бути в межах $10 - $130.")
        return v





KNOWLEDGE_DOCS = [
    "Бенчмарки Retention для казуальних puzzle-ігор (Tier-1, US): хороший D1 становить 40-45%, D7 — 14-18%, D30 — 5-7%. Якщо D1 нижче 35%, проблема зазвичай у туторіалі або перших 5 рівнях.",
    "Правило виявлення bottleneck-рівнів: якщо на рівні win-rate падає нижче 50% на ранніх етапах (рівні 1-15), а churn-rate перевищує 12%, рівень потребує негайного ребалансу (додати ходи або спростити генерацію).",
    "Рекомендації щодо рекламної монетизації (Hybrid-casual): оптимальне співвідношення Rewarded Video до Interstitial становить 1:1.5. Показ Interstitial раніше 3-го рівня погіршує D1 Retention на 4-6%.",
    "Політика масштабування UA-бюджетів: дозволяється збільшувати денний бюджет кампанії не більше ніж на 20-30% раз на 48 годин, щоб не зламати алгоритм оптимізації рекламної мережі (learning phase).",
    "Критерії зупинки UA-кампанії: якщо прогнозований ROAS нижче 95% після 7 днів тестування та мінімум 500 інсталів, кампанію потрібно зупинити або змінити креативи.",
    "Локальні Push-сповіщення для утримання: найвищий CTR мають персоналізовані нагадування через 24 години після останньої сесії з акцентом на незавершений прогрес або щоденну нагороду.",
    "Динамічна складність (DDA): після 3 поспіль поразок на одному рівні рекомендується непомітно активувати режим допомоги (більш сприятливий спавн елементів), що знижує відтік на 15-20%.",
    "Порівняння Tier-1 (US, DE) та Tier-3 (BR, IN): у Бразилії CPI зазвичай у 4-6 разів нижчий, ніж у США, але eCPM та ARPU також нижчі у 3-5 разів. Для Tier-3 критично оптимізувати обсяг трафіку та вагу APK.",
    "Soft Launch стратегія: перший етап тестує технічну стабільність і D1/D7 Retention у дешевих країнах (Філіппіни, Польща), другий етап перевіряє монетизацію та ROAS у Tier-1 (США, Канада, Велика Британія).",
    "Управління бустерами в puzzle-іграх: безкоштовна видача 1-2 бустерів у перших 10 рівнях навчає гравця їхній цінності та підвищує конверсію в IAP та перегляд Rewarded Video на пізніх рівнях.",
]


# Компактний словник ознак для українських форм та англійських синонімів.
# Векторизація відбувається локально, без завантаження моделі при запуску.
import re
from functools import lru_cache
from pathlib import Path

TOPICS = [
    r"retention|утриман|d[137]|бенчмарк",
    r"відтік|відто|ворон|рівн|рівен|churn|bottleneck|win.rate|баланс",
    r"монетизац|interstitial|rewarded|реклам",
    r"масштаб|бюджет|budget",
    r"roas|зупин|окупн",
    r"push|сповіще",
    r"dda|пораз|складн",
    r"tier|бразил|cpi",
    r"soft.launch|запуск",
    r"бустер|booster",
]


def vector(text: str) -> list[float]:
    return [float(bool(re.search(p, text, re.I))) for p in TOPICS]


@lru_cache(maxsize=1)
def collection():
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(
        path=str(Path(__file__).with_name("chroma_db")),
        settings=Settings(anonymized_telemetry=False),
    )
    db = client.get_or_create_collection("liveops", embedding_function=None,
                                         metadata={"hnsw:space": "cosine"})
    # Кожна навчальна картка має одну головну тему.
    db.upsert(ids=[f"KB-{i+1:02}" for i in range(len(TOPICS))],
              embeddings=[[float(i == j) for j in range(len(TOPICS))] for i in range(len(TOPICS))],
              documents=KNOWLEDGE_DOCS)
    return db


class V_Query(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=2, max_length=400)


@tool(args_schema=V_Query)
def search_knowledge(query: str) -> str:
    "Знайти до трьох релевантних правил у навчальній базі LiveOps. Повертає ID джерел."
    features = vector(query)
    if not any(features):
        return "Немає збігів"
    result = collection().query(query_embeddings=[features], n_results=min(3, int(sum(features))))
    return "\n".join(f"[{key}] {doc}" for key, doc in zip(result["ids"][0], result["documents"][0]))

