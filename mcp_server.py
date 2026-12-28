# П'ять операцій із синтетичними даними. Запуск за замовчуванням лише для читання.
import os
from typing import Literal

from mcp.server.fastmcp import FastMCP
from pydantic import ValidationError
import tools_legacy as legacy

mcp = FastMCP("LiveOps", log_level="WARNING")
Game = Literal["marble_out", "quantum_vortex"]


def checked(tool, arguments):
    try:
        value = tool.invoke(arguments)
    except (ValidationError, ValueError, KeyError) as exc:
        raise ValueError("Перевірте аргументи та допустимі межі показників") from exc
    if value.startswith("Помилка"):
        raise ValueError(value)
    return value


@mcp.tool()
def retention(game_id: Game, country: str = "US", platform: Literal["ios", "android"] = "android") -> str:
    (
        "Прочитати інстали та відсотки D1/D3/D7 для однієї когорти. Вкажіть гру, дволітерний код "
        "країни й платформу. Для відсутньої країни повертається помилка, без підстановки середніх."
    )
    return checked(legacy.get_cohort_retention, locals())


@mcp.tool()
def funnel(game_id: Game, start_level: int = 1, end_level: int = 10) -> str:
    (
        "Порівняти частку перемог і відтік на рівнях від start_level до end_level включно. "
        "Межі від 1 до 500. Висновок про максимум стосується лише наявних у вибірці рівнів."
    )
    return checked(legacy.analyze_level_funnel, locals())


@mcp.tool()
def economics(cpi: float, arpu_d7: float, ltv_multiplier: float = 2.5) -> str:
    (
        "Оцінити ROAS D7 і прогноз окупності. CPI та ARPU у доларах, множник від 1 до 10. "
        "CPI має бути додатним. Результат є розрахунком і сам не змінює бюджет."
    )
    return checked(legacy.calculate_unit_economics, locals())


@mcp.tool()
def search_knowledge(query: str) -> str:
    (
        "Знайти навчальні правила LiveOps за запитом довжиною 2–400 символів. "
        "Повертає посилання KB та текст, або повідомлення про відсутність збігів."
    )
    return checked(legacy.search_knowledge, locals())


@mcp.tool()
def adjust_ua_budget(campaign_id: Literal["UA_US_IOS_01"], new_daily_budget_usd: int, reason: str) -> str:
    (
        "Ризикова симуляція зміни денного бюджету тестової кампанії зі 100 USD до 10–130 USD. "
        "Потрібні ціла сума, причина та окреме разове схвалення саме цих полів. Реальна мережа відсутня."
    )
    request = legacy.V_AdjustBudgetInput(**locals())
    allowed = os.environ.pop("APPROVED_DEMO", None)
    if allowed != request.model_dump_json():
        raise ValueError("Немає погодження цієї зміни")
    return f"СИМУЛЯЦІЯ {campaign_id} | 100 → {new_daily_budget_usd} USD/день | {reason}"


@mcp.resource("liveops://games")
def games() -> str:
    "Каталог доступних ігор та країн для перевірки наявності когорти перед запитом."
    return "\n".join(f"{game} — {', '.join(data)}" for game, data in legacy.MOCK_RETENTION_DB.items())


@mcp.resource("liveops://limits")
def limits() -> str:
    "Прочитати обмеження навчальної кампанії та правила погодження зміни бюджету."
    return "UA_US_IOS_01 • 100 USD/день • межі 10–130 USD • обов’язкове підтвердження оператором"


@mcp.prompt()
def analyst_reply(game: str, topic: str) -> str:
    "Задати структуру відповіді для однієї гри і теми аналізу з відокремленням прогнозу."
    return f"Гра {game}. Тема {topic}. Подай факт з одиницями, окремо прогноз, джерело й наступну перевірку."


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    mcp.run(transport="stdio")


