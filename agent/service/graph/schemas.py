"""
Pydantic-схеми структурованих відповідей моделей у графі агента нерухомості.

Використовуються з ``with_structured_output``: описи полів (``Field(description=...)``) передаються моделі як схема.
"""
from pydantic import BaseModel, Field


class SearchParams(BaseModel):
    """
    Параметри для оновлення даних з OLX, витягнуті з запиту користувача.

    :ivar city: Місто українською (напр. 'Львів') або None, якщо не вказано.
    :ivar price_from: Мінімальна ціна, грн.
    :ivar price_to: Максимальна ціна, грн.
    :ivar district: Район, якщо вказано.
    :ivar rooms: Допустима кількість кімнат, напр. [1, 2].
    :ivar floor_from: Мінімальний поверх.
    :ivar no_commission: Тільки оголошення без комісії.
    :ivar pets_allowed: Тільки оголошення, де можна з тваринами.
    """
    city: str | None = Field(default=None, description="Місто українською, напр. 'Львів'. null, якщо не вказано")
    price_from: int = Field(default=0, description="Мінімальна ціна, грн")
    price_to: int = Field(default=100000, description="Максимальна ціна, грн")
    district: str | None = Field(default=None, description="Район, якщо вказано")
    rooms: list[int] | None = Field(default=None, description="Кількість кімнат, напр. [1, 2]")
    floor_from: int | None = Field(default=None, description="Мінімальний поверх")
    no_commission: bool = Field(default=False, description="Тільки без комісії")
    pets_allowed: bool = Field(default=False, description="Можна з тваринами")


class Decomposition(BaseModel):
    """
    Декомпозиція складного запиту на простіші підзапити.

    :ivar sub_queries: 2-5 простих самодостатніх підзапитів.
    """
    sub_queries: list[str] = Field(description="2-5 простих самодостатніх підзапитів")


class Evaluation(BaseModel):
    """
    Оцінка повноти та якості відповідей на підзапити.

    :ivar score: Оцінка 0-100 того, наскільки відповіді покривають запит користувача.
    :ivar reasoning: Коротке обґрунтування оцінки.
    :ivar missing_aspects: Аспекти запиту, які не розкрито.
    """
    score: int = Field(ge=0, le=100, description="Оцінка 0-100 того, наскільки відповіді покривають запит користувача")
    reasoning: str = Field(description="Коротке обґрунтування оцінки")
    missing_aspects: list[str] = Field(default_factory=list, description="Аспекти запиту, які не розкрито")


class Clarification(BaseModel):
    """
    Уточнюючі запити для наступної ітерації.

    :ivar queries: 1-3 нових уточнюючих запити для пошуку.
    """
    queries: list[str] = Field(description="1-3 нових уточнюючих запити для пошуку")


class HallucinationCheck(BaseModel):
    """
    Результат перевірки фінальної відповіді на галюцинації та несуперечливість.

    :ivar consistent: True, якщо відповідь повністю підтверджується контекстом і не суперечить йому.
    :ivar score: Ступінь обґрунтованості відповіді контекстом, 0-100.
    :ivar issues: Конкретні твердження з відповіді, яких немає в контексті або які йому суперечать.
    """
    consistent: bool = Field(description="true, якщо відповідь повністю підтверджується контекстом і не суперечить йому")
    score: int = Field(ge=0, le=100, description="Ступінь обґрунтованості відповіді контекстом, 0-100")
    issues: list[str] = Field(
        default_factory=list,
        description="Конкретні твердження з відповіді, яких немає в контексті або які йому суперечать",
    )
