"""Модель даних оголошення про оренду квартири.

Містить незмінний dataclass :class:`Home`, який заповнюють парсери (наприклад, OLX) і який
зберігається в MongoDB разом із текстовими фрагментами та векторами.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Home:
    """Незмінне представлення одного оголошення про оренду квартири.

    :ivar name: Назва (заголовок) оголошення.
    :ivar city: Місто, в якому розташована квартира.
    :ivar district: Район міста.
    :ivar price: Ціна оренди.
    :ivar photo_ulr: URL головного фото оголошення (назва поля історично написана як ``photo_ulr``).
    :ivar area: Загальна площа квартири, м².
    :ivar rooms: Кількість кімнат.
    :ivar floor: Поверх, на якому розташована квартира.
    :ivar total_floors: Загальна кількість поверхів у будинку.
    :ivar url: Посилання на сторінку оголошення.
    :ivar currency: Валюта ціни (``UAH``, ``$`` або ``€``).
    :ivar kitchen_area: Площа кухні, м², або ``None``, якщо не вказано.
    :ivar building_type: Тип будинку (наприклад, новобудова, хрущовка) або ``None``.
    :ivar wall_type: Тип стін (цегла, панель тощо) або ``None``.
    :ivar heating: Тип опалення або ``None``.
    :ivar layout: Планування квартири або ``None``.
    :ivar bathroom: Тип санвузла (роздільний, суміщений тощо) або ``None``.
    :ivar pets_allowed: Чи дозволено проживання з тваринами; ``None``, якщо не вказано.
    :ivar no_commission: ``True``, якщо оренда без комісії.
    :ivar is_owner: ``True``, якщо оголошення від власника (приватної особи), ``False`` — від агентства/бізнесу.
    :ivar description: Повний текстовий опис оголошення або ``None``.
    :ivar raw_file_path: Шлях до збереженого на диску оригінального HTML-файлу оголошення або ``None``.
    """

    name: str
    city: str
    district: str
    price: int | float
    photo_ulr: str
    area: int | float
    rooms: int
    floor: int
    total_floors: int
    url: str = ""
    currency: str = "UAH"
    kitchen_area: int | float | None = None
    building_type: str | None = None
    wall_type: str | None = None
    heating: str | None = None
    layout: str | None = None
    bathroom: str | None = None
    pets_allowed: bool | None = None
    no_commission: bool = False
    is_owner: bool = True
    description: str | None = None
    raw_file_path: str | None = None

    def to_full_text(self) -> str:
        """Формує повний текстовий вміст оголошення з усіх характеристик та опису.

        Результат використовується для збереження в БД та векторизації (розбиття на фрагменти й обчислення embeddings).

        :return: Багаторядковий текст з назвою, локацією, ціною, параметрами квартири, посиланнями та описом.
        """
        commission_str = "Без комісії" if self.no_commission else "Можлива комісія"
        owner_str = "Від власника" if self.is_owner else "Агентство / Бізнес"
        pets_str = "Дозволено з тваринами" if self.pets_allowed else ("Тварини не вказані / заборонені" if self.pets_allowed is None else "Без тварин")

        parts = [
            f"Назва: {self.name}",
            f"Місто: {self.city}, Район: {self.district}",
            f"Ціна: {self.price} {self.currency} ({commission_str}, {owner_str})",
            f"Кімнат: {self.rooms}, Площа загальна: {self.area} м², Площа кухні: {self.kitchen_area or 'не вказано'} м²",
            f"Поверх: {self.floor} з {self.total_floors}",
            f"Тип будинку: {self.building_type or 'не вказано'}, Тип стін: {self.wall_type or 'не вказано'}",
            f"Опалення: {self.heating or 'не вказано'}, Планування: {self.layout or 'не вказано'}, Санвузол: {self.bathroom or 'не вказано'}",
            f"Домашні улюбленці: {pets_str}",
            f"Посилання на оголошення: {self.url}",
            f"Посилання на фото: {self.photo_ulr}",
            f"Опис:\n{self.description or 'Опис відсутній'}",
        ]
        return "\n".join(parts)