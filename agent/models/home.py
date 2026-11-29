from dataclasses import dataclass


@dataclass(frozen=True)
class Home:
    """Оголошення про оренду квартири.

    Поле ``photo_ulr`` зберігає історичне написання, бо його використовують збережені документи.
    """

    name: str
    city: str
    district: str
    price: int | float
    photo_ulr: str
    url: str
    currency: str = "UAH"
    area: int | float = 0
    rooms: int = 0
    floor: int = 0
    total_floors: int = 0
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
        """Подає оголошення звичайним текстом для збереження та векторизації.

        :returns: Багаторядковий текст з назвою, локацією, ціною, параметрами, посиланнями та описом.
        """
        commission = "Без комісії" if self.no_commission else "Можлива комісія"
        owner = "Від власника" if self.is_owner else "Агентство / Бізнес"
        pets = {True: "Дозволено з тваринами", False: "Без тварин", None: "Не вказано"}[self.pets_allowed]
        lines = [
            f"Назва: {self.name}",
            f"Місто: {self.city}, Район: {self.district}",
            f"Ціна: {self.price} {self.currency} ({commission}, {owner})",
            f"Кімнат: {self.rooms}, Площа загальна: {self.area} м², Площа кухні: {self.kitchen_area or 'не вказано'} м²",
            f"Поверх: {self.floor} з {self.total_floors}",
            f"Тип будинку: {self.building_type or 'не вказано'}, Тип стін: {self.wall_type or 'не вказано'}",
            f"Опалення: {self.heating or 'не вказано'}, Планування: {self.layout or 'не вказано'}, "
            f"Санвузол: {self.bathroom or 'не вказано'}",
            f"Домашні улюбленці: {pets}",
            f"Посилання на оголошення: {self.url}",
            f"Посилання на фото: {self.photo_ulr}",
            f"Опис:\n{self.description or 'Опис відсутній'}",
        ]
        return "\n".join(lines)
