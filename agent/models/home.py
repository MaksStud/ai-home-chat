from dataclasses import dataclass


@dataclass(frozen=True)
class Home:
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
        """Формує повний текстовий вміст оголошення з усіх характеристик та опису для збереження в БД та векторизації."""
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