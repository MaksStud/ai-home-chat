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