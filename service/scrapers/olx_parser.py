import json
import re
from urllib.parse import urlencode, urljoin
from bs4 import BeautifulSoup

from models.home import Home
from service.scrapers.abstract_parser import AbstractParser


class OlxParser(AbstractParser):
    """Парсер оголошень довгострокової оренди квартир з OLX.ua."""

    base_url: str = "https://www.olx.ua"

    CITY_SLUGS: dict[str, str] = {
        "львів": "lvov",
        "lviv": "lvov",
        "lvov": "lvov",
        "київ": "kiev",
        "kyiv": "kiev",
        "kiev": "kiev",
        "одеса": "odessa",
        "odesa": "odessa",
        "odessa": "odessa",
        "харків": "kharkov",
        "kharkiv": "kharkov",
        "дніпро": "dnepr",
        "dnipro": "dnepr",
        "вінниця": "vinnitsa",
        "івано-франківськ": "ivano-frankovsk",
        "тернопіль": "ternopol",
        "ужгород": "uzhgorod",
        "луцьк": "lutsk",
        "рівне": "rovno",
        "чернівці": "chernovtsy",
        "хмельницький": "khmelnitskiy",
        "полтава": "poltava",
        "житомир": "zhitomir",
        "черкаси": "cherkassy",
    }

    def __init__(
        self,
        category_path: str = "/d/uk/nedvizhimost/kvartiry/dolgosrochnaya-arenda-kvartir",
        currency: str = "UAH",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.category_path = category_path.rstrip("/")
        self.currency = currency

    def _resolve_city_slug(self, city: str) -> str:
        clean_city = city.strip().lower()
        return self.CITY_SLUGS.get(clean_city, clean_city)

    def _build_search_url(
        self, city: str, price_from: int, price_to: int, page: int = 1
    ) -> str:
        city_slug = self._resolve_city_slug(city)
        params: dict[str, str | int] = {
            "currency": self.currency,
            "search[filter_float_price:from]": price_from,
            "search[filter_float_price:to]": price_to,
        }
        if page > 1:
            params["page"] = page

        query = urlencode(params)
        return f"{self.base_url}{self.category_path}/{city_slug}/?{query}"

    def _parse_listing_urls(self, search_html: str) -> list[str]:
        soup = BeautifulSoup(search_html, "lxml")
        urls: list[str] = []

        for card in soup.select('[data-cy="l-card"]'):
            link_tag = card.find("a", href=True)
            if not link_tag:
                continue
            href = link_tag["href"].split("?")[0]
            if "/obyavlenie/" in href:
                full_url = urljoin(self.base_url, href)
                if full_url not in urls:
                    urls.append(full_url)

        return urls

    @staticmethod
    def _extract_number(text: str) -> int | float:
        """Витягує перше число (ціле або дробове) з рядка, ігноруючи пробіли між розрядами."""
        cleaned = text.replace("\xa0", "").replace(" ", "").replace(",", ".")
        match = re.search(r"\d+(?:\.\d+)?", cleaned)
        if not match:
            return 0
        val = float(match.group(0))
        return int(val) if val.is_integer() else val

    def _parse_home_detail(self, detail_html: str, url: str) -> Home:
        soup = BeautifulSoup(detail_html, "lxml")

        # 1. Назва оголошення
        title_el = soup.find(attrs={"data-testid": "offer_title"})
        name = title_el.get_text(strip=True) if title_el else ""

        # 2. Ціна та валюта
        price: int | float = 0
        currency = "UAH"
        price_el = soup.find(attrs={"data-testid": "ad-price-container"})
        if price_el:
            price_text = price_el.get_text(" ", strip=True)
            price = self._extract_number(price_text)
            if "$" in price_text:
                currency = "$"
            elif "€" in price_text:
                currency = "€"
            elif "грн" in price_text.lower():
                currency = "UAH"

        # 3. Місто та район із хлібних крихт (breadcrumbs)
        city = ""
        district = ""
        breadcrumbs = soup.select('[data-testid="breadcrumbs"] li')
        for crumb in breadcrumbs:
            text = crumb.get_text(strip=True)
            if " - " in text:
                part = text.split(" - ")[-1].strip()
                if "область" in part.lower():
                    continue
                if not city:
                    city = part
                else:
                    district = part

        # Резервне витягнення з JSON-LD, якщо чогось бракує
        ld_script = soup.find("script", attrs={"type": "application/ld+json"})
        if ld_script and ld_script.string:
            try:
                ld_data = json.loads(ld_script.string)
                if not name:
                    name = ld_data.get("name", "")
                offers = ld_data.get("offers", {})
                if not district:
                    district = offers.get("areaServed", {}).get("name", "")
            except json.JSONDecodeError:
                pass

        # 4. Головне фото
        photo_url = ""
        photo_el = soup.select_one('[data-testid="ad-photo"] img')
        if photo_el and photo_el.get("src"):
            photo_url = photo_el["src"]
        else:
            og_img = soup.find("meta", attrs={"property": "og:image"})
            if og_img and og_img.get("content"):
                photo_url = og_img["content"]

        # 5. Опис
        desc_el = soup.find(attrs={"data-testid": "ad_description"})
        description = None
        if desc_el:
            raw_desc = desc_el.get_text("\n", strip=True)
            description = re.sub(r"^Опис\s*\n?", "", raw_desc).strip()

        # 6. Параметри квартири (data-testid="ad-parameters-container")
        area: int | float = 0
        kitchen_area: int | float | None = None
        rooms: int = 0
        floor: int = 0
        total_floors: int = 0
        building_type: str | None = None
        wall_type: str | None = None
        heating: str | None = None
        layout: str | None = None
        bathroom: str | None = None
        pets_allowed: bool | None = None
        no_commission: bool = False
        is_owner: bool = True

        params_container = soup.find(attrs={"data-testid": "ad-parameters-container"})
        if params_container:
            for p in params_container.find_all("p"):
                param_text = p.get_text(strip=True)
                lower_text = param_text.lower()

                if lower_text == "без комісії":
                    no_commission = True
                    continue
                if lower_text == "бізнес":
                    is_owner = False
                    continue
                if lower_text in ("приватна особа", "власник"):
                    is_owner = True
                    continue

                if ":" not in param_text:
                    continue

                key, val = [part.strip() for part in param_text.split(":", 1)]
                key_lower = key.lower()

                if "загальна площа" in key_lower:
                    area = self._extract_number(val)
                elif "площа кухні" in key_lower:
                    kitchen_area = self._extract_number(val)
                elif "кількість кімнат" in key_lower:
                    rooms = int(self._extract_number(val))
                elif key_lower == "поверх":
                    floor = int(self._extract_number(val))
                elif "поверховість" in key_lower:
                    total_floors = int(self._extract_number(val))
                elif "тип будинку" in key_lower:
                    building_type = val
                elif "тип стін" in key_lower:
                    wall_type = val
                elif "опалення" in key_lower:
                    heating = val
                elif "планування" in key_lower:
                    layout = val
                elif "санвузол" in key_lower or "cанвузол" in key_lower:
                    bathroom = val
                elif "домашні улюбленці" in key_lower:
                    pets_allowed = not ("ні" in val.lower() or "нет" in val.lower())

        # Якщо в описі явно вказано "Власник", уточнюємо прапорець is_owner
        if "власник" in name.lower() or (description and "власник" in description.lower()[:50]):
            is_owner = True

        return Home(
            name=name,
            city=city,
            district=district,
            price=price,
            photo_ulr=photo_url,
            area=area,
            rooms=rooms,
            floor=floor,
            total_floors=total_floors,
            url=url,
            currency=currency,
            kitchen_area=kitchen_area,
            building_type=building_type,
            wall_type=wall_type,
            heating=heating,
            layout=layout,
            bathroom=bathroom,
            pets_allowed=pets_allowed,
            no_commission=no_commission,
            is_owner=is_owner,
            description=description,
        )
