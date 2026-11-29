"""Market News sem API key: calendário público Forex Factory + notícias RSS.
Fontes externas somente para leitura. Sem dados inventados e sem dependência de FMP.
O calendário público do Forex Factory é consultado no máximo uma vez por hora
(respeitando o limite publicado pelo provedor) e notícias RSS são armazenadas em cache.
"""
from __future__ import annotations

import json
import os
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
NEWS_FEEDS = [
    ("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
    ("MarketWatch", "https://feeds.marketwatch.com/marketwatch/topstories"),
    ("Google Notícias - Forex", "https://news.google.com/rss/search?q=forex+OR+foreign+exchange+OR+currency+markets&hl=pt-BR&gl=BR&ceid=BR:pt-419"),
    ("Google Notícias - Economia", "https://news.google.com/rss/search?q=economic+data+OR+central+bank+OR+interest+rates+OR+inflation&hl=pt-BR&gl=BR&ceid=BR:pt-419"),
]
PAIR_CURRENCIES = {
    "EURUSD": {"EUR", "USD"}, "GBPUSD": {"GBP", "USD"},
    "USDJPY": {"USD", "JPY"}, "AUDUSD": {"AUD", "USD"},
    "USDCAD": {"USD", "CAD"}, "USDCHF": {"USD", "CHF"},
    "NZDUSD": {"NZD", "USD"}, "EURJPY": {"EUR", "JPY"},
    "EURGBP": {"EUR", "GBP"}, "GBPJPY": {"GBP", "JPY"},
}
_CACHE: dict[str, tuple[float, dict]] = {}
_CALENDAR_CACHE: tuple[float, list] | None = None
NEWS_CACHE_SECONDS = 600
CALENDAR_CACHE_SECONDS = 3600
_TRANSLATION_CACHE: dict[str, str] = {}
_TRANSLATION_CACHE_LIMIT = 2000


def _translate_pt(value: str) -> str:
    """Traduz texto externo para pt-BR sem bloquear o feed se o tradutor falhar."""
    original = _text(value)
    if not original:
        return original
    cached = _TRANSLATION_CACHE.get(original)
    if cached:
        return cached
    try:
        url = (
            "https://translate.googleapis.com/translate_a/single"
            "?client=gtx&sl=auto&tl=pt&dt=t&q=" + quote_plus(original[:1800])
        )
        payload = json.loads(_fetch(url, timeout=4).decode("utf-8"))
        translated = "".join(
            part[0] for part in (payload[0] or []) if part and part[0]
        ).strip()
        result = translated or original
    except Exception:
        result = original
    if len(_TRANSLATION_CACHE) >= _TRANSLATION_CACHE_LIMIT:
        _TRANSLATION_CACHE.clear()
    _TRANSLATION_CACHE[original] = result
    return result


def _translate_items(items: list[dict]) -> list[dict]:
    """Traduz manchetes/resumos e eventos em paralelo; mantém original se falhar."""
    jobs = []
    for item in items[:25]:
        title = _text(item.get("title") or item.get("event"))
        summary = _text(item.get("summary"))
        jobs.append((item, "title" if "title" in item else "event", title))
        if summary:
            jobs.append((item, "summary", summary))
    if not jobs:
        return items
    with ThreadPoolExecutor(max_workers=8) as pool:
        translated = list(pool.map(lambda job: _translate_pt(job[2]), jobs))
    for (item, field, _), value in zip(jobs, translated):
        item[field] = value
    return items


def _fetch(url: str, timeout: int = 15):
    req = Request(url, headers={
        "Accept": "application/json, application/rss+xml, application/xml, text/xml, */*",
        "User-Agent": "Mozilla/5.0 (compatible; PurpleSignal/1.0; +https://github.com/cafebeatz/Purple-signal)",
    })
    with urlopen(req, timeout=timeout) as response:
        return response.read()


def _text(value) -> str:
    return str(value or "").strip()


def _rss_items(url: str, source: str) -> list[dict]:
    root = ET.fromstring(_fetch(url))
    results = []
    for node in root.findall(".//item"):
        title = _text(node.findtext("title"))
        if not title:
            continue
        description = _text(node.findtext("description"))
        # RSS descriptions frequently contain HTML; the UI escapes all text.
        link = _text(node.findtext("link"))
        published = _text(node.findtext("pubDate"))
        results.append({
            "title": title, "summary": description, "source": source,
            "published_at": published, "url": link, "pair": "Forex / Macro",
        })
    return results


def _news(pair: str) -> tuple[list[dict], list[str]]:
    items, errors = [], []
    for source, url in NEWS_FEEDS:
        try:
            items.extend(_rss_items(url, source))
        except Exception as exc:
            errors.append(f"{source}: {str(exc)[:140]}")
    # Remove duplicate headlines while retaining the first source encountered.
    unique, seen = [], set()
    for item in items:
        key = item["title"].casefold()
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return _translate_items(unique[:50]), errors


def _impact(value) -> str:
    raw = _text(value).lower()
    if "high" in raw or "alto" in raw:
        return "Alto"
    if "medium" in raw or "moderate" in raw or "médio" in raw:
        return "Médio"
    if "low" in raw or "baixo" in raw:
        return "Baixo"
    if "holiday" in raw:
        return "Feriado"
    return _text(value) or "Não informado"


def _load_calendar() -> tuple[list[dict], str | None]:
    global _CALENDAR_CACHE
    now = time.time()
    if _CALENDAR_CACHE and now - _CALENDAR_CACHE[0] < CALENDAR_CACHE_SECONDS:
        return list(_CALENDAR_CACHE[1]), None
    try:
        raw = json.loads(_fetch(CALENDAR_URL).decode("utf-8-sig"))
        if not isinstance(raw, list):
            raise ValueError("Formato inesperado no calendário público.")
        events = []
        for row in raw:
            if not isinstance(row, dict):
                continue
            title = _text(row.get("title") or row.get("event"))
            date = _text(row.get("date") or row.get("datetime"))
            currency = _text(row.get("currency"))
            if not title or not date:
                continue
            events.append({
                "date": date, "country": currency, "currency": currency,
                "event": title, "impact": _impact(row.get("impact")),
                "previous": row.get("previous"), "estimate": row.get("forecast") or row.get("estimate"),
                "actual": row.get("actual"), "source": "Forex Factory (calendário público)",
            })
        events.sort(key=lambda event: event["date"])
        events = _translate_items(events)
        _CALENDAR_CACHE = (now, events)
        return events, None
    except Exception as exc:
        # Serve stale cache if the upstream temporarily fails; never invent events.
        if _CALENDAR_CACHE:
            return list(_CALENDAR_CACHE[1]), f"Calendário atualizado anteriormente; fonte temporariamente indisponível: {str(exc)[:140]}"
        return [], f"Calendário público indisponível: {str(exc)[:180]}"


def get_market_news(pair: str = "ALL", broker: str | None = None) -> dict:
    normalized = (pair or "ALL").upper().replace("/", "").replace("-OTC", "")
    if normalized != "ALL" and normalized not in PAIR_CURRENCIES:
        return {"ok": False, "status": "invalid_pair", "message": "Par não suportado.", "pair": normalized, "items": [], "events": []}
    cached = _CACHE.get(normalized)
    if cached and time.time() - cached[0] < NEWS_CACHE_SECONDS:
        result = dict(cached[1])
        result["cached"] = True
        result["checked_at"] = datetime.now(timezone.utc).isoformat()
        return result

    items, news_errors = _news(normalized)
    events, calendar_error = _load_calendar()
    if normalized != "ALL":
        currencies = PAIR_CURRENCIES[normalized]
        events = [event for event in events if event["currency"].upper() in currencies]
    errors = news_errors + ([calendar_error] if calendar_error else [])
    news_ok = bool(items)
    calendar_ok = bool(events) or calendar_error is None
    if news_ok and calendar_ok:
        status = "available"
    elif news_ok or events:
        status = "partial"
    else:
        status = "unavailable"
    result = {
        "ok": status in ("available", "partial"),
        "status": status,
        "provider": "Fontes públicas (RSS + Forex Factory)",
        "message": (
            "Dados públicos carregados sem API key. Horários e impactos são os informados pelas fontes."
            if status != "unavailable" else
            "As fontes públicas não responderam nesta consulta. Tente novamente mais tarde."
        ),
        "pair": normalized, "items": items, "events": events,
        "news_status": "available" if news_ok else "unavailable",
        "calendar_status": "available" if calendar_ok and events else ("empty" if calendar_ok else "unavailable"),
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "read_only": True, "cached": False, "errors": errors,
    }
    _CACHE[normalized] = (time.time(), dict(result))
    return result
