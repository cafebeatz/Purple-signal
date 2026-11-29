"""Fontes externas de notícias Forex e calendário econômico do Purple Signal.
Somente leitura: não acessa corretoras nem envia ordens.
Configure FMP_API_KEY no ambiente do servidor. Respostas sem chave são
marcadas como indisponíveis; nunca são substituídas por dados fictícios.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE_URL = "https://financialmodelingprep.com/stable"
PAIR_CODES = {
    "EURUSD": ("EURUSD", ["US", "DE"]),
    "GBPUSD": ("GBPUSD", ["US", "GB"]),
    "USDJPY": ("USDJPY", ["US", "JP"]),
    "AUDUSD": ("AUDUSD", ["US", "AU"]),
    "USDCAD": ("USDCAD", ["US", "CA"]),
    "USDCHF": ("USDCHF", ["US", "CH"]),
    "NZDUSD": ("NZDUSD", ["US", "NZ"]),
    "EURJPY": ("EURJPY", ["DE", "JP"]),
    "EURGBP": ("EURGBP", ["DE", "GB"]),
    "GBPJPY": ("GBPJPY", ["GB", "JP"]),
}
_CACHE: dict[str, tuple[float, dict]] = {}
CACHE_SECONDS = 300


def _get_json(path: str, params: dict, api_key: str):
    query = dict(params)
    query["apikey"] = api_key
    url = f"{BASE_URL}/{path}?{urlencode(query)}"
    req = Request(url, headers={"Accept": "application/json", "User-Agent": "PurpleSignal/1.0"})
    with urlopen(req, timeout=12) as response:
        return json.loads(response.read().decode("utf-8"))


def _date_text(value):
    return str(value or "")


def _news(pair: str, key: str):
    params = {"page": 0, "limit": 30}
    if pair != "ALL":
        params["symbols"] = PAIR_CODES[pair][0]
        path = "news/forex"
    else:
        path = "news/forex-latest"
    raw = _get_json(path, params, key)
    if not isinstance(raw, list):
        raise ValueError("Formato inesperado na resposta de notícias.")
    items = []
    for row in raw:
        symbol = str(row.get("symbol") or "").upper()
        if pair != "ALL" and symbol and symbol not in (pair, pair + "-OTC"):
            continue
        items.append({
            "title": row.get("title") or "Sem título",
            "summary": row.get("text") or row.get("snippet") or "",
            "source": row.get("publisher") or row.get("site") or "FMP",
            "published_at": _date_text(row.get("publishedDate")),
            "url": row.get("url") or "",
            "pair": symbol or pair,
        })
    return items


def _calendar(pair: str, key: str):
    now = datetime.now(timezone.utc)
    params = {
        "from": now.date().isoformat(),
        "to": (now + timedelta(days=7)).date().isoformat(),
    }
    # O calendário FMP filtra por país; para ALL consultamos os principais
    # países das moedas cobertas pelo painel. Uma consulta por país evita
    # depender de um filtro de moeda que o endpoint não documenta.
    countries = sorted({c for p in PAIR_CODES.values() for c in p[1]}) if pair == "ALL" else PAIR_CODES[pair][1]
    rows = []
    for country in countries:
        data = _get_json("economic-calendar", {**params, "country": country}, key)
        if isinstance(data, list):
            rows.extend(data)
    events, seen = [], set()
    for row in rows:
        identity = (row.get("date"), row.get("country"), row.get("event"))
        if identity in seen:
            continue
        seen.add(identity)
        events.append({
            "date": _date_text(row.get("date")),
            "country": row.get("country") or "",
            "currency": row.get("currency") or "",
            "event": row.get("event") or "Evento econômico",
            "impact": row.get("impact") or "Não informado",
            "previous": row.get("previous"),
            "estimate": row.get("estimate"),
            "actual": row.get("actual"),
            "source": "Financial Modeling Prep",
        })
    events.sort(key=lambda x: x["date"])
    return events


def get_market_news(pair: str = "ALL", broker: str | None = None) -> dict:
    normalized = (pair or "ALL").upper().replace("/", "").replace("-OTC", "")
    if normalized != "ALL" and normalized not in PAIR_CODES:
        return {"ok": False, "status": "invalid_pair", "message": "Par não suportado.", "pair": normalized, "items": [], "events": []}
    cache_key = normalized
    cached = _CACHE.get(cache_key)
    if cached and time.time() - cached[0] < CACHE_SECONDS:
        result = dict(cached[1])
        result["cached"] = True
        result["checked_at"] = datetime.now(timezone.utc).isoformat()
        return result

    key = os.getenv("FMP_API_KEY", "").strip()
    checked = datetime.now(timezone.utc).isoformat()
    if not key:
        return {
            "ok": False, "status": "configuration_required", "provider": "Financial Modeling Prep",
            "message": "Configure FMP_API_KEY nas variáveis de ambiente do servidor para ativar notícias Forex e calendário econômico. Nenhum dado foi simulado.",
            "pair": normalized, "items": [], "events": [], "checked_at": checked,
            "read_only": True, "cached": False,
        }

    result = {
        "ok": True, "status": "partial", "provider": "Financial Modeling Prep",
        "message": "Fontes externas consultadas. Confira a origem e o horário de cada registro.",
        "pair": normalized, "items": [], "events": [], "errors": [],
        "checked_at": checked, "read_only": True, "cached": False,
    }
    try:
        result["items"] = _news(normalized, key)
        result["news_status"] = "available"
    except Exception as exc:
        result["news_status"] = "unavailable"
        result["errors"].append("Notícias: " + str(exc)[:220])
    try:
        result["events"] = _calendar(normalized, key)
        result["calendar_status"] = "available"
    except Exception as exc:
        result["calendar_status"] = "unavailable"
        result["errors"].append("Calendário: " + str(exc)[:220])
    if result.get("news_status") == "available" and result.get("calendar_status") == "available":
        result["status"] = "available"
    elif not result["items"] and not result["events"]:
        result["status"] = "unavailable"
        result["message"] = "As fontes externas não retornaram dados nesta consulta. Tente novamente mais tarde."
    _CACHE[cache_key] = (time.time(), dict(result))
    return result
