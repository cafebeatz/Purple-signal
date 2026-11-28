"""Feed de notícias do Purple Signal. Somente leitura; sem chamadas de negociação.

A biblioteca iqoptionapi usada pelo projeto não expõe um método documentado
para o feed Análise de Mercado da IQ Option. Este provider deixa o contrato
pronto e informa indisponibilidade até existir uma fonte verificável.
"""
from __future__ import annotations

from datetime import datetime, timezone

SUPPORTED_BROKERS = {"iqoption"}


def get_market_news(pair: str = "ALL", broker: str | None = None) -> dict:
    normalized = (pair or "ALL").upper().replace("/", "").replace("-OTC", "-OTC")
    if broker and broker.lower() not in SUPPORTED_BROKERS:
        return {"ok": True, "provider": broker, "status": "unsupported_broker",
                "message": "O feed de notícias está preparado apenas para a IQ Option.",
                "pair": normalized, "items": [], "checked_at": datetime.now(timezone.utc).isoformat()}
    return {
        "ok": True,
        "provider": "IQ Option · Análise de Mercado",
        "status": "unavailable",
        "message": ("A integração atual da IQ Option não disponibiliza um método "
                    "documentado para consultar o feed Análise de Mercado. "
                    "Nenhuma notícia foi simulada ou inventada."),
        "pair": normalized,
        "items": [],
        "read_only": True,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
