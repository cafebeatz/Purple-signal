"""
Backend FastAPI - Purple Signal.

Integração do painel Purple Signal:
- Autenticação e conexão da corretora.
- Scanner com candles fechados.
- Robô automático com pausa, parada e reset de sessão.
- Limites diários calculados sobre lucro/prejuízo realizado.
- Placar separado por sessão e arquivo pesquisável de sessões anteriores.
- Atualização explícita do saldo pela corretora.

IMPORTANTE:
A inicialização preserva o histórico existente de sinais. Nenhuma rotina de
startup deve apagar documentos da coleção "signals".
"""

from __future__ import annotations

from dotenv import load_dotenv
from pathlib import Path

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / ".env")

import asyncio
import hmac
import math
import logging
import os
import re
import uuid
from contextlib import suppress
from datetime import datetime, timedelta, timezone, time
from typing import Optional

import bcrypt
import jwt
import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel, EmailStr, Field
from pymongo import ASCENDING, DESCENDING, IndexModel
from starlette.middleware.cors import CORSMiddleware

from broker import (
    SIM_PAYOUT,
    TIMEFRAME_SECONDS,
    BrokerSession,
    OrderSubmissionUnknown,
    market_type_for_asset,
    is_crypto_asset,
    check_trade,
    connect_broker,
    disconnect_broker,
    get_candles,
    get_candles_many,
    place_trade,
    refresh_balance,
    refresh_market_assets,
)
from strategy import analyze_candles, sma
from scanner import score_asset
from market_news import get_market_news


# ---------------------------------------------------------------------------
# Infraestrutura
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("purple_signal")

mongo_url = os.environ["MONGO_URL"]
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ["DB_NAME"]]

JWT_SECRET = os.environ["JWT_SECRET"]
JWT_ALG = "HS256"
ACCESS_MIN = 60 * 24

app = FastAPI(title="Purple Signal Analyst")
api = APIRouter(prefix="/api")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_now() -> str:
    return utc_now().isoformat()


def parse_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def new_session_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------

class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6)
    name: str = Field(min_length=1, max_length=80)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class BrokerConnectIn(BaseModel):
    broker: str = Field(pattern="^(iqoption|polarium)$")
    email: str = ""
    password: str = ""
    account_type: str = Field(default="demo", pattern="^(demo|real)$")
    simulate: bool = False


class ScanStartIn(BaseModel):
    timeframe: str = Field(default="M1", pattern="^M1$")
    min_confidence: int = Field(default=60, ge=50, le=99)
    auto_trade: bool = False
    amount: float = Field(default=2.0, ge=1, le=10000)
    target_gain: float = Field(default=0.0, ge=0, le=100000000)
    max_loss: float = Field(default=0.0, ge=0, le=100000000)
    progression_mode: str = Field(default="none", pattern="^(none|gale|soros)$")
    soros_steps: int = Field(default=1, ge=1, le=3)


class ScanConfigIn(BaseModel):
    timeframe: str = Field(default="M1", pattern="^M1$")
    min_confidence: int = Field(default=60, ge=50, le=99)
    amount: float = Field(default=2.0, ge=1, le=10000)
    target_gain: float = Field(default=0.0, ge=0, le=100000000)
    max_loss: float = Field(default=0.0, ge=0, le=100000000)
    progression_mode: str = Field(default="none", pattern="^(none|gale|soros)$")
    soros_steps: int = Field(default=1, ge=1, le=3)


class RobotConfigIn(BaseModel):
    auto_trade: bool = True
    password: str = Field(min_length=1, max_length=256)
    amount: float = Field(default=2.0, ge=1, le=10000)
    target_gain: float = Field(default=0.0, ge=0, le=100000000)
    max_loss: float = Field(default=0.0, ge=0, le=100000000)
    progression_mode: str = Field(default="none", pattern="^(none|gale|soros)$")
    soros_steps: int = Field(default=1, ge=1, le=3)


class SignalDecisionIn(BaseModel):
    reason: Optional[str] = Field(default=None, max_length=240)


class SignalHistoryResetIn(BaseModel):
    confirmation: str


class SessionStartIn(BaseModel):
    reason: str = Field(default="Nova sessão iniciada", max_length=120)


# ---------------------------------------------------------------------------
# Autenticação
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), hashed.encode())
    except Exception:
        return False


def make_token(user_id: str, email: str) -> str:
    payload = {
        "sub": user_id,
        "email": email,
        "exp": utc_now() + timedelta(minutes=ACCESS_MIN),
        "iat": utc_now(),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALG)


async def get_current_user(request: Request) -> dict:
    token = request.cookies.get("access_token")
    if not token:
        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            token = auth[7:]

    if not token:
        raise HTTPException(status_code=401, detail="Não autenticado")

    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Sessão expirada")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Token inválido")

    user = await db.users.find_one(
        {"id": payload["sub"]},
        {"_id": 0, "password_hash": 0},
    )
    if not user:
        raise HTTPException(status_code=401, detail="Usuário não encontrado")
    return user


def set_auth_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key="access_token",
        value=token,
        httponly=True,
        secure=True,
        samesite="none",
        max_age=ACCESS_MIN * 60,
        path="/",
    )


# ---------------------------------------------------------------------------
# Estado por usuário
# ---------------------------------------------------------------------------

_BROKER_SESSIONS: dict[str, BrokerSession] = {}
_ORDER_LOCKS: dict[tuple[str, str, str, bool], asyncio.Lock] = {}
_SCAN_TASKS: dict[str, asyncio.Task] = {}
_SCAN_STATE: dict[str, dict] = {}
_QUANTUM_BRAIN_CACHE: dict[str, tuple[float, dict]] = {}


def _state(user_id: str) -> dict:
    state = _SCAN_STATE.get(user_id)
    if state is None:
        state = {
            "running": False,
            "paused": False,
            "timeframe": "M1",
            "min_confidence": 60,
            "auto_trade": False,
            "amount": 2.0,
            "target_gain": 0.0,
            "max_loss": 0.0,
            "progression_mode": "none",
            "soros_steps": 1,
            "progression_level": 0,
            "progression_profit_pool": 0.0,
            "risk_halted": False,
            "risk_reason": "",
            "daily_profit": 0.0,
            "last_scan_ts": None,
            "best": None,
            "ranking": [],
            "candles": {},
            "live_candles": {},
            "candle_fetch_ts": {},
            "scan_progress": {"total": 0, "fetched": 0, "analyzed": 0, "remaining": 0, "errors": 0},
            "last_signal_candle": {},
            "message": "Aguardando início do scanner",
            "session_id": new_session_id(),
            "session_started_at": iso_now(),
            "session_reason": "Sessão inicial",
        }
        _SCAN_STATE[user_id] = state
    return state


async def _daily_realized_profit(user_id: str) -> float:
    """Soma somente resultados monetários já realizados no dia UTC."""
    start = utc_now().replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=1)

    docs = await db.signals.find(
        {
            "user_id": user_id,
            "settled_at": {
                "$gte": start.isoformat(),
                "$lt": end.isoformat(),
            },
            "trade.profit": {"$ne": None},
        },
        {"_id": 0, "trade.profit": 1},
    ).to_list(5000)

    total = 0.0
    for doc in docs:
        try:
            total += float((doc.get("trade") or {}).get("profit") or 0)
        except (TypeError, ValueError):
            continue
    return round(total, 2)


async def _refresh_risk_state(user_id: str) -> dict:
    state = _state(user_id)
    pnl = await _daily_realized_profit(user_id)
    state["daily_profit"] = pnl

    target = float(state.get("target_gain") or 0)
    max_loss = float(state.get("max_loss") or 0)

    reason = ""
    if target > 0 and pnl >= target:
        reason = f"Meta diária atingida ({pnl:.2f} / {target:.2f})"
    elif max_loss > 0 and pnl <= -max_loss:
        reason = f"Limite de perda atingido ({pnl:.2f} / -{max_loss:.2f})"

    state["risk_halted"] = bool(reason)
    state["risk_reason"] = reason
    return state


def _start_new_session(state: dict, reason: str) -> None:
    state["session_id"] = new_session_id()
    state["session_started_at"] = iso_now()
    state["session_reason"] = reason
    state["last_signal_candle"] = {}
    state["best"] = None
    state["ranking"] = []
    state["message"] = reason


async def _ensure_session_can_reset(user_id: str) -> None:
    """Impede separar uma sessão enquanto houver execução ainda não resolvida."""
    active = await db.signals.count_documents({
        "user_id": user_id,
        "$or": [
            {"approval_status": {"$in": ["AGUARDANDO_CONFIRMACAO", "EXECUTANDO"]}},
            {"trade.status": {"$in": ["ABERTA", "EXECUTANDO"]}},
        ],
    })
    if active:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Nova sessão bloqueada: existem {active} sinais aguardando confirmação "
                "ou operações em andamento. Resolva essas operações antes de iniciar o novo teste."
            ),
        )




def _session_out(session: BrokerSession) -> dict:
    return {
        "broker": session.broker,
        "connected": session.connected,
        "simulated": session.simulated,
        "account_type": session.account_type,
        "balance": session.balance,
        "currency": session.currency,
        "message": session.message,
        "assets_count": len(session.assets),
        "asset_counts": {
            "open": len(session.market_assets.get("open", [])),
            "otc": len(session.market_assets.get("otc", [])),
            "crypto": len(session.market_assets.get("crypto", [])),
            "total": len(session.assets),
        },
        "assets_by_market": {key: list(value) for key, value in session.market_assets.items()},
    }


# ---------------------------------------------------------------------------
# Sinais, ordens e liquidação
# ---------------------------------------------------------------------------

def _analyze_with_confirmed_momentum_reversal(candles: list[dict]) -> dict:
    """Aplica a confirmação RSI/KDJ + força crescente da vela sem alterar strategy.py."""
    analysis = analyze_candles(candles)
    if not analysis.get("ready") or len(candles) < 2:
        return analysis

    indicators = dict(analysis.get("indicators") or {})

    def number(value, default=0.0):
        try:
            result = float(value)
            return result if math.isfinite(result) else default
        except (TypeError, ValueError):
            return default

    def candle_strength(candle, side):
        opening = number(candle.get("open"))
        closing = number(candle.get("close"))
        high = number(candle.get("high"))
        low = number(candle.get("low"))
        spread = max(high - low, 1e-12)
        signed_body = (closing - opening) / spread
        upper_wick = max(0.0, (high - max(opening, closing)) / spread)
        lower_wick = max(0.0, (min(opening, closing) - low) / spread)
        if side == "PUT":
            return min(100, max(0, int(max(-signed_body, 0.0) * 70 + upper_wick * 30)))
        return min(100, max(0, int(max(signed_body, 0.0) * 70 + lower_wick * 30)))

    rsi_value = number(indicators.get("rsi"), 50.0)
    rsi_direction = str(indicators.get("rsi_direction") or "FLAT").upper()
    k_value = number(indicators.get("kdj_k"))
    d_value = number(indicators.get("kdj_d"))
    j_value = number(indicators.get("kdj_j"))
    ema_direction = str(indicators.get("ema_confirmation") or "NEUTRO").upper()

    current_seller = number(indicators.get("seller_strength_score"))
    current_buyer = number(indicators.get("buyer_strength_score"))
    current_body = number(indicators.get("candle_body_ratio"))
    previous_seller = candle_strength(candles[-2], "PUT")
    previous_buyer = candle_strength(candles[-2], "CALL")

    current_close = number(candles[-1].get("close"))
    current_open = number(candles[-1].get("open"))
    bearish_candle = current_close < current_open
    bullish_candle = current_close > current_open

    seller_force_increasing = bool(
        bearish_candle and current_seller >= 35
        and current_seller >= current_buyer + 10
        and current_body >= 0.20
        and current_seller >= previous_seller + 5
    )
    buyer_force_increasing = bool(
        bullish_candle and current_buyer >= 35
        and current_buyer >= current_seller + 10
        and current_body >= 0.20
        and current_buyer >= previous_buyer + 5
    )

    bearish_reversal = bool(
        ema_direction == "CALL" and rsi_direction == "DOWN"
        and rsi_value >= 50.0 and j_value < k_value and j_value < d_value
        and seller_force_increasing
    )
    bullish_reversal = bool(
        ema_direction == "PUT" and rsi_direction == "UP"
        and rsi_value <= 50.0 and j_value > k_value and j_value > d_value
        and buyer_force_increasing
    )

    reversal_direction = "PUT" if bearish_reversal else "CALL" if bullish_reversal else None
    if not reversal_direction:
        return analysis

    opposite_score_key = "candidate_score_put" if reversal_direction == "PUT" else "candidate_score_call"
    opposite_score = indicators.get(opposite_score_key)
    if opposite_score is not None:
        try:
            # candidate_score_* usa pesos pequenos (0–17); converte para a
            # mesma escala percentual usada pelo limite de confiança do scanner.
            analysis["confidence"] = int(max(0, min(88, 30 + float(opposite_score) * 4)))
        except (TypeError, ValueError):
            pass

    analysis["direction"] = reversal_direction
    analysis["candidate_direction"] = reversal_direction
    indicators.update({
        "candidate_direction": reversal_direction,
        "candidate_stage": "IDENTIFICADO",
        "momentum_reversal_override": True,
        "momentum_reversal_direction": reversal_direction,
        "momentum_reversal_confirmed": True,
        "reversal_alert_active": True,
        "reversal_alert_direction": reversal_direction,
        "reversal_alert_status": "CONFIRMED",
        "reversal_alert_confirmations": 3,
        "reversal_alert_evidence": {
            "ema_context_direction": ema_direction,
            "rsi": rsi_value,
            "rsi_direction": rsi_direction,
            "kdj_j": j_value,
            "kdj_k": k_value,
            "kdj_d": d_value,
            "opposing_candle_force_increasing": True,
            "current_opposing_force": current_seller if reversal_direction == "PUT" else current_buyer,
            "previous_opposing_force": previous_seller if reversal_direction == "PUT" else previous_buyer,
            "flow_source": "OHLCV_ESTIMADO",
        },
        "final_entry_confirmation": "APPROVED",
        "final_entry_confirmation_passed": True,
        "final_entry_confirmation_reason": "RSI_KDJ_E_FORCA_CRESCENTE_DA_VELA_CONFIRMARAM_REVERSAO",
        "entry_filter_passed": True,
        "opposing_force_detected": False,
        "ema_bull_with_bearish_momentum": bearish_reversal,
        "ema_bear_with_bullish_momentum": bullish_reversal,
    })
    warnings = list(indicators.get("entry_context_warnings") or [])
    if "REVERSAO_MOMENTUM_CONFIRMADA_CONTRA_EMA" not in warnings:
        warnings.append("REVERSAO_MOMENTUM_CONFIRMADA_CONTRA_EMA")
    indicators["entry_context_warnings"] = warnings
    indicators["entry_filter_reasons"] = [
        item for item in (indicators.get("entry_filter_reasons") or [])
        if item != "CONFIRMACAO_FINAL_AGUARDANDO_VELA"
    ]
    analysis["indicators"] = indicators
    return analysis


def _select_parallel_strategy_candidate(analysis: dict) -> dict:
    """Classifica oportunidades A/B/C sem enfraquecer a autorização de execução."""
    result = dict(analysis)
    indicators = dict(result.get("indicators") or {})
    modules = dict(indicators.get("strategy_modules") or {})
    if not modules:
        result.update({"direction": "NEUTRO", "candidate_direction": "NEUTRO", "confidence": 0})
        indicators.update({
            "candidate_direction": "NEUTRO", "opportunity_grade": "C",
            "candidate_stage": "C_OBSERVACAO",
            "parallel_selector": {"status": "NO_MODULE_DATA",
                "reason": "Módulos paralelos ainda não forneceram dados suficientes.",
                "trigger_modules": [], "confirming_modules": []},
            "final_entry_confirmation": "WAIT",
            "final_entry_confirmation_passed": False, "entry_filter_passed": False,
        })
        result["indicators"] = indicators
        return result

    trigger_names = ("liquidity_sweep_rsi_kdj", "order_block_fvg", "bos")
    confirmation_names = ("ema_9_21", "adx_dmi", "macd")

    def active_direction(name):
        item = modules.get(name) or {}
        direction = str(item.get("direction") or "NEUTRO").upper()
        return direction if item.get("active") and direction in {"CALL", "PUT"} else "NEUTRO"

    triggers = {name: active_direction(name) for name in trigger_names}
    confirmations = {name: active_direction(name) for name in confirmation_names}
    trigger_directions = {direction for direction in triggers.values() if direction != "NEUTRO"}
    selected, reason, grade, approved = "NEUTRO", "Nenhum gatilho estrutural ou tendência identificada.", "C", False
    matching, opposing = [], []

    if len(trigger_directions) > 1:
        reason = "Gatilhos estruturais ativos em direções opostas; manter em observação."
    elif len(trigger_directions) == 1:
        selected = next(iter(trigger_directions))
        matching = [name for name, side in confirmations.items() if side == selected]
        opposing = [name for name, side in confirmations.items()
                    if side in {"CALL", "PUT"} and side != selected]
        if len(matching) >= 2 and len(matching) > len(opposing):
            grade, approved = "A", True
            reason = "Gatilho estrutural confirmado por pelo menos dois módulos independentes."
        elif len(matching) >= 1 and len(matching) > len(opposing):
            grade = "B"
            reason = "Gatilho estrutural e uma confirmação independente; aguardando reforço."
        elif not matching and not opposing:
            grade = "C"
            reason = "Gatilho estrutural detectado, ainda sem confirmação independente."
        else:
            selected = "NEUTRO"
            reason = "Conflito entre gatilho estrutural e módulos de confirmação."
    else:
        for side in ("CALL", "PUT"):
            same = [name for name, value in confirmations.items() if value == side]
            other = [name for name, value in confirmations.items()
                     if value in {"CALL", "PUT"} and value != side]
            if "ema_9_21" in same and len(same) >= 2 and len(same) > len(other):
                selected, matching, opposing = side, same, other
                # Preserva a rota original: EMA 9/21/50 + ADX/DMI ou MACD
                # já é uma confluência A quando há pelo menos dois módulos alinhados.
                grade, approved = "A", True
                reason = "Tendência EMA 9/21/50 confirmada por ADX/DMI ou MACD."
                break
            if "ema_9_21" in same and not other:
                selected, matching = side, same
                grade, reason = "C", "Tendência EMA 9/21/50 observada, sem confirmação independente."

    active_modules = [name for name, item in modules.items() if item.get("active")]
    indicators["parallel_selector"] = {
        "status": "APPROVED" if approved else "OPPORTUNITY" if grade == "B" else "OBSERVE",
        "direction": selected, "grade": grade,
        "trigger_modules": [name for name, side in triggers.items() if side != "NEUTRO"],
        "confirming_modules": matching, "opposing_modules": opposing,
        "active_modules": active_modules, "reason": reason,
    }
    indicators.update({
        "candidate_direction": selected, "opportunity_grade": grade,
        "candidate_stage": {"A": "A_FORTE", "B": "B_OPORTUNIDADE", "C": "C_OBSERVACAO"}[grade],
        "final_entry_confirmation": "APPROVED" if approved else "WAIT",
        "final_entry_confirmation_passed": approved, "final_entry_confirmation_reason": reason,
        "entry_filter_passed": approved, "strategy_modules_mode": "AUTO_SELECTOR_CONNECTED",
        "strategy_modules_auto_connected": True,
    })
    result["direction"] = selected
    result["candidate_direction"] = selected
    result["confidence"] = (
        min(92, 62 + 8 * len(indicators["parallel_selector"]["trigger_modules"]) + 5 * len(matching))
        if approved else
        min(78, 55 + 8 * len(indicators["parallel_selector"]["trigger_modules"]) + 5 * len(matching))
        if grade == "B" else
        min(58, 45 + 5 * len(indicators["parallel_selector"]["trigger_modules"]) + 3 * len(matching))
        if selected in {"CALL", "PUT"} else 0
    )
    result["indicators"] = indicators
    return result

def _analyze_last_three_closed(candles: list[dict]) -> dict:
    """Descobre candidatos em 1/3, 2/3 ou 3/3; só 2/3 recentes identificam entrada."""
    if len(candles) < 102:
        return {
            "ready": False, "direction": "NEUTRO", "confidence": 0,
            "price": float(candles[-1].get("close", 0)) if candles else 0,
            "indicators": {},
            "three_candle_check": {
                "ready": False, "required": 2, "available": min(len(candles), 3),
                "consensus_passed": False,
                "reason": "São necessários ao menos 102 candles fechados para preservar o contexto da EMA 50 e o consenso de três leituras."
            },
        }

    analyses = [
        _select_parallel_strategy_candidate(
            _analyze_with_confirmed_momentum_reversal(candles[:end])
        )
        for end in (len(candles) - 2, len(candles) - 1, len(candles))
    ]

    def candidate_of(analysis: dict) -> str:
        direction = str(analysis.get("direction", "NEUTRO")).upper()
        if direction in {"CALL", "PUT"}:
            return direction
        indicators = analysis.get("indicators") or {}
        candidate = str(
            analysis.get("candidate_direction")
            or indicators.get("candidate_direction")
            or "NEUTRO"
        ).upper()
        return candidate if candidate in {"CALL", "PUT"} else "NEUTRO"

    directions = [candidate_of(a) for a in analyses]
    ready_flags = [bool(a.get("ready")) for a in analyses]
    latest = dict(analyses[-1])
    latest_direction = directions[-1]

    # A leitura mais recente prevalece; se ela ainda estiver neutra, conserva-se
    # o candidato direcional mais recente das duas análises anteriores.
    candidate_direction = latest_direction
    if candidate_direction not in {"CALL", "PUT"}:
        candidate_direction = next(
            (direction for direction in reversed(directions[:-1]) if direction in {"CALL", "PUT"}),
            "NEUTRO",
        )

    matching = [
        i for i, direction in enumerate(directions)
        if ready_flags[i] and direction == candidate_direction
    ]
    has_candidate = (
        candidate_direction in {"CALL", "PUT"}
        and bool(matching)
    )
    indicators = dict(latest.get("indicators") or {})
    reversal_confirmed = bool(
        str(indicators.get("reversal_alert_status") or "").upper() == "CONFIRMED"
        and latest_direction in {"CALL", "PUT"}
    )
    # O cruzamento conjunto RSI + linha J sobre K e D é um gatilho prioritário
    # confirmado na leitura atual; não exige consenso 2-de-3 adicional.
    rsi_kdj_j_priority = bool(
        (indicators.get("rsi_kdj_j_cross_priority") or indicators.get("momentum_reversal_override"))
        and latest_direction in {"CALL", "PUT"}
    )
    consensus_passed = bool(
        has_candidate
        and latest_direction == candidate_direction
        and ready_flags[-1]
        and (len(matching) >= 2 or reversal_confirmed or rsi_kdj_j_priority)
    )

    matching_confidences = [
        float(analyses[i].get("confidence") or 0) for i in matching
    ]
    if has_candidate:
        candidate_source = dict(analyses[matching[-1]].get("indicators") or {})
        for key in (
            "candidate_score_call", "candidate_score_put",
            "candidate_conditions_call", "candidate_conditions_put",
        ):
            if key in candidate_source:
                indicators[key] = candidate_source[key]
    final_status = str(
        indicators.get("final_entry_confirmation", "NO_CANDIDATE")
    ).upper()
    final_passed = bool(indicators.get("final_entry_confirmation_passed"))
    final_status_approved = final_status in {
        "APPROVED", "CONFIRMED_AFTER_OPPOSING_FORCE"
    }
    entry_confirmed = bool(
        consensus_passed and final_passed and final_status_approved
    )
    if has_candidate and not consensus_passed and final_status_approved:
        final_status = "WAIT"
        indicators["final_entry_confirmation"] = "WAIT"
        indicators["final_entry_confirmation_reason"] = "CONSENSO_2_DE_3_EM_FORMACAO"
    indicators["three_candle_entry_consensus_passed"] = bool(consensus_passed)
    indicators["final_entry_confirmation_passed"] = bool(entry_confirmed)
    indicators["entry_filter_passed"] = bool(
        indicators.get("entry_filter_passed") and consensus_passed and final_passed
    )
    waiting_final = bool(has_candidate and not entry_confirmed)

    latest["ready"] = bool(has_candidate)
    latest["direction"] = candidate_direction if has_candidate else "NEUTRO"
    latest["candidate_direction"] = candidate_direction if has_candidate else "NEUTRO"
    latest["confidence"] = (
        round(min(matching_confidences), 2)
        if consensus_passed and matching_confidences
        else round(matching_confidences[-1], 2)
        if matching_confidences else 0
    )
    latest["pending_final_confirmation"] = waiting_final
    latest["entry_confirmed"] = entry_confirmed
    indicators["candidate_direction"] = latest["candidate_direction"]
    opportunity_grade = str(indicators.get("opportunity_grade") or "C").upper()
    indicators["candidate_stage"] = (
        "A_FORTE" if entry_confirmed
        else "B_OPORTUNIDADE" if has_candidate and opportunity_grade == "B"
        else "C_OBSERVACAO" if has_candidate
        else "SEM_CONFLUENCIA"
    )
    indicators["three_candle_check"] = {
        "ready": bool(has_candidate),
        "consensus_passed": bool(consensus_passed),
        "required": 2,
        "available": 3,
        "directions": directions,
        "all_ready": all(ready_flags),
        "matching_count": len(matching),
        "candle_timestamps": [int(c.get("ts", 0)) for c in candles[-3:]],
        "reason": (
            "Entrada identificada: 2 de 3 análises concordam e a confirmação técnica passou."
            if entry_confirmed else
            "Candidato encontrado; aguardando confluência de 2 das 3 análises e confirmação final."
            if has_candidate else
            "Ainda não há confluência direcional suficiente entre as condições analisadas."
        ),
    }
    latest["indicators"] = indicators
    latest["three_candle_check"] = indicators["three_candle_check"]
    return latest



def _signal_doc(
    user_id: str,
    best: dict,
    tf: str,
    session: BrokerSession,
    state: dict,
) -> dict:
    now = utc_now()
    tf_seconds = TIMEFRAME_SECONDS[tf]
    candle_close_ts = int(best.get("candle_close_at") or (now.timestamp() + tf_seconds))
    # No automático, a preparação começa imediatamente após a confirmação do sinal.
    # O fechamento/expiração da operação continua ancorado no aceite da corretora.
    prepare_ts = now.timestamp()
    candle_close_iso = datetime.fromtimestamp(candle_close_ts, timezone.utc).isoformat()
    prepare_iso = datetime.fromtimestamp(prepare_ts, timezone.utc).isoformat()
    return {
        "id": str(uuid.uuid4()),
        "user_id": user_id,
        "session_id": state["session_id"],
        "session_started_at": state["session_started_at"],
        "asset": best["asset"],
        "market_type": best.get("market_type") or market_type_for_asset(best["asset"]),
        "direction": best["direction"],
        "confidence": best["confidence"],
        "learning_score": best.get("learning_score", best["confidence"]),
        "learning_adjustment": best.get("learning_adjustment", 0.0),
        "learning_sample_size": best.get("learning_sample_size", 0),
        "price": best["price"],
        "timeframe": tf,
        "candle_ts": best.get("candle_ts"),
        "broker": session.broker,
        "simulated": session.simulated,
        "account_type": session.account_type,
        "indicators": best.get("indicators", {}),
        "scanner_snapshot": best.get("scanner_snapshot", {}),
        "brain_snapshot": best.get("brain_snapshot"),
        "ts": now.isoformat(),
        # A janela de análise termina no fechamento da vela; a expiração M1
        # da operação será redefinida somente após o aceite da corretora.
        "candle_close_at": candle_close_iso,
        "prepare_at": prepare_iso,
        "entry_preparation": {
            "status": "PRONTA_PARA_REVALIDACAO_IMEDIATA",
            "seconds_before_close": 0,
            "prepared_at": None,
        },
        "expires_at": candle_close_iso,
        "result": "PENDENTE",
        "approval_status": "AGUARDANDO_REAVALIACAO" if state.get("auto_trade") else "AGUARDANDO_CONFIRMACAO",
        "entry_review": {
            "status": (
                "CONFIRMADO_INTRABAR"
                if (best.get("indicators") or {}).get("entry_mode") == "INTRABAR"
                else "AGUARDANDO_CONFIRMACAO_FINAL"
                if best.get("pending_final_confirmation")
                else "NAO_APLICAVEL"
            ),
            "original_direction": best["direction"],
            "signal_candle_ts": int(best.get("candle_ts") or 0),
            "checked_candles": [],
            "last_checked_candle_ts": int(best.get("candle_ts") or 0),
            "strategy_wait_at_signal": bool(best.get("pending_final_confirmation")),
        },
        "auto_trade": bool(state.get("auto_trade")),
        "trade_amount": None,
        "trade": None,
        "profit": None,
        "settled_at": None,
    }


async def _load_quantum_brain_profile(user_id: str) -> dict:
    """Carrega uma memória única por usuário, compartilhada entre DEMO e REAL."""
    cached = _QUANTUM_BRAIN_CACHE.get(user_id)
    now = asyncio.get_running_loop().time()
    if cached and now - cached[0] < 30:
        return cached[1]
    pipeline = [
        {"$match": {"user_id": user_id, "result": {"$in": ["WIN", "LOSS", "EMPATE"]}}},
        {"$group": {
            "_id": "$pattern_key",
            "wins": {"$sum": {"$cond": [{"$eq": ["$result", "WIN"]}, 1, 0]}},
            "losses": {"$sum": {"$cond": [{"$eq": ["$result", "LOSS"]}, 1, 0]}},
            "ties": {"$sum": {"$cond": [{"$eq": ["$result", "EMPATE"]}, 1, 0]}},
        }},
    ]
    rows = await db.strategy_brain_events.aggregate(pipeline).to_list(length=5000)
    profile = {
        str(row["_id"]): {
            "wins": int(row.get("wins", 0)),
            "losses": int(row.get("losses", 0)),
            "ties": int(row.get("ties", 0)),
        }
        for row in rows if row.get("_id")
    }
    _QUANTUM_BRAIN_CACHE[user_id] = (now, profile)
    return profile


def _quantum_brain_snapshot(item: dict, session: BrokerSession) -> dict:
    """Resume o contexto técnico sem interferir nas regras que autorizam entradas."""
    indicators = item.get("indicators") or {}
    fields = {
        "asset": str(item.get("asset") or "UNKNOWN"),
        "timeframe": str(item.get("timeframe") or "UNKNOWN"),
        "market_type": str(item.get("market_type") or "UNKNOWN"),
        "direction": str(item.get("direction") or "NEUTRO").upper(),
        "signal_mode": str(indicators.get("signal_mode") or "UNKNOWN"),
        "ema_confirmation": str(indicators.get("ema_confirmation") or "UNKNOWN"),
        "rsi_status": str(indicators.get("rsi_status") or "UNKNOWN"),
        "kdj_direction": str(indicators.get("kdj_direction") or "UNKNOWN"),
        "macd_status": str(indicators.get("macd_status") or "UNKNOWN"),
        "adx_status": str(indicators.get("adx_status") or "UNKNOWN"),
    }
    pattern_key = "|".join(fields.values())
    return {
        "pattern_key": pattern_key,
        "features": fields,
        "indicators": {
            key: indicators.get(key)
            for key in (
                "ema9", "ema21", "ema100", "rsi", "kdj_k", "kdj_d", "kdj_j",
                "macd", "macd_signal", "adx", "di_plus", "di_minus",
                "entry_confirmations", "brain_score",
            )
            if indicators.get(key) is not None
        },
        "account_source": "DEMO" if session.simulated or str(session.account_type).lower() == "demo" else "REAL",
        "asset": item.get("asset"),
        "timeframe": item.get("timeframe"),
        "captured_at": iso_now(),
    }


def _quantum_brain_adjustment(stats: dict) -> float:
    """Pontuação conservadora: só atua após 20 resultados e nunca altera confiança."""
    wins = int(stats.get("wins", 0))
    losses = int(stats.get("losses", 0))
    ties = int(stats.get("ties", 0))
    decisive = wins + losses
    if decisive < 20:
        return 0.0
    # Suavização beta simples para evitar que uma sequência curta domine o score.
    win_rate = (wins + 2.0) / (decisive + 4.0)
    return round(max(-5.0, min(5.0, (win_rate - 0.5) * 10.0)), 2)


async def _record_quantum_brain_outcome(sig: dict, result: str) -> None:
    """Registra um único resultado na memória compartilhada DEMO+REAL."""
    snapshot = sig.get("brain_snapshot") or {}
    pattern_key = snapshot.get("pattern_key")
    if not pattern_key or result not in {"WIN", "LOSS", "EMPATE"}:
        return
    from pymongo.errors import DuplicateKeyError
    try:
        await db.strategy_brain_events.insert_one({
            "signal_id": sig["id"], "user_id": sig["user_id"],
            "pattern_key": pattern_key, "snapshot": snapshot, "result": result,
            "asset": sig.get("asset"), "timeframe": sig.get("timeframe"),
            "direction": sig.get("direction"), "broker": sig.get("broker"),
            "account_type": sig.get("account_type"),
            "simulated": bool(sig.get("simulated")),
            "account_source": snapshot.get("account_source", "UNKNOWN"),
            "settled_at": iso_now(),
        })
        _QUANTUM_BRAIN_CACHE.pop(sig["user_id"], None)
    except DuplicateKeyError:
        return


def _order_approval_status(sent: bool, trade: dict | None) -> str:
    if sent:
        return "AUTOMATICO_ENVIADO"
    status = str((trade or {}).get("status") or "").upper()
    if status == "ENVIO_INDETERMINADO":
        return "ENVIO_INDETERMINADO"
    if status == "BLOQUEADA":
        return "BLOQUEADA"
    if status == "ERRO_CONEXAO":
        return "ERRO_CONEXAO"
    return "FALHA"


async def _execute_revaluation_order(
    user_id: str,
    state: dict,
    session: BrokerSession,
    doc: dict,
    review: dict,
) -> None:
    """Executa e finaliza uma reavaliação com persistência consistente."""
    signal_id = doc["id"]
    started_at = iso_now()
    await db.signals.update_one(
        {
            "id": signal_id,
            "user_id": user_id,
            "approval_status": "EXECUTANDO_REAVALIACAO",
        },
        {"$set": {
            "revaluation_started_at": started_at,
            "entry_review": review,
            "direction": doc.get("direction"),
            "price": doc.get("price"),
            "expires_at": doc.get("expires_at"),
        }},
    )

    try:
        sent = await _auto_trade(user_id, state, session, doc)
    except asyncio.CancelledError:
        # A interrupção pode ocorrer durante a chamada à corretora. Sem prova
        # de rejeição, não é seguro liberar outra ordem para o mesmo usuário.
        doc["trade"] = {
            "order_id": None,
            "amount": float(doc.get("trade_amount") or state.get("amount") or 0),
            "status": "ENVIO_INDETERMINADO",
            "error_code": "PROCESSO_INTERROMPIDO",
            "error": "Processo interrompido durante a reavaliação/envio; exige conferência na corretora.",
            "profit": None,
        }
        await db.signals.update_one(
            {
                "id": signal_id,
                "user_id": user_id,
                "approval_status": "EXECUTANDO_REAVALIACAO",
            },
            {"$set": {
                "trade": doc["trade"],
                "trade_amount": doc["trade"].get("amount"),
                "approval_status": "ENVIO_INDETERMINADO",
                "result": "PENDENTE",
                "entry_review": review,
                "settled_at": None,
            }},
        )
        raise
    except Exception as exc:  # noqa: BLE001
        # Falha inesperada fora do tratamento normal do adaptador: mantém
        # quarentena, pois não há prova de que a corretora não recebeu a ordem.
        doc["trade"] = {
            "order_id": None,
            "amount": float(doc.get("trade_amount") or state.get("amount") or 0),
            "status": "ENVIO_INDETERMINADO",
            "error_code": "FALHA_INESPERADA_REAVALIACAO",
            "error": f"{type(exc).__name__}: {exc}"[:300],
            "profit": None,
        }
        await db.signals.update_one(
            {
                "id": signal_id,
                "user_id": user_id,
                "approval_status": "EXECUTANDO_REAVALIACAO",
            },
            {"$set": {
                "trade": doc["trade"],
                "trade_amount": doc["trade"].get("amount"),
                "approval_status": "ENVIO_INDETERMINADO",
                "result": "PENDENTE",
                "entry_review": {**review, "error": str(exc)[:200]},
                "settled_at": None,
            }},
        )
        logger.exception(
            "Reavaliação interrompida com envio indeterminado user=%s signal=%s",
            user_id, signal_id,
        )
        return

    trade = doc.get("trade") or {}
    if sent and trade.get("order_id"):
        # O relógio M1 começa apenas depois do aceite da corretora.
        doc["expires_at"] = (
            utc_now() + timedelta(seconds=TIMEFRAME_SECONDS["M1"])
        ).isoformat()
    indeterminate = trade.get("status") == "ENVIO_INDETERMINADO"
    await db.signals.update_one(
        {
            "id": signal_id,
            "user_id": user_id,
            "approval_status": "EXECUTANDO_REAVALIACAO",
        },
        {"$set": {
            "trade": trade,
            "trade_amount": trade.get("amount"),
            "approval_status": _order_approval_status(sent, trade),
            "result": "PENDENTE" if sent or indeterminate else "FALHA",
            "entry_review": review,
            "expires_at": doc.get("expires_at"),
            "settled_at": None if sent or indeterminate else iso_now(),
        }},
    )
    if not sent and not indeterminate and not trade.get("order_id"):
        await db.signals.delete_one({
            "id": signal_id, "user_id": user_id,
            "approval_status": _order_approval_status(sent, trade),
            "trade.order_id": {"$in": [None, ""]},
        })


def _mark_order_blocked(doc: dict, code: str, message: str, amount: float | None = None) -> None:
    """Preserva no sinal a causa exata de um bloqueio antes do envio."""
    trade = {
        "order_id": None,
        "amount": amount,
        "status": "BLOQUEADA",
        "error_code": code,
        "error": str(message)[:300],
        "profit": None,
    }
    doc["trade"] = trade


async def _auto_trade(
    user_id: str,
    state: dict,
    session: BrokerSession,
    doc: dict,
    *,
    manual_confirmation: bool = False,
) -> bool:
    """Serializa envios por usuário para garantir uma única ordem simultânea."""
    lock_key = (user_id, session.broker, session.account_type, bool(session.simulated))
    lock = _ORDER_LOCKS.setdefault(lock_key, asyncio.Lock())
    async with lock:
        return await _auto_trade_locked(
            user_id, state, session, doc,
            manual_confirmation=manual_confirmation,
        )


async def _auto_trade_locked(
    user_id: str,
    state: dict,
    session: BrokerSession,
    doc: dict,
    *,
    manual_confirmation: bool = False,
) -> bool:
    """Executa ordem somente após autorização manual ou modo automático autenticado."""
    if not state.get("auto_trade") and not manual_confirmation:
        _mark_order_blocked(doc, "AUTO_TRADE_DESLIGADO", "Modo automático está desligado.")
        return False
    if state.get("paused"):
        state["message"] = "Robô pausado: nenhuma nova ordem será enviada."
        _mark_order_blocked(doc, "ROBO_PAUSADO", state["message"])
        return False
    if not session.connected:
        state["message"] = "Ordem bloqueada: corretora desconectada."
        _mark_order_blocked(doc, "CORRETORA_DESCONECTADA", state["message"])
        return False

    # Uma única ordem automática/manual pode permanecer aberta por usuário.
    # Sinais apenas aguardando confirmação não bloqueiam; ordem em execução ou
    # enviada só libera a próxima entrada depois da liquidação confirmada.
    active_order = await db.signals.find_one(
        {
            "user_id": user_id,
            "broker": session.broker,
            "account_type": session.account_type,
            "simulated": bool(session.simulated),
            "id": {"$ne": doc.get("id")},
            "result": "PENDENTE",
            "$or": [
                # Protege uma submissão que ainda está em andamento.
                {"approval_status": {"$in": ["EXECUTANDO", "EXECUTANDO_REAVALIACAO"]}},
                # Ordem enviada/confirmada só bloqueia se houver ID real da corretora.
                {
                    "approval_status": {"$in": ["AUTOMATICO_ENVIADO", "CONFIRMADO"]},
                    "trade.order_id": {"$exists": True, "$nin": [None, ""]},
                },
                # Sem ID, o resultado do envio é desconhecido: exige reconciliação.
                {"approval_status": "ENVIO_INDETERMINADO"},
            ],
        },
        {"_id": 1, "id": 1, "asset": 1, "approval_status": 1, "trade.order_id": 1},
    )
    if active_order:
        state["message"] = (
            "Entrada bloqueada: já existe uma ordem em aberto. "
            "A próxima só será liberada após a liquidação da ordem atual."
        )
        _mark_order_blocked(doc, "ORDEM_ANTERIOR_ABERTA", state["message"])
        return False

    await _refresh_risk_state(user_id)
    if state.get("risk_halted"):
        state["message"] = "Ordem bloqueada pela proteção diária: " + state["risk_reason"]
        _mark_order_blocked(doc, "PROTECAO_DIARIA", state["message"])
        return False

    if doc.get("asset") not in session.assets:
        state["message"] = "Ordem bloqueada: ativo não confirmado na lista da corretora."
        _mark_order_blocked(doc, "ATIVO_NAO_CONFIRMADO", state["message"])
        return False
    expected_market = market_type_for_asset(doc.get("asset", ""))
    if doc.get("market_type", expected_market) != expected_market:
        state["message"] = "Ordem bloqueada: identificação do mercado não corresponde ao ativo."
        _mark_order_blocked(doc, "MERCADO_INCONSISTENTE", state["message"])
        return False

    amount = float(doc.get("trade_amount") or _next_progression_amount(state))
    if amount < 1 or amount > 10000:
        state["message"] = "Ordem bloqueada: valor fora do limite permitido."
        _mark_order_blocked(doc, "VALOR_FORA_LIMITE", state["message"], amount)
        return False
    # Em conta real/demo, session.balance é apenas um snapshot e pode estar
    # desatualizado. A corretora valida o saldo no envio. No modo simulado,
    # place_trade mantém a validação local do saldo.

    try:
        order_id = await place_trade(
            session,
            doc["asset"],
            doc["direction"],
            amount,
            doc["timeframe"],
        )
        doc["trade"] = {
            "order_id": order_id,
            "amount": amount,
            "status": "ABERTA",
            "profit": None,
        }
        state["message"] = (
            f"Entrada autorizada enviada: {doc['asset']} "
            f"{doc['direction']} {session.currency} {amount:.2f}"
        )
        return True
    except OrderSubmissionUnknown as exc:
        # Mantém o estado bloqueante: não sabemos se a corretora aceitou a ordem.
        # A reconciliação deve ocorrer antes de qualquer nova tentativa.
        doc["trade"] = {
            "order_id": None,
            "amount": amount,
            "status": "ENVIO_INDETERMINADO",
            "error": str(exc)[:300],
            "profit": None,
        }
        state["message"] = str(exc)
        logger.error("Envio indeterminado user=%s signal=%s asset=%s", user_id, doc.get("id"), doc.get("asset"))
        return False
    except ConnectionError as exc:
        doc["trade"] = {
            "order_id": None, "amount": amount, "status": "ERRO_CONEXAO",
            "error_code": "CONEXAO_CORRETORA", "error": str(exc)[:300], "profit": None,
        }
        state["message"] = f"Falha de conexão ao enviar ordem: {str(exc)[:160]}"
        logger.exception("Falha de conexão no envio user=%s signal=%s asset=%s", user_id, doc.get("id"), doc.get("asset"))
        return False
    except Exception as exc:  # noqa: BLE001
        doc["trade"] = {
            "order_id": None,
            "amount": amount,
            "status": "ERRO_ENVIO",
            "error_code": "RECUSA_OU_ERRO_API",
            "error": f"{type(exc).__name__}: {exc}"[:300],
            "profit": None,
        }
        state["message"] = f"Falha na entrada automática: {type(exc).__name__}: {str(exc)[:160]}"
        logger.exception("Falha ao enviar ordem user=%s signal=%s asset=%s direction=%s amount=%.2f",
                         user_id, doc.get("id"), doc.get("asset"), doc.get("direction"), amount)
        return False


def _candle_direction(candle: dict) -> str:
    """Direção do corpo de um candle fechado."""
    opening = float(candle.get("open", 0) or 0)
    closing = float(candle.get("close", 0) or 0)
    if closing > opening:
        return "CALL"
    if closing < opening:
        return "PUT"
    return "NEUTRO"


def _entry_confirmation_metrics(candles: list[dict], direction: str) -> dict:
    """Reavalia EMAs, RSI e volume sem alterar a geração original de sinais."""
    if len(candles) < 102:
        return {"confirmed": False, "ema_direction": "NEUTRO", "rsi": 50.0,
                "volume_ratio": 0.0, "volume_available": False}

    analysis = _analyze_with_confirmed_momentum_reversal(candles)
    indicators = analysis.get("indicators") or {}
    ema_direction = str(indicators.get("ema_confirmation", "NEUTRO")).upper()
    flow_direction = str(indicators.get("flow_direction", "NEUTRO")).upper()
    try:
        rsi_value = float(indicators.get("rsi", 50))
    except (TypeError, ValueError):
        rsi_value = 50.0

    recent_volumes = []
    for candle in candles[-21:-1]:
        try:
            recent_volumes.append(max(0.0, float(candle.get("volume", 0) or 0)))
        except (TypeError, ValueError):
            recent_volumes.append(0.0)
    try:
        current_volume = max(0.0, float(candles[-1].get("volume", 0) or 0))
    except (TypeError, ValueError):
        current_volume = 0.0
    average_volume = sum(recent_volumes) / len(recent_volumes) if recent_volumes else 0.0
    volume_available = bool(indicators.get("flow_volume_available")) and average_volume > 0
    volume_ratio = current_volume / average_volume if average_volume > 0 else 0.0

    rsi_support = (rsi_value > 50) if direction == "CALL" else (rsi_value < 50)
    momentum_support = rsi_support or flow_direction == direction
    volume_support = (not volume_available) or volume_ratio >= 0.65
    confirmed = ema_direction == direction and momentum_support and volume_support

    return {
        "confirmed": bool(confirmed),
        "ema_direction": ema_direction,
        "flow_direction": flow_direction,
        "rsi": round(rsi_value, 2),
        "volume_ratio": round(volume_ratio, 3),
        "volume_available": volume_available,
    }


async def _process_delayed_entries(user_id: str, state: dict, session: BrokerSession) -> None:
    """Reavalia entradas normais aguardando confirmação técnica."""
    waiting = await db.signals.find(
        {
            "user_id": user_id,
            "session_id": state["session_id"],
            "result": "PENDENTE",
            "approval_status": "AGUARDANDO_REAVALIACAO",
        },
        {"_id": 0},
    ).to_list(100)

    for doc in waiting:
        asset = doc.get("asset")
        candles = state.get("live_candles", {}).get(asset) or []
        if len(candles) < 102:
            continue

        review = doc.get("entry_review") or {}
        signal_ts = int(review.get("signal_candle_ts") or doc.get("candle_ts") or 0)
        latest_live = candles[-1]
        latest_ts = int(latest_live.get("ts", 0))
        if latest_ts < signal_ts:
            continue

        # A preparação automática ocorre imediatamente após o sinal; prepare_at já é definido como agora.
        prepare_at = doc.get("prepare_at")
        if prepare_at:
            try:
                if utc_now() < parse_iso(prepare_at):
                    continue
            except (TypeError, ValueError):
                continue

        # Reavalia a cada atualização do candle atual; não exige novo fechamento.
        analysis = _analyze_with_confirmed_momentum_reversal(candles)
        indicators = analysis.get("indicators") or {}
        final_status = str(indicators.get("final_entry_confirmation", "NO_CANDIDATE")).upper()
        final_passed = bool(indicators.get("final_entry_confirmation_passed"))
        chosen_direction = str(analysis.get("direction", "NEUTRO")).upper()
        candidate_direction = str(
            analysis.get("candidate_direction")
            or indicators.get("candidate_direction")
            or "NEUTRO"
        ).upper()

        # Só uma confirmação final explícita em análise atualizada libera a ordem.
        # WAIT, NEUTRO ou divergência continuam aguardando; não há cancelamento por
        # simplesmente terem passado duas velas.
        rsi_direction = str(indicators.get("rsi_direction", "FLAT")).upper()
        kdj_direction = str(indicators.get("kdj_fast_direction", "FLAT")).upper()
        rsi_kdj_j_priority = bool(indicators.get("rsi_kdj_j_cross_priority"))
        opposing_momentum = bool(
            not rsi_kdj_j_priority
            and (
                (chosen_direction == "CALL" and rsi_direction == "DOWN" and kdj_direction == "DOWN")
                or (chosen_direction == "PUT" and rsi_direction == "UP" and kdj_direction == "UP")
            )
        )
        confirmed = (
            bool(analysis.get("ready"))
            and chosen_direction in {"CALL", "PUT"}
            and final_passed
            and final_status in {"APPROVED", "CONFIRMED_AFTER_OPPOSING_FORCE"}
            and not opposing_momentum
        )
        if not confirmed:
            review.update({
                "status": "AGUARDANDO_CONFIRMACAO_FINAL",
                "last_checked_candle_ts": latest_ts,
                "last_final_confirmation": final_status,
                "last_final_confirmation_reason": indicators.get("final_entry_confirmation_reason"),
                "last_candidate_direction": candidate_direction,
                "last_analysis_direction": chosen_direction,
                "rsi_direction": rsi_direction,
                "kdj_direction": kdj_direction,
                "opposing_momentum": opposing_momentum,
                "last_three_candle_check": analysis.get("three_candle_check"),
            })
            await db.signals.update_one(
                {"id": doc["id"], "user_id": user_id, "approval_status": "AGUARDANDO_REAVALIACAO"},
                {"$set": {"entry_review": review}},
            )
            continue

        if not state.get("auto_trade") or state.get("paused") or not session.connected:
            # Mantém pendente; quando o operador reativar, poderá ser reavaliado
            # em um candle novo, sem enviar ordem enquanto estiver pausado.
            review.update({"status": "CONFIRMADO_MAS_AUTOMATICO_INDISPONIVEL", "last_checked_candle_ts": latest_ts})
            await db.signals.update_one(
                {"id": doc["id"], "user_id": user_id, "approval_status": "AGUARDANDO_REAVALIACAO"},
                {"$set": {"entry_review": review}},
            )
            continue

        review.update({
            "status": "CONFIRMADO_PARA_ENTRADA",
            "final_direction": chosen_direction,
            "decision": indicators.get("final_entry_confirmation_reason", "CONFIRMACAO_FINAL_APROVADA"),
            "last_checked_candle_ts": latest_ts,
            "checked_candles": [int(c.get("ts", 0)) for c in candles[-3:]],
            "final_metrics": {
                "final_entry_confirmation": final_status,
                "final_entry_confirmation_passed": final_passed,
                "opposing_force_detected": bool(indicators.get("opposing_force_detected")),
                "opposing_momentum": opposing_momentum,
                "rsi_direction": rsi_direction,
                "kdj_direction": kdj_direction,
                "flow_direction": indicators.get("flow_direction"),
                "flow_strength": indicators.get("flow_strength"),
            },
        })
        doc["direction"] = chosen_direction
        doc["price"] = float(latest_live.get("close", doc.get("price", 0)) or doc.get("price", 0))
        doc["candle_ts"] = latest_ts
        doc["indicators"] = indicators
        doc["indicators"]["entry_mode"] = "INTRABAR"
        tf_seconds = TIMEFRAME_SECONDS.get(doc.get("timeframe", "M1"), TIMEFRAME_SECONDS["M1"])
        doc["expires_at"] = (utc_now() + timedelta(seconds=tf_seconds)).isoformat()
        doc["entry_review"] = review

        claimed = await db.signals.update_one(
            {"id": doc["id"], "user_id": user_id, "approval_status": "AGUARDANDO_REAVALIACAO"},
            {"$set": {
                "approval_status": "EXECUTANDO_REAVALIACAO",
                "direction": doc["direction"],
                "price": doc["price"],
                "expires_at": doc["expires_at"],
                "entry_review": review,
            }},
        )
        if claimed.modified_count != 1:
            continue

        await _execute_revaluation_order(user_id, state, session, doc, review)


async def _prepare_manual_entries(user_id: str, state: dict, session: BrokerSession) -> None:
    """Pré-valida sinais semiautomáticos a partir de T-20s, sem enviar a ordem."""
    waiting = await db.signals.find(
        {
            "user_id": user_id,
            "session_id": state["session_id"],
            "result": "PENDENTE",
            "approval_status": "AGUARDANDO_CONFIRMACAO",
        },
        {"_id": 0},
    ).to_list(100)

    for doc in waiting:
        prepare_at = doc.get("prepare_at")
        try:
            if prepare_at and utc_now() < parse_iso(prepare_at):
                continue
        except (TypeError, ValueError):
            continue

        asset = doc.get("asset")
        candles = state.get("live_candles", {}).get(asset) or []
        if len(candles) < 102:
            continue

        analysis = _analyze_with_confirmed_momentum_reversal(candles)
        indicators = analysis.get("indicators") or {}
        final_status = str(indicators.get("final_entry_confirmation", "NO_CANDIDATE")).upper()
        final_passed = bool(indicators.get("final_entry_confirmation_passed"))
        direction = str(analysis.get("direction") or "NEUTRO").upper()
        if direction not in {"CALL", "PUT"}:
            direction = str(analysis.get("candidate_direction") or indicators.get("candidate_direction") or "NEUTRO").upper()
        expected_direction = str(doc.get("direction") or "NEUTRO").upper()

        await _refresh_risk_state(user_id)
        ready = (
            session.connected
            and not state.get("paused")
            and asset in session.assets
            and not state.get("risk_halted")
            and bool(analysis.get("ready"))
            and direction == expected_direction
            and direction in {"CALL", "PUT"}
            and final_passed
            and final_status in {"APPROVED", "CONFIRMED_AFTER_OPPOSING_FORCE"}
        )

        current = doc.get("entry_preparation") or {}
        status = "PREPARADA" if ready else "AGUARDANDO_CONFIRMACAO_TECNICA"
        if current.get("status") == "PREPARADA":
            continue

        preparation = {
            "status": status,
            "seconds_before_close": 0,
            "prepared_at": iso_now() if ready else None,
            "last_checked_at": iso_now(),
            "reason": (
                "Pré-validação concluída; aguardando autorização do operador."
                if ready else
                "Aguardando confirmação técnica, conexão, ativo ou liberação de risco."
            ),
        }
        await db.signals.update_one(
            {
                "id": doc["id"],
                "user_id": user_id,
                "result": "PENDENTE",
                "approval_status": "AGUARDANDO_CONFIRMACAO",
            },
            {"$set": {
                "entry_preparation": preparation,
                "indicators": indicators,
            }},
        )


def _next_progression_amount(state: dict) -> float:
    base = float(state.get("amount") or 0)
    mode = str(state.get("progression_mode") or "none").lower()
    level = int(state.get("progression_level") or 0)
    if mode == "gale" and level == 1:
        return round(base * 2, 2)
    if mode == "soros" and level > 0:
        return round(base + float(state.get("progression_profit_pool") or 0), 2)
    return round(base, 2)


def _advance_progression(state: dict, result: str, profit: float) -> None:
    mode = str(state.get("progression_mode") or "none").lower()
    level = int(state.get("progression_level") or 0)
    if mode == "gale":
        state["progression_level"] = 1 if result == "LOSS" and level == 0 else 0
        state["progression_profit_pool"] = 0.0
    elif mode == "soros":
        steps = max(1, min(3, int(state.get("soros_steps") or 1)))
        if result == "WIN" and profit > 0 and level < steps:
            state["progression_profit_pool"] = round(float(state.get("progression_profit_pool") or 0) + profit, 2)
            state["progression_level"] = level + 1
        else:
            state["progression_level"] = 0
            state["progression_profit_pool"] = 0.0
    else:
        state["progression_level"] = 0
        state["progression_profit_pool"] = 0.0


async def _settle_pending(user_id: str, session: BrokerSession) -> None:
    """Liquida sinais vencidos; ordens reais usam o resultado informado pela corretora."""
    now = utc_now()
    account_scope = {
        "user_id": user_id,
        "broker": session.broker,
        "account_type": session.account_type,
        "simulated": bool(session.simulated),
    }

    # Se o processo caiu durante o envio, a reserva não pode ficar eternamente
    # em EXECUTANDO_REAVALIACAO. Sem prova de recusa, converte para indeterminado.
    stale_execution_cutoff = (now - timedelta(seconds=120)).isoformat()
    await db.signals.update_many(
        {
            **account_scope,
            "result": "PENDENTE",
            "approval_status": "EXECUTANDO_REAVALIACAO",
            "revaluation_started_at": {"$lte": stale_execution_cutoff},
        },
        {"$set": {
            "approval_status": "ENVIO_INDETERMINADO",
            "entry_review.recovery_note": "Processo interrompido durante o envio; aguardando vencimento e reconciliação segura.",
        }},
    )

    # Sinais que venceram antes do envio não representam ordens executadas:
    # removemos o registro operacional para que não apareça no histórico.
    await db.signals.delete_many(
        {
            **account_scope,
            "result": "PENDENTE",
            "approval_status": {"$in": ["AGUARDANDO_CONFIRMACAO", "AGUARDANDO_REAVALIACAO"]},
            "expires_at": {"$lte": now.isoformat()},
            "trade.order_id": {"$in": [None, ""]},
        }
    )
    # Rejeições explícitas da corretora também não permanecem no histórico.
    await db.signals.delete_many({
        **account_scope,
        "$or": [
            {"result": {"$in": ["REJEITADO", "EXPIRADO"]}},
            {"approval_status": {"$in": ["REJEITADO", "EXPIRADO", "FALHA"]},
             "trade.order_id": {"$in": [None, ""]}},
        ],
    })
    pending = await db.signals.find(
        {
            **account_scope,
            "result": "PENDENTE",
            "approval_status": {"$in": ["AUTOMATICO_ENVIADO", "CONFIRMADO", "ENVIO_INDETERMINADO", None]},
            "expires_at": {"$lte": now.isoformat()},
        },
        {"_id": 0},
    ).to_list(100)

    balance_changed = False

    for sig in pending:
        trade = sig.get("trade") or {}
        update: dict = {}
        approval_status = str(sig.get("approval_status") or "").upper()
        expires_at = sig.get("expires_at")
        safe_release_at = None
        if expires_at:
            try:
                safe_release_at = parse_iso(expires_at) + timedelta(seconds=90)
            except (TypeError, ValueError):
                safe_release_at = None

        # A expiração do contrato encerra a exposição, mas não prova o resultado.
        # Depois de 90s de tolerância, libera apenas o bloqueio e registra resultado
        # não conciliado; nunca transforma ausência de resposta em WIN/LOSS.
        if approval_status == "ENVIO_INDETERMINADO" and not trade.get("order_id"):
            if safe_release_at is None or now < safe_release_at:
                continue
            update = {
                "result": "NAO_CONCILIADA",
                "approval_status": "EXPIRADA_SEM_CONFIRMACAO",
                "trade": {
                    **trade,
                    "order_id": trade.get("order_id"),
                    "status": "NAO_CONCILIADA",
                    "error_code": "ORDEM_SEM_ID_APOS_EXPIRACAO",
                    "profit": None,
                },
                "settled_at": now.isoformat(),
                "settlement_note": "Contrato expirado; corretora não forneceu confirmação do envio/resultado. P&L não contabilizado.",
            }
            saved = await db.signals.update_one(
                {"id": sig["id"], **account_scope, "result": "PENDENTE"},
                {"$set": update},
            )
            if saved.modified_count == 1:
                state = _state(user_id)
                state["message"] = "Ordem anterior expirou sem confirmação; bloqueio liberado sem contabilizar resultado."
            continue

        if trade.get("order_id") and not sig.get("simulated"):
            result_data = await check_trade(session, trade["order_id"])
            if not result_data.get("done"):
                if safe_release_at is None or now < safe_release_at:
                    continue
                update = {
                    "result": "NAO_CONCILIADA",
                    "approval_status": "EXPIRADA_SEM_CONFIRMACAO",
                    "trade.status": "NAO_CONCILIADA",
                    "trade.error_code": "CORRETORA_SEM_CONFIRMACAO_APOS_EXPIRACAO",
                    "settled_at": now.isoformat(),
                    "settlement_note": "Contrato expirado; consulta da corretora não confirmou o resultado. P&L não contabilizado.",
                }
                saved = await db.signals.update_one(
                    {"id": sig["id"], **account_scope, "result": "PENDENTE"},
                    {"$set": update},
                )
                if saved.modified_count == 1:
                    state = _state(user_id)
                    state["message"] = "Ordem expirou sem retorno de liquidação; bloqueio liberado sem contabilizar resultado."
                continue

            raw_win = str(result_data.get("win", "")).lower()
            result = {"win": "WIN", "loose": "LOSS", "loss": "LOSS"}.get(
                raw_win,
                "EMPATE",
            )
            profit = float(result_data.get("profit") or 0)
            update = {
                "result": result,
                "trade.status": "FECHADA",
                "trade.profit": profit,
                "profit": profit,
                "settled_at": now.isoformat(),
            }
            balance_changed = True

        else:
            candles = (
                _state(user_id)["candles"].get(sig["asset"])
                or await get_candles(
                    session,
                    sig["asset"],
                    sig["timeframe"],
                    count=60,
                )
            )
            close_price = _price_at_expiry(sig, candles)
            direction = str(sig["direction"]).upper()
            won = (
                close_price > float(sig["price"])
                if direction == "CALL"
                else close_price < float(sig["price"])
            )
            result = "WIN" if won else "LOSS"
            update = {
                "result": result,
                "close_price": close_price,
                "settled_at": now.isoformat(),
            }

            if trade.get("order_id"):
                amount = float(trade.get("amount") or 0)
                profit = (
                    round(amount * float(SIM_PAYOUT), 2)
                    if won
                    else -amount
                )
                if won:
                    session.balance = round(
                        float(session.balance or 0) + amount + profit,
                        2,
                    )
                update.update(
                    {
                        "trade.status": "FECHADA",
                        "trade.profit": profit,
                        "profit": profit,
                    }
                )

        saved = await db.signals.update_one(
            {"id": sig["id"], "user_id": user_id, "result": "PENDENTE"},
            {"$set": update},
        )
        if saved.modified_count == 1:
            state = _state(user_id)
            confirmed_profit = float(update.get("trade.profit") or update.get("profit") or 0)
            _advance_progression(state, result, confirmed_profit)
            state["message"] = f"Ordem finalizada: {result}."
            try:
                await _record_quantum_brain_outcome(sig, result)
            except Exception:  # noqa: BLE001
                logger.exception("Falha ao registrar aprendizagem do sinal %s", sig.get("id"))

    if balance_changed:
        await refresh_balance(session)

    await _refresh_risk_state(user_id)


# ---------------------------------------------------------------------------
# Loop do scanner
# ---------------------------------------------------------------------------

def _merge_candles(existing: list[dict], incoming: list[dict], limit: int = 120) -> list[dict]:
    """Merge OHLCV por timestamp, sem duplicatas, em ordem cronológica."""
    by_ts: dict[int, dict] = {}
    for candle in list(existing or []) + list(incoming or []):
        try:
            ts = int(candle.get("ts", 0))
            if ts > 0:
                by_ts[ts] = dict(candle)
        except (TypeError, ValueError):
            continue
    return [by_ts[ts] for ts in sorted(by_ts)[-limit:]]


def _incremental_candle_count(last_fetch_ts: float | None, timeframe_seconds: int) -> int:
    """5 candles mínimo; amplia o overlap conforme o tempo desde a última leitura."""
    if not last_fetch_ts:
        return 120
    elapsed = max(0.0, utc_now().timestamp() - float(last_fetch_ts))
    return min(120, max(5, int(elapsed // timeframe_seconds) + 3))


async def _scan_loop(user_id: str) -> None:
    state = _state(user_id)
    session = _BROKER_SESSIONS.get(user_id)

    if not session:
        state["running"] = False
        state["message"] = "Nenhuma corretora conectada"
        return

    logger.info(
        "Scanner user=%s broker=%s simulated=%s",
        user_id,
        session.broker,
        session.simulated,
    )

    while state["running"]:
        try:
            if not session.connected:
                state["running"] = False
                state["message"] = "Corretora desconectada. Reconecte a conta."
                break

            # Mesmo pausado, acompanha a liquidação de sinais já abertos.
            if state.get("paused"):
                await _settle_pending(user_id, session)
                await asyncio.sleep(1.0)
                continue

            tf = "M1"
            state["timeframe"] = "M1"
            tf_seconds = TIMEFRAME_SECONDS["M1"]
            assets = list(session.assets)
            progress = {
                "total": len(assets), "fetched": 0, "analyzed": 0,
                "remaining": len(assets), "errors": 0,
            }
            state["scan_progress"] = dict(progress)

            ranking_results = []
            signal_results = []
            candle_cache = state.setdefault("candles", {})
            fetch_times = state.setdefault("candle_fetch_ts", {})
            brain_profile = await _load_quantum_brain_profile(user_id)

            # Worker isolado: comandos por lote, mantendo as chamadas IQ sequenciais.
            batch_size = 10
            for batch_start in range(0, len(assets), batch_size):
                batch = assets[batch_start:batch_start + batch_size]
                counts = {
                    asset: _incremental_candle_count(fetch_times.get(asset), tf_seconds)
                    for asset in batch
                }
                request_count = max(counts.values(), default=5)
                try:
                    batch_data = await get_candles_many(
                        session, batch, tf, count=request_count
                    )
                except (ConnectionError, TimeoutError):
                    raise
                except Exception as batch_exc:  # noqa: BLE001
                    logger.warning("Falha no lote de candles: %s", batch_exc)
                    batch_data = {}
                fetched_at = utc_now().timestamp()
                progress["fetched"] += len(batch)

                for asset in batch:
                    incoming = batch_data.get(asset) or []
                    if not incoming:
                        progress["errors"] += 1
                        state.setdefault("live_candles", {}).pop(asset, None)
                    else:
                        fetch_times[asset] = fetched_at
                        asset_now_ts = int(utc_now().timestamp())
                        incoming_closed = [
                            candle for candle in incoming
                            if int(candle.get("ts", 0)) + tf_seconds <= asset_now_ts
                        ]
                        forming_candles = [
                            candle for candle in incoming
                            if int(candle.get("ts", 0)) > 0
                            and int(candle.get("ts", 0)) <= asset_now_ts
                            and int(candle.get("ts", 0)) + tf_seconds > asset_now_ts
                        ]
                        candle_cache[asset] = _merge_candles(
                            candle_cache.get(asset, []), incoming_closed, 120
                        )
                        forming = max(
                            forming_candles,
                            key=lambda candle: int(candle.get("ts", 0)),
                            default=None,
                        )
                        if forming:
                            state.setdefault("live_candles", {})[asset] = _merge_candles(
                                candle_cache.get(asset, []), [forming], 120
                            )
                        else:
                            state.setdefault("live_candles", {}).pop(asset, None)

                    closed = candle_cache.get(asset, [])
                    if closed:
                        # O scanner independente valida OHLCV e pontua contexto de mercado.
                        # A nota de fluxo/tendência ordena oportunidades, mas não veta sinais.
                        scan_quality = score_asset(closed)
                        if not scan_quality.get("qualified"):
                            logger.debug(
                                "Ativo ignorado pelo scanner: broker=%s ativo=%s motivo=%s",
                                session.broker, asset, scan_quality.get("reason", "DADOS_INVALIDOS"),
                            )
                        else:
                            # A estratégia e o consenso 2-de-3 usam exclusivamente
                            # candles M1 fechados. Vela em formação fica só para exibição.
                            analysis = _analyze_last_three_closed(closed)
                            signal_candle_ts = int(closed[-1].get("ts", 0))
                            direction = str(analysis.get("direction", "NEUTRO")).upper()
                            is_ready = bool(analysis.get("ready"))
                            indicators = analysis.get("indicators") or {}
                            candidate_direction = str(
                                analysis.get("candidate_direction")
                                or indicators.get("candidate_direction")
                                or direction
                            ).upper()
                            if direction not in {"CALL", "PUT"} and candidate_direction in {"CALL", "PUT"}:
                                direction = candidate_direction
                                analysis["direction"] = direction
                            analysis["candidate_direction"] = candidate_direction
                            is_candidate = is_ready and candidate_direction in {"CALL", "PUT"}
                            final_status = str(
                                indicators.get("final_entry_confirmation", "")
                            ).upper()
                            final_passed = bool(
                                indicators.get("final_entry_confirmation_passed")
                            )
                            rsi_direction = str(indicators.get("rsi_direction", "FLAT")).upper()
                            kdj_direction = str(indicators.get("kdj_fast_direction", "FLAT")).upper()
                            rsi_kdj_j_priority = bool(indicators.get("rsi_kdj_j_cross_priority"))
                            parallel_selector = indicators.get("parallel_selector") or {}
                            opposing_momentum = bool(
                                parallel_selector.get("status") != "APPROVED"
                                and not rsi_kdj_j_priority
                                and (
                                    (direction == "CALL" and rsi_direction == "DOWN" and kdj_direction == "DOWN")
                                    or (direction == "PUT" and rsi_direction == "UP" and kdj_direction == "UP")
                                )
                            )
                            three_candle_check = indicators.get("three_candle_check") or {}
                            is_confirmed = bool(
                                is_candidate
                                and direction in {"CALL", "PUT"}
                                and bool(three_candle_check.get("consensus_passed"))
                                and final_passed
                                and final_status in {"APPROVED", "CONFIRMED_AFTER_OPPOSING_FORCE"}
                                and not opposing_momentum
                            )
                            item = {
                                "asset": asset,
                                "timeframe": tf,
                                "market_type": market_type_for_asset(asset),
                                "market_label": (
                                    "Criptomoeda" if is_crypto_asset(asset)
                                    else ("OTC" if market_type_for_asset(asset) == "otc" else "Mercado Aberto")
                                ),
                                "candle_ts": signal_candle_ts,
                                "candle_close_at": int(utc_now().timestamp()) + tf_seconds,
                                "confirmation_candle_timestamps": [
                                    int(candle.get("ts", 0)) for candle in closed[-3:]
                                ],
                                "signal_ready": is_candidate,
                                "entry_confirmed": is_confirmed,
                                "candidate_stage": "IDENTIFICADO" if is_confirmed else "EM_FORMACAO" if is_candidate else "SEM_CONFLUENCIA",
                                "candidate_score_call": int(indicators.get("candidate_score_call") or 0),
                                "candidate_score_put": int(indicators.get("candidate_score_put") or 0),
                                "status": (
                                    "CALL_IDENTIFICADO" if is_confirmed and direction == "CALL"
                                    else "PUT_IDENTIFICADO" if is_confirmed and direction == "PUT"
                                    else "CALL_EM_FORMACAO" if is_candidate and direction == "CALL"
                                    else "PUT_EM_FORMACAO" if is_candidate and direction == "PUT"
                                    else "SEM_CONFLUENCIA" if indicators.get("candidate_stage") == "SEM_CONFLUENCIA"
                                    else "AGUARDANDO_CONSENSO_2_DE_3" if not is_ready
                                    else "AGUARDANDO_DADOS"
                                ),
                                    "scanner_score": float(scan_quality.get("score") or 0),
                                "scanner_snapshot": {
                                    "qualified": bool(scan_quality.get("qualified")),
                                    "score": float(scan_quality.get("score") or 0),
                                    "direction_bias": str(scan_quality.get("direction_bias") or "NEUTRO"),
                                    "criteria": scan_quality.get("criteria") or {},
                                    "reason": str(scan_quality.get("reason") or ""),
                                    "source": "OHLCV_ESTIMADO",
                                },
                                **analysis,
                            }
                            ranking_results.append(item)
                            if is_candidate:
                                signal_results.append(item)


                    progress["analyzed"] += 1
                    progress["remaining"] = max(0, progress["total"] - progress["analyzed"])
                    state["scan_progress"] = dict(progress)

            state["candles"] = candle_cache
            # A memória é única para DEMO e REAL. A origem é anotada, mas
            # todos os resultados válidos contribuem para a estatística conjunta.
            if signal_results:
                brain_profile = await _load_quantum_brain_profile(user_id)
                for candidate in signal_results:
                    snapshot = _quantum_brain_snapshot(candidate, session)
                    stats = brain_profile.get(snapshot["pattern_key"], {})
                    adjustment = _quantum_brain_adjustment(stats)
                    candidate["brain_snapshot"] = snapshot
                    candidate["learning_sample_size"] = (
                        int(stats.get("wins", 0)) + int(stats.get("losses", 0)) + int(stats.get("ties", 0))
                    )
                    candidate["learning_adjustment"] = adjustment
                    candidate["learning_score"] = round(
                        float(candidate.get("confidence") or 0) + adjustment, 2
                    )
                # Aplica a aprendizagem apenas à prioridade do ranking.
                # confidence e os filtros/autorização da estratégia permanecem intactos.
            ranking_results.sort(
                key=lambda item: (
                    bool(item.get("entry_confirmed")),
                    bool(item.get("signal_ready")),
                    float(item.get("scanner_score") or 0),
                    float(item.get("learning_score", item.get("confidence") or 0)),
                    float(item.get("confidence") or 0),
                    int(item.get("candle_ts") or 0),
                ),
                reverse=True,
            )
            signal_results.sort(
                key=lambda item: (
                    bool(item.get("entry_confirmed")),
                    float(item.get("confidence") or 0) >= float(state.get("min_confidence") or 0),
                    float(item.get("scanner_score") or 0),
                    float(item.get("learning_score", item.get("confidence") or 0)),
                    float(item.get("confidence") or 0),
                ),
                reverse=True,
            )
            # Todos os ativos analisados ficam disponíveis no ranking.
            state["ranking"] = sorted(
                ranking_results,
                key=lambda item: (
                    bool(item.get("entry_confirmed")),
                    bool(item.get("signal_ready")),
                    float(item.get("scanner_score") or 0),
                    float(item.get("learning_score", item.get("confidence") or 0)),
                    float(item.get("confidence") or 0),
                    int(item.get("candle_ts") or 0),
                ),
                reverse=True,
            )
            state["last_scan_ts"] = iso_now()
            state["best"] = signal_results[0] if signal_results else None

            best = state["best"]
            if best and bool(best.get("entry_confirmed")) and float(best.get("confidence") or 0) >= state["min_confidence"]:
                last_candle = state["last_signal_candle"].get(best["asset"])
                same = await db.signals.find_one(
                    {
                        "user_id": user_id,
                        "session_id": state["session_id"],
                        "asset": best["asset"],
                        "candle_ts": best["candle_ts"],
                    },
                    {"_id": 1},
                )

                if last_candle != best["candle_ts"] and not same:
                    doc = _signal_doc(user_id, best, tf, session, state)
                    state["last_signal_candle"][best["asset"]] = best["candle_ts"]

                    await db.signals.insert_one(doc)

                    # O sinal aparece imediatamente; o automático revalida e envia
                    # na mesma iteração do scanner, sem aguardar janela T-20s/T-60s.
                    state["message"] = (
                        f"Sinal identificado {tf}: {best['asset']} "
                        f"{best['direction']} ({best['confidence']}%) — preparando entrada."
                    )

            elif best and bool(best.get("entry_confirmed")):
                state["message"] = (
                    f"Sinal {best['direction']} identificado em {best['asset']} "
                    f"({best['confidence']}%), abaixo da confiança mínima de {state['min_confidence']}%. "
                    "O candidato permanece no ranking; nenhum registro de ordem foi criado."
                )
            elif best:
                state["message"] = (
                    f"Candidato {best['direction']} em formação: {best['asset']} "
                    f"({best['confidence']}%). Aguardando confirmação técnica final; nenhuma ordem foi autorizada."
                )
            elif not signal_results:
                state["message"] = (
                    f"Scanner analisando {len(ranking_results)} ativo(s) "
                    f"(Mercado Aberto: {len(session.market_assets.get('open', []))}; "
                    f"OTC: {len(session.market_assets.get('otc', []))}; "
                    f"Cripto: {len(session.market_assets.get('crypto', []))}); "
                    "sem confluência CALL/PUT suficiente nesta rodada; a varredura continuará procurando condições."
                    if ranking_results else "Aguardando candles confirmados da corretora..."
                )

            # Liquida resultados e processa entradas normais aguardando confirmação.
            await _settle_pending(user_id, session)
            await _process_delayed_entries(user_id, state, session)
            await _prepare_manual_entries(user_id, state, session)
            await asyncio.sleep(1.0)

        except asyncio.CancelledError:
            raise
        except (ConnectionError, TimeoutError) as exc:
            logger.warning("Conexão perdida user=%s: %s", user_id, exc)
            state["running"] = False
            session.connected = False
            state["message"] = "Conexão com a corretora perdida. Reconecte a conta."
            break
        except Exception as exc:  # noqa: BLE001
            logger.exception("Erro no scan loop: %s", exc)
            state["message"] = f"Erro temporário no scanner: {str(exc)[:140]}"
            await asyncio.sleep(2.0)

    logger.info("Scanner parado user=%s", user_id)


async def _start_scan_task(user_id: str) -> None:
    state = _state(user_id)
    old = _SCAN_TASKS.get(user_id)
    if old and not old.done():
        old.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await old
    _SCAN_TASKS[user_id] = asyncio.create_task(_scan_loop(user_id))


async def _stop_scan(user_id: str) -> None:
    state = _state(user_id)
    state["running"] = False
    task = _SCAN_TASKS.pop(user_id, None)
    if task and not task.done():
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task


async def _start_scan_with_config(
    user_id: str,
    *,
    timeframe: str,
    min_confidence: int,
    auto_trade: bool,
    amount: float,
    target_gain: float,
    max_loss: float,
    new_session: bool,
    progression_mode: str = "none",
    soros_steps: int = 1,
    auto_authorized: bool = False,
) -> dict:
    if timeframe != "M1":
        raise HTTPException(status_code=422, detail="O Purple Signal opera exclusivamente no timeframe M1.")
    if auto_trade and not auto_authorized:
        raise HTTPException(status_code=403, detail="Modo automático exige autorização por senha no servidor.")
    session = _BROKER_SESSIONS.get(user_id)
    if not session or not session.connected:
        raise HTTPException(
            status_code=400,
            detail="Conecte uma corretora antes de iniciar o scanner",
        )

    if not session.assets:
        raise HTTPException(
            status_code=409,
            detail="A corretora conectou, mas não confirmou ativos de Mercado Aberto nem OTC. Atualize a conexão; nenhuma lista fictícia será usada.",
        )

    # Não bloquear conta real/demo com saldo em cache: a corretora é a
    # autoridade final no envio. O modo simulado valida o saldo em place_trade.

    state = _state(user_id)
    if state["running"]:
        return {
            "ok": True,
            "running": True,
            "message": "Scanner já está em execução",
            "session_id": state["session_id"],
        }

    if new_session:
        _start_new_session(state, "Nova sessão iniciada")

    # Uma nova ativação inicia uma varredura realmente completa: não reutiliza
    # candles nem timestamps antigos como se fossem dados recém-consultados.
    state["candles"] = {}
    state["live_candles"] = {}
    state["candle_fetch_ts"] = {}

    state.update(
        {
            "running": True,
            "paused": False,
            "timeframe": timeframe,
            "min_confidence": min_confidence,
            "auto_trade": auto_trade,
            "amount": amount,
            "target_gain": target_gain,
            "max_loss": max_loss,
            "progression_mode": progression_mode,
            "soros_steps": soros_steps,
            "progression_level": 0,
            "progression_profit_pool": 0.0,
            "message": "Iniciando varredura do mercado...",
        }
    )

    await _refresh_risk_state(user_id)
    await _start_scan_task(user_id)

    return {
        "ok": True,
        "running": True,
        "message": "Análise iniciada",
        "session_id": state["session_id"],
    }


# ---------------------------------------------------------------------------
# Rotas de autenticação
# ---------------------------------------------------------------------------



@api.get("/market-news")
async def market_news(pair: str = Query(default="ALL", max_length=24), user=Depends(get_current_user)):
    """Notícias Forex e calendário econômico externos; não depende da corretora."""
    normalized = pair.upper().replace("/", "").replace("-OTC", "")
    if normalized != "ALL" and normalized not in {"EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "EURJPY", "EURGBP", "GBPJPY"}:
        raise HTTPException(status_code=422, detail="Par não suportado para notícias.")
    return get_market_news(normalized)


@api.get("/")
async def api_root():
    return {"service": "Purple Signal Analyst", "status": "ok"}


@api.post("/auth/register")
async def register(payload: RegisterIn, response: Response):
    email = payload.email.lower()
    if await db.users.find_one({"email": email}):
        raise HTTPException(status_code=400, detail="E-mail já cadastrado")

    user = {
        "id": str(uuid.uuid4()),
        "email": email,
        "name": payload.name,
        "password_hash": hash_password(payload.password),
        "role": "user",
        "created_at": iso_now(),
    }
    await db.users.insert_one(user)

    token = make_token(user["id"], user["email"])
    set_auth_cookie(response, token)
    return {
        "token": token,
        "user": {
            "id": user["id"],
            "email": email,
            "name": user["name"],
            "role": "user",
        },
    }


@api.post("/auth/login")
async def login(payload: LoginIn, response: Response):
    email = payload.email.lower()
    user = await db.users.find_one({"email": email})

    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Credenciais inválidas")

    token = make_token(user["id"], user["email"])
    set_auth_cookie(response, token)

    return {
        "token": token,
        "user": {
            "id": user["id"],
            "email": email,
            "name": user["name"],
            "role": user.get("role", "user"),
        },
    }


@api.post("/auth/logout")
async def logout(response: Response):
    response.delete_cookie("access_token", path="/")
    return {"ok": True}


@api.get("/auth/me")
async def me(user=Depends(get_current_user)):
    return {"user": user}


# ---------------------------------------------------------------------------
# Rotas da corretora
# ---------------------------------------------------------------------------

@api.post("/broker/connect")
async def broker_connect(
    payload: BrokerConnectIn,
    user=Depends(get_current_user),
):
    user_id = user["id"]
    old = _BROKER_SESSIONS.pop(user_id, None)

    if old:
        await _stop_scan(user_id)
        disconnect_broker(old)

    try:
        session = await connect_broker(
            payload.broker,
            payload.email,
            payload.password,
            payload.account_type,
            payload.simulate,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except ConnectionError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    _BROKER_SESSIONS[user_id] = session
    return _session_out(session)


@api.post("/broker/disconnect")
async def broker_disconnect(user=Depends(get_current_user)):
    user_id = user["id"]
    await _stop_scan(user_id)

    state = _state(user_id)
    state["best"] = None
    state["ranking"] = []
    state["paused"] = False
    state["auto_trade"] = False
    state["message"] = "Desconectado"

    session = _BROKER_SESSIONS.pop(user_id, None)
    if session:
        disconnect_broker(session)

    return {"ok": True, "connected": False}


@api.get("/broker/status")
async def broker_status(
    refresh: bool = Query(default=False),
    user=Depends(get_current_user),
):
    session = _BROKER_SESSIONS.get(user["id"])
    if not session or not session.connected:
        return {
            "connected": False,
            "session": {"connected": False},
            "message": "Nenhuma corretora conectada",
        }

    if refresh:
        try:
            await refresh_balance(session)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Falha ao atualizar saldo da corretora: %s", exc)
            raise HTTPException(
                status_code=502,
                detail=f"Não foi possível atualizar o saldo diretamente na corretora: {str(exc)[:160]}",
            )

    output = _session_out(session)
    return {
        **output,
        "session": output,
        "balance_refreshed": bool(refresh),
        "balance_updated_at": iso_now() if refresh else None,
    }


@api.post("/broker/refresh-assets")
async def broker_refresh_assets(user=Depends(get_current_user)):
    session = _BROKER_SESSIONS.get(user["id"])
    if not session or not session.connected:
        raise HTTPException(status_code=400, detail="Corretora desconectada")
    try:
        counts = await refresh_market_assets(session)
    except ConnectionError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        logger.exception("Falha ao atualizar ativos disponíveis na corretora")
        raise HTTPException(status_code=502, detail=f"Não foi possível atualizar os ativos: {str(exc)[:160]}")
    state = _state(user["id"])
    state["message"] = "Lista de ativos atualizada pela corretora."
    return {"ok": True, "message": "Dados de mercado atualizados diretamente da corretora.", **counts}


@api.post("/broker/refresh-balance")
async def broker_refresh_balance(user=Depends(get_current_user)):
    session = _BROKER_SESSIONS.get(user["id"])
    if not session or not session.connected:
        raise HTTPException(status_code=400, detail="Corretora desconectada")

    try:
        await refresh_balance(session)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Erro ao atualizar saldo diretamente na corretora")
        raise HTTPException(
            status_code=502,
            detail=f"Falha ao consultar saldo na corretora: {str(exc)[:160]}",
        )

    output = _session_out(session)
    return {
        "ok": True,
        **output,
        "session": output,
        "balance_refreshed": True,
        "balance_updated_at": iso_now(),
    }


# ---------------------------------------------------------------------------
# Rotas do scanner
# ---------------------------------------------------------------------------

@api.put("/scan/config")
async def scan_config(payload: ScanConfigIn, user=Depends(get_current_user)):
    state = _state(user["id"])
    state.update({
        "timeframe": "M1",
        "min_confidence": payload.min_confidence,
        "amount": payload.amount,
        "target_gain": payload.target_gain,
        "max_loss": payload.max_loss,
        "progression_mode": payload.progression_mode,
        "soros_steps": payload.soros_steps,
    })
    state["progression_level"] = 0
    state["progression_profit_pool"] = 0.0
    await _refresh_risk_state(user["id"])
    return {"ok": True, "message": "Configurações salvas no servidor."}


@api.post("/scan/start")
async def scan_start(
    payload: ScanStartIn,
    user=Depends(get_current_user),
):
    if payload.auto_trade:
        raise HTTPException(status_code=403, detail="Use /robot/start com a senha geral para habilitar o modo automático.")
    return await _start_scan_with_config(
        user["id"],
        timeframe="M1",
        min_confidence=payload.min_confidence,
        auto_trade=False,
        amount=payload.amount,
        target_gain=payload.target_gain,
        max_loss=payload.max_loss,
        new_session=True,
        progression_mode=payload.progression_mode,
        soros_steps=payload.soros_steps,
    )


@api.post("/scan/rescan")
async def scan_rescan(user=Depends(get_current_user)):
    """Executa uma nova varredura completa sem apagar sessão nem histórico."""
    user_id = user["id"]
    state = _state(user_id)
    session = _BROKER_SESSIONS.get(user_id)
    if not session or not session.connected:
        raise HTTPException(status_code=400, detail="Conecte uma corretora antes de iniciar uma nova varredura.")

    was_running = bool(state.get("running"))
    await _refresh_risk_state(user_id)
    if state.get("auto_trade") and not was_running:
        raise HTTPException(status_code=403, detail="O modo automático foi interrompido. Reautorize-o antes de reiniciar a varredura.")
    if state.get("auto_trade") and state.get("risk_halted"):
        raise HTTPException(status_code=423, detail="Nova varredura automática indisponível: proteção diária ativada.")

    # Interrompe o ciclo anterior e descarta apenas cache/resultados de scanner.
    # A sessão, o histórico, as operações e a deduplicação por candle são preservados.
    await _stop_scan(user_id)
    state["candles"] = {}
    state["live_candles"] = {}
    state["candle_fetch_ts"] = {}
    state["ranking"] = []
    state["best"] = None
    state["scan_progress"] = {
        "total": len(session.assets), "fetched": 0, "analyzed": 0,
        "remaining": len(session.assets), "errors": 0,
    }
    state["message"] = "Nova varredura solicitada; atualizando e reavaliando os ativos disponíveis."

    return await _start_scan_with_config(
        user_id,
        timeframe="M1",
        min_confidence=int(state.get("min_confidence") or 60),
        auto_trade=bool(state.get("auto_trade")),
        amount=float(state.get("amount") or 0),
        target_gain=float(state.get("target_gain") or 0),
        max_loss=float(state.get("max_loss") or 0),
        new_session=False,
        progression_mode=str(state.get("progression_mode") or "none"),
        soros_steps=int(state.get("soros_steps") or 1),
        auto_authorized=bool(state.get("auto_trade")),
    )


@api.post("/scan/stop")
async def scan_stop(user=Depends(get_current_user)):
    user_id = user["id"]
    await _stop_scan(user_id)

    state = _state(user_id)
    state["paused"] = False
    state["auto_trade"] = False
    state["message"] = "Scanner parado"

    return {"ok": True, "running": False, "message": state["message"]}


@api.get("/scan/state")
async def scan_state(user=Depends(get_current_user)):
    user_id = user["id"]
    state = await _refresh_risk_state(user_id)

    tf = "M1"
    state["timeframe"] = "M1"
    tf_seconds = TIMEFRAME_SECONDS["M1"]
    now_ts = int(utc_now().timestamp())
    candle_close_ts = (now_ts // tf_seconds + 1) * tf_seconds

    session_query = {
        "user_id": user_id,
        "session_id": state["session_id"],
    }
    wins = await db.signals.count_documents({**session_query, "result": "WIN"})
    losses = await db.signals.count_documents({**session_query, "result": "LOSS"})
    pending = await db.signals.count_documents({
        **session_query,
        "result": "PENDENTE",
        "approval_status": {"$nin": ["REJEITADO", "EXPIRADO", "FALHA"]},
    })
    total = wins + losses

    session = _BROKER_SESSIONS.get(user_id)
    asset_counts = {
        "open": len(session.market_assets.get("open", [])) if session else 0,
        "otc": len(session.market_assets.get("otc", [])) if session else 0,
        "crypto": len(session.market_assets.get("crypto", [])) if session else 0,
    }

    return {
        "running": state["running"],
        "paused": state["paused"],
        "timeframe": tf,
        "min_confidence": state["min_confidence"],
        "auto_trade": state["auto_trade"],
        "auto_trade_password_configured": bool(os.environ.get("AUTO_TRADE_PASSWORD")),
        "amount": state["amount"],
        "target_gain": state["target_gain"],
        "max_loss": state["max_loss"],
        "progression_mode": state.get("progression_mode", "none"),
        "soros_steps": state.get("soros_steps", 1),
        "progression_level": state.get("progression_level", 0),
        "progression_next_amount": _next_progression_amount(state),
        "last_scan_ts": state["last_scan_ts"],
        "candle_close_ts": candle_close_ts,
        "server_time": now_ts,
        "best": state["best"],
        "ranking": state["ranking"],
        "scan_progress": state.get("scan_progress", {}),
        "asset_counts": asset_counts,
        "message": state["message"],
        "daily_profit": state["daily_profit"],
        "risk_halted": state["risk_halted"],
        "risk_reason": state["risk_reason"],
        "session_id": state["session_id"],
        "session_started_at": state["session_started_at"],
        "session_reason": state["session_reason"],
        "session_stats": {
            "wins": wins,
            "losses": losses,
            "pending": pending,
            "total": total,
            "winrate": round(wins * 100 / total, 1) if total else 0,
        },
    }



# ---------------------------------------------------------------------------
# Assistente conversacional: interpretação determinística dos pedidos
# ---------------------------------------------------------------------------

def _assistant_strategy_intent(request_text: str) -> dict:
    """Mapeia linguagem natural para módulos reais já calculados pelo strategy.py."""
    raw = (request_text or "").strip()
    normalized = raw.lower()
    for source, target in (("á", "a"), ("à", "a"), ("ã", "a"), ("â", "a"),
                           ("é", "e"), ("ê", "e"), ("í", "i"), ("ó", "o"),
                           ("ô", "o"), ("õ", "o"), ("ú", "u"), ("ç", "c")):
        normalized = normalized.replace(source, target)
    groups = {
        "medias": ("media", "ema", "sma", "cruzamento"),
        "rsi": ("rsi", "sobrecompra", "sobrevenda", "divergencia"),
        "kdj": ("kdj", "estocastico", "stochastic"),
        "tendencia": ("tendencia", "adx", "dmi", "di+", "di-", "forca direcional"),
        "fluxo": ("fluxo", "volume", "agressao", "pressao compradora", "pressao vendedora", "order flow"),
        "reversao": ("reversao", "reverter", "virada", "exaustao", "topo", "fundo"),
        "estrutura": ("estrutura", "liquidez", "order block", "smart money", "fvg", "suporte", "resistencia"),
        "candles": ("candle", "candlestick", "price action", "acao do preco"),
    }
    selected = [name for name, words in groups.items() if any(word in normalized for word in words)]
    if not selected or any(word in normalized for word in ("analise completa", "analise geral", "todos os indicadores", "varredura completa")):
        selected = list(groups)
        mode = "COMPLETA"
    else:
        mode = "COMBINADA" if len(selected) > 1 else selected[0].upper()
    periods = []
    if "media" in normalized or "ema" in normalized or "sma" in normalized:
        periods = sorted({int(value) for value in re.findall(r"(?<!\d)(\d{1,3})(?!\d)", normalized) if 2 <= int(value) <= 200})
        if not periods:
            periods = [9, 20]
    return {
        "mode": mode, "modules": selected,
        "moving_average_type": "SMA" if "sma" in normalized else "EMA",
        "moving_average_periods": periods, "request": raw[:500],
    }


def _assistant_strategy_findings(intent: dict, indicators: dict, candles: list[dict]) -> list[str]:
    findings = []
    selected = set(intent["modules"])
    direction = str(indicators.get("candidate_direction") or "NEUTRO").upper()
    if "medias" in selected:
        closes = pd.Series([float(c.get("close", 0) or 0) for c in candles], dtype="float64")
        for period in intent["moving_average_periods"]:
            if len(closes) < period:
                continue
            if intent["moving_average_type"] == "SMA":
                series = sma(closes, period)
            elif period == 9:
                series = pd.Series([indicators.get("ema9")], dtype="float64")
            elif period == 20:
                series = pd.Series([indicators.get("ema20")], dtype="float64")
            elif period == 100:
                series = pd.Series([indicators.get("ema100")], dtype="float64")
            else:
                series = closes.ewm(span=period, adjust=False, min_periods=period).mean()
            value = float(series.iloc[-1])
            findings.append(f"{intent['moving_average_type']} {period}: {value:.8f}")
        if intent["moving_average_type"] == "EMA" and intent["moving_average_periods"] == [9, 20]:
            findings.append(f"Alinhamento do motor EMA 9/20: {indicators.get('ema_confirmation', 'indisponível')}.")
    if "rsi" in selected:
        findings.append(f"RSI {indicators.get('rsi_period', 14)}: {indicators.get('rsi', '—')}; direção: {indicators.get('rsi_direction', 'indisponível')}; estado: {indicators.get('rsi_status', 'indisponível')}.")
    if "kdj" in selected:
        findings.append(f"KDJ K/D/J: {indicators.get('kdj_k', '—')} / {indicators.get('kdj_d', '—')} / {indicators.get('kdj_j', '—')}; direção: {indicators.get('kdj_direction', 'indisponível')}.")
    if "tendencia" in selected:
        findings.append(f"Tendência: {indicators.get('trend_direction', indicators.get('ema100_direction', 'indisponível'))}; ADX: {indicators.get('adx', '—')}; força: {indicators.get('trend_strength', '—')}.")
    if "fluxo" in selected:
        findings.append(f"Fluxo: {indicators.get('flow_direction', indicators.get('market_flow', 'indisponível'))}; pressão: {indicators.get('flow_pressure', '—')}.")
    if "reversao" in selected:
        findings.append(f"Alerta de reversão: {indicators.get('reversal_alert_status', 'indisponível')}; direção: {indicators.get('reversal_alert_direction', 'NEUTRO')}; confirmações: {indicators.get('reversal_alert_confirmations', '—')}.")
    if "estrutura" in selected:
        findings.append(f"Estrutura: {indicators.get('market_structure_direction', 'indisponível')}; liquidez: {indicators.get('liquidity_sweep_direction', 'indisponível')}.")
    if "candles" in selected:
        findings.append(f"Pressão dos candles: {indicators.get('candle_strength_direction', 'indisponível')}; força compradora/vendedora: {indicators.get('buyer_strength_score', '—')} / {indicators.get('seller_strength_score', '—')}.")
    findings.append(f"Direção candidata consolidada pelo motor: {direction}.")
    return findings



def _assistant_requested_strategy_pass(intent: dict, indicators: dict, direction: str) -> tuple[bool, str]:
    """Exige confirmação dos indicadores explicitamente solicitados, sem afrouxar o motor."""
    if direction not in {"CALL", "PUT"}:
        return False, "A estratégia não definiu uma direção de compra ou venda."
    modules = set(intent.get("modules") or [])
    if intent.get("mode") == "COMPLETA":
        return True, "A análise completa será validada pelo motor principal."

    up = direction == "CALL"
    expected = "UP" if up else "DOWN"
    if "rsi" in modules and "kdj" in modules:
        aligned = bool(
            indicators.get("rsi_kdj_bullish_alignment" if up else "rsi_kdj_bearish_alignment")
            or (
                indicators.get("momentum_reversal_override")
                and str(indicators.get("momentum_reversal_direction") or "").upper() == direction
            )
        )
        if not aligned:
            return False, "RSI e KDJ não confirmaram alinhamento conjunto para a direção encontrada."
    else:
        if "rsi" in modules:
            rsi_ok = (
                str(indicators.get("rsi_direction") or "").upper() == expected
                or bool(indicators.get("rsi_oversold_trigger" if up else "rsi_overbought_trigger"))
                or bool(indicators.get("rsi_extreme_call_trigger" if up else "rsi_extreme_put_trigger"))
            )
            if not rsi_ok:
                return False, "O RSI solicitado não confirmou a direção da entrada."
        if "kdj" in modules:
            kdj_direction = str(indicators.get("kdj_fast_direction") or "").upper()
            kdj_slow = str(indicators.get("kdj_direction") or "").upper()
            kdj_ok = (
                kdj_direction == expected
                or kdj_slow == direction
                or bool(indicators.get("kdj_cross_up" if up else "kdj_cross_down"))
                or bool(indicators.get("kdj_j_cross_up_k_and_d" if up else "kdj_j_cross_down_k_and_d"))
            )
            if not kdj_ok:
                return False, "O KDJ solicitado não confirmou a direção da entrada."

    if "reversao" in modules:
        reversal_ok = (
            str(indicators.get("reversal_alert_status") or "").upper() == "CONFIRMED"
            and str(indicators.get("reversal_alert_direction") or "").upper() == direction
        )
        if not reversal_ok:
            return False, "O alerta de reversão ainda não está confirmado na direção encontrada."
    return True, "Todos os indicadores explicitamente solicitados confirmaram a direção."


# ---------------------------------------------------------------------------
# Assistente conversacional: consulta pontual ao motor de estratégia
# ---------------------------------------------------------------------------

@api.get("/assistant/scan")
async def assistant_scan(
    asset: str = Query(min_length=2, max_length=80),
    request_text: str = Query(default="", alias="request", max_length=500),
    user=Depends(get_current_user),
):
    """Interpreta o pedido, valida os critérios e encaminha pelo executor oficial."""
    user_id = user["id"]
    session = _BROKER_SESSIONS.get(user_id)
    if not session or not session.connected:
        raise HTTPException(status_code=409, detail="Conecte uma corretora antes de solicitar a varredura.")

    requested = re.sub(r"[^A-Z0-9]", "", asset.upper())
    matched_asset = next(
        (item for item in session.assets
         if re.sub(r"[^A-Z0-9]", "", str(item).upper()) == requested),
        None,
    )
    if not matched_asset:
        raise HTTPException(
            status_code=404,
            detail=f"{asset.upper()} não consta entre os ativos disponibilizados pela corretora conectada.",
        )

    try:
        fetched_candles = await get_candles(session, matched_asset, "M1", count=120)
    except Exception as exc:
        logger.exception("Falha na varredura conversacional do ativo %s", matched_asset)
        raise HTTPException(status_code=502, detail=f"Não foi possível consultar candles: {str(exc)[:160]}")

    if not fetched_candles:
        raise HTTPException(status_code=502, detail="A corretora não retornou candles para esse ativo.")

    state = _state(user_id)
    # Guarda os candles recém-consultados da corretora para a revalidação final
    # exigida pelo fluxo semiautomático de confirmação.
    state.setdefault("live_candles", {})[matched_asset] = fetched_candles
    now_ts = int(utc_now().timestamp())
    candles = [
        candle for candle in fetched_candles
        if int(candle.get("ts", 0)) > 0
        and int(candle.get("ts", 0)) + TIMEFRAME_SECONDS["M1"] <= now_ts
    ]
    if not candles:
        raise HTTPException(status_code=502, detail="Ainda não há candles M1 fechados suficientes para analisar esse ativo.")

    quality = score_asset(candles)
    analysis = _analyze_last_three_closed(candles) if quality.get("qualified") else {
        "ready": False, "direction": "NEUTRO", "confidence": 0, "indicators": {},
        "entry_confirmed": False,
    }
    indicators = analysis.get("indicators") or {}
    intent = _assistant_strategy_intent(request_text)
    direction = str(analysis.get("direction") or "NEUTRO").upper()
    requested_passed, requested_reason = _assistant_requested_strategy_pass(intent, indicators, direction)
    min_confidence = float(state.get("min_confidence") or 60)
    motor_confirmed = bool(
        quality.get("qualified")
        and analysis.get("ready")
        and analysis.get("entry_confirmed")
        and direction in {"CALL", "PUT"}
        and float(analysis.get("confidence") or 0) >= min_confidence
    )
    execution_ready = bool(motor_confirmed and requested_passed)
    execution = {
        "mode": "MANUAL" if not state.get("running") and not state.get("auto_trade") else
                "AUTOMATICO" if state.get("auto_trade") else "SEMIAUTOMATICO",
        "status": "ANALISE_ONLY",
        "message": "Análise concluída; nenhuma ordem foi enviada.",
        "signal_id": None,
        "order_id": None,
    }

    duplicate_signal = None
    if execution_ready and not state.get("paused"):
        duplicate_signal = await db.signals.find_one({
            "user_id": user_id,
            "session_id": state["session_id"],
            "asset": matched_asset,
            "candle_ts": int(candles[-1].get("ts") or 0),
        }, {"_id": 0, "id": 1, "approval_status": 1})
        if duplicate_signal:
            execution_ready = False
            execution.update({
                "status": "DUPLICADO",
                "signal_id": duplicate_signal.get("id"),
                "message": "Este ativo já gerou uma oportunidade neste candle. Nenhuma ordem duplicada foi enviada.",
            })

    if execution_ready and not state.get("paused"):
        best = {
            "asset": matched_asset,
            "market_type": market_type_for_asset(matched_asset),
            "direction": direction,
            "confidence": float(analysis.get("confidence") or 0),
            "price": float(candles[-1].get("close") or 0),
            "candle_ts": int(candles[-1].get("ts") or 0),
            "indicators": indicators,
            "scanner_snapshot": {
                "source": "PURPLE_AI_CHAT",
                "requested_strategy": intent,
                "requested_strategy_passed": True,
            },
        }
        doc = _signal_doc(user_id, best, "M1", session, state)
        doc["source"] = "PURPLE_AI_CHAT"
        doc["requested_strategy"] = intent
        doc["entry_review"] = {
            **(doc.get("entry_review") or {}),
            "status": "CONFIRMADO_PELO_PURPLE_AI",
            "requested_strategy_reason": requested_reason,
            "final_direction": direction,
            "final_confirmation": indicators.get("final_entry_confirmation"),
            "signal_candle_ts": int(candles[-1].get("ts") or 0),
            "checked_candles": [int(c.get("ts") or 0) for c in candles[-3:]],
        }

        if state.get("auto_trade"):
            if state.get("paused"):
                execution.update({"status": "BLOQUEADO", "message": "Robô pausado; nenhuma ordem foi enviada."})
            else:
                doc["approval_status"] = "EXECUTANDO_REAVALIACAO"
                doc["expires_at"] = (utc_now() + timedelta(seconds=TIMEFRAME_SECONDS["M1"])).isoformat()
                await db.signals.insert_one(doc)
                await _execute_revaluation_order(user_id, state, session, doc, doc["entry_review"])
                saved = await db.signals.find_one({"id": doc["id"], "user_id": user_id}, {"_id": 0})
                saved_trade = (saved or {}).get("trade") or {}
                saved_status = str((saved or {}).get("approval_status") or "FALHA")
                execution.update({
                    "status": saved_status,
                    "signal_id": doc["id"],
                    "order_id": saved_trade.get("order_id"),
                    "message": (
                        "Ordem aceita pela corretora." if saved_status == "AUTOMATICO_ENVIADO"
                        else str(saved_trade.get("error") or (saved or {}).get("entry_review", {}).get("error")
                                 or "A execução foi bloqueada pelo executor oficial.")
                    ),
                })
        elif state.get("running"):
            # O semiautomático cria uma aprovação; a rota de confirmação existente
            # revalida novamente os candles antes de chamar o mesmo executor.
            doc["approval_status"] = "AGUARDANDO_CONFIRMACAO"
            doc["entry_preparation"] = {
                "status": "PREPARADA",
                "seconds_before_close": 0,
                "prepared_at": iso_now(),
                "reason": "PURPLE AI confirmou os critérios solicitados; aguardando autorização do operador.",
            }
            doc["expires_at"] = (utc_now() + timedelta(seconds=TIMEFRAME_SECONDS["M1"])).isoformat()
            await db.signals.insert_one(doc)
            execution.update({
                "status": "AGUARDANDO_CONFIRMACAO",
                "signal_id": doc["id"],
                "message": "Oportunidade confirmada; aguardando sua aprovação no painel de sinais.",
            })
        else:
            execution.update({
                "status": "ANALISE_ONLY",
                "message": "Modo manual: oportunidade identificada, mas nenhuma ordem ou aprovação automática foi criada.",
            })
    elif not execution_ready and execution.get("status") != "DUPLICADO":
        execution.update({
            "status": "CRITERIOS_NAO_ATINGIDOS",
            "message": (
                requested_reason if not requested_passed
                else "O motor principal, a qualidade, a confiança mínima ou a confirmação final ainda não aprovaram a entrada."
            ),
        })
    elif state.get("paused"):
        execution.update({"status": "BLOQUEADO", "message": "Robô pausado; nenhuma ordem foi enviada."})

    return {
        "asset": matched_asset,
        "interpreted_strategy": intent,
        "strategy_findings": _assistant_strategy_findings(intent, indicators, candles),
        "requested_strategy_passed": bool(requested_passed),
        "requested_strategy_reason": requested_reason,
        "requested_asset": asset.upper(),
        "broker": session.broker,
        "account_type": session.account_type,
        "timeframe": "M1",
        "candles_analyzed": len(candles),
        "qualified": bool(quality.get("qualified")),
        "quality_reason": quality.get("reason"),
        "direction": direction,
        "candidate_direction": str(analysis.get("candidate_direction") or indicators.get("candidate_direction") or "NEUTRO").upper(),
        "ready": bool(analysis.get("ready")),
        "entry_confirmed": bool(analysis.get("entry_confirmed")),
        "confidence": float(analysis.get("confidence") or 0),
        "candidate_stage": indicators.get("candidate_stage"),
        "indicators": {
            key: indicators.get(key) for key in (
                "rsi", "rsi_direction", "rsi_status", "rsi_kdj_bullish_alignment",
                "rsi_kdj_bearish_alignment", "kdj_k", "kdj_d", "kdj_j",
                "kdj_direction", "kdj_fast_direction", "ema9", "ema20",
                "rsi_kdj_j_cross_priority", "reversal_alert_status",
                "reversal_alert_direction", "final_entry_confirmation",
                "final_entry_confirmation_reason",
            ) if key in indicators
        },
        "three_candle_check": analysis.get("three_candle_check") or indicators.get("three_candle_check"),
        "execution": execution,
        "orders_sent": bool(execution.get("order_id")),
        "source": "candles da corretora conectada",
    }


# ---------------------------------------------------------------------------
# Rotas de controle do robô
# ---------------------------------------------------------------------------

@api.post("/robot/start")
async def robot_start(
    payload: RobotConfigIn,
    user=Depends(get_current_user),
):
    user_id = user["id"]
    configured_password = os.environ.get("AUTO_TRADE_PASSWORD", "")
    if not configured_password:
        raise HTTPException(status_code=503, detail="Senha geral do modo automático não foi configurada no servidor.")
    if not hmac.compare_digest(payload.password, configured_password):
        raise HTTPException(status_code=401, detail="Senha geral do modo automático inválida.")

    state = _state(user_id)
    session = _BROKER_SESSIONS.get(user_id)
    if not session or not session.connected:
        raise HTTPException(status_code=400, detail="A sessão da corretora não está conectada. Reconecte antes de ativar o automático.")
    if not session.assets:
        raise HTTPException(status_code=409, detail="A corretora não confirmou ativos disponíveis. Atualize os ativos antes de ativar o automático.")
    if state.get("risk_halted"):
        raise HTTPException(status_code=423, detail="Robô bloqueado pela proteção diária: " + state["risk_reason"])

    if state["running"]:
        state.update({"auto_trade": True, "paused": False, "amount": payload.amount,
                      "target_gain": payload.target_gain, "max_loss": payload.max_loss,
                      "progression_mode": payload.progression_mode,
                      "soros_steps": payload.soros_steps,
                      "progression_level": 0, "progression_profit_pool": 0.0,
                      "timeframe": "M1"})
        # Recupera o scanner se o estado persistido em memória disser running,
        # mas a task tiver terminado/perdido. Evita ativação "fantasma".
        task = _SCAN_TASKS.get(user_id)
        if task is None or task.done():
            state["candles"] = {}
            state["live_candles"] = {}
            state["candle_fetch_ts"] = {}
            state["message"] = "Autorização aceita; recuperando o processo de varredura automática..."
            await _start_scan_task(user_id)
        return {"ok": True, "message": "Modo automático autorizado; scanner ativo em M1.", "running": True}

    return await _start_scan_with_config(
        user_id, timeframe="M1", min_confidence=state["min_confidence"],
        auto_trade=True, amount=payload.amount, target_gain=payload.target_gain,
        max_loss=payload.max_loss, new_session=True,
        progression_mode=payload.progression_mode,
        soros_steps=payload.soros_steps,
        auto_authorized=True,
    )


@api.post("/robot/stop")
async def robot_stop(user=Depends(get_current_user)):
    state = _state(user["id"])
    state["auto_trade"] = False
    state["paused"] = False
    state["message"] = "Robô automático desativado; scanner analítico preservado."
    return {
        "ok": True,
        "auto_trade": False,
        "running": state["running"],
        "message": state["message"],
    }


@api.post("/robot/pause")
async def robot_pause(user=Depends(get_current_user)):
    state = _state(user["id"])
    if not state["running"]:
        raise HTTPException(status_code=400, detail="Inicie o scanner antes de pausar.")

    state["paused"] = not state["paused"]
    state["message"] = (
        "Robô pausado. Ordens novas bloqueadas; sinais pendentes continuam sendo acompanhados."
        if state["paused"]
        else "Robô retomado."
    )
    return {
        "ok": True,
        "paused": state["paused"],
        "message": state["message"],
    }


@api.post("/robot/reset")
async def robot_reset(user=Depends(get_current_user)):
    user_id = user["id"]
    state = _state(user_id)
    await _ensure_session_can_reset(user_id)

    # Nova sessão lógica: preserva os registros anteriores e a aprendizagem.
    # A proteção diária de risco continua acumulada para não contornar limites.
    _start_new_session(state, "Novo teste do robô iniciado")
    state["progression_level"] = 0
    state["progression_profit_pool"] = 0.0
    await _refresh_risk_state(user_id)

    return {
        "ok": True,
        "session_id": state["session_id"],
        "session_started_at": state["session_started_at"],
        "message": "Novo teste iniciado. Placar da sessão zerado; histórico anterior e aprendizagem preservados.",
    }


@api.post("/sessions/start")
async def session_start(
    payload: SessionStartIn,
    user=Depends(get_current_user),
):
    user_id = user["id"]
    await _ensure_session_can_reset(user_id)
    state = _state(user_id)
    _start_new_session(state, payload.reason)
    state["progression_level"] = 0
    state["progression_profit_pool"] = 0.0
    await _refresh_risk_state(user_id)
    return {
        "ok": True,
        "session_id": state["session_id"],
        "session_started_at": state["session_started_at"],
        "message": payload.reason,
    }


# ---------------------------------------------------------------------------
# Histórico atual e arquivo de sessões
# ---------------------------------------------------------------------------

def _history_stats(items: list[dict]) -> dict:
    wins = sum(1 for item in items if item.get("result") == "WIN")
    losses = sum(1 for item in items if item.get("result") == "LOSS")
    total = wins + losses

    profit = 0.0
    for item in items:
        try:
            profit += float(item.get("profit") or (item.get("trade") or {}).get("profit") or 0)
        except (TypeError, ValueError):
            continue

    return {
        "wins": wins,
        "losses": losses,
        "pending": sum(1 for item in items if item.get("result") == "PENDENTE"),
        "total": total,
        "winrate": round(wins * 100 / total, 1) if total else 0,
        "profit": round(profit, 2),
    }


@api.post("/signals/{signal_id}/confirm")
async def confirm_signal(signal_id: str, user=Depends(get_current_user)):
    user_id = user["id"]
    state = _state(user_id)
    session = _BROKER_SESSIONS.get(user_id)
    if not session or not session.connected:
        raise HTTPException(status_code=400, detail="Conecte a corretora antes de confirmar o sinal.")
    if state.get("paused"):
        raise HTTPException(status_code=409, detail="Scanner pausado; confirmação bloqueada.")

    pending_doc = await db.signals.find_one(
        {"id": signal_id, "user_id": user_id, "result": "PENDENTE", "approval_status": "AGUARDANDO_CONFIRMACAO"},
        {"_id": 0},
    )
    if not pending_doc:
        raise HTTPException(status_code=409, detail="Sinal não está mais aguardando confirmação ou já foi processado.")
    preparation = pending_doc.get("entry_preparation") or {}
    if preparation.get("status") != "PREPARADA":
        raise HTTPException(status_code=409, detail="Sinal identificado. A ordem ainda está sendo preparada na janela de 20 segundos antes do fechamento da vela.")
    # A pré-validação ocorre em T-20s; antes do envio, confirma novamente o
    # candle mais recente para não encaminhar uma direção que já perdeu força.
    live_candles = state.get("live_candles", {}).get(pending_doc.get("asset")) or []
    if len(live_candles) < 102:
        raise HTTPException(status_code=409, detail="Aguardando atualização dos candles para validar a entrada.")
    fresh_analysis = _analyze_with_confirmed_momentum_reversal(live_candles)
    manual_indicators = fresh_analysis.get("indicators") or {}
    manual_status = str(manual_indicators.get("final_entry_confirmation", "NO_CANDIDATE")).upper()
    manual_direction = str(fresh_analysis.get("direction") or "NEUTRO").upper()
    if manual_direction not in {"CALL", "PUT"}:
        manual_direction = str(fresh_analysis.get("candidate_direction") or manual_indicators.get("candidate_direction") or "NEUTRO").upper()
    if not (
        bool(fresh_analysis.get("ready"))
        and manual_direction == str(pending_doc.get("direction") or "NEUTRO").upper()
        and manual_direction in {"CALL", "PUT"}
        and bool(manual_indicators.get("final_entry_confirmation_passed"))
        and manual_status in {"APPROVED", "CONFIRMED_AFTER_OPPOSING_FORCE"}
    ):
        # A validação manual declarou explicitamente este sinal perdido:
        # descarta o registro, sem deixar resíduos no histórico ou no recente.
        await db.signals.delete_one({
            "id": signal_id, "user_id": user_id,
            "result": "PENDENTE", "approval_status": "AGUARDANDO_CONFIRMACAO",
            "trade.order_id": {"$in": [None, ""]},
        })
        raise HTTPException(status_code=409, detail="O sinal perdeu a confirmação técnica e foi descartado. Nenhuma ordem foi enviada; aguarde um novo sinal.");

    claimed = await db.signals.update_one(
        {"id": signal_id, "user_id": user_id, "result": "PENDENTE", "approval_status": "AGUARDANDO_CONFIRMACAO", "expires_at": {"$gt": iso_now()}},
        {"$set": {"approval_status": "EXECUTANDO", "approved_at": iso_now()}},
    )
    if claimed.modified_count != 1:
        raise HTTPException(status_code=409, detail="Sinal não está mais aguardando confirmação ou já foi processado.")

    doc = await db.signals.find_one({"id": signal_id, "user_id": user_id}, {"_id": 0})
    doc["direction"] = manual_direction
    doc.setdefault("entry_review", {}).update({
        "status": "CONFIRMADO_MANUALMENTE",
        "final_direction": manual_direction,
        "final_confirmation": manual_status,
        "final_confirmation_reason": manual_indicators.get("final_entry_confirmation_reason"),
    })
    executed = await _auto_trade(user_id, state, session, doc, manual_confirmation=True)
    trade = doc.get("trade") or {"status": "BLOQUEADA", "order_id": None}
    approval_status = "CONFIRMADO" if executed and trade.get("order_id") else _order_approval_status(False, trade)
    # A duração M1 da operação começa quando a corretora aceita a ordem,
    # não quando o sinal foi inicialmente exibido para aprovação.
    if executed and trade.get("order_id"):
        doc["expires_at"] = (utc_now() + timedelta(seconds=TIMEFRAME_SECONDS["M1"])).isoformat()
    await db.signals.update_one(
        {"id": signal_id, "user_id": user_id, "approval_status": "EXECUTANDO"},
        {"$set": {"trade": trade, "direction": doc.get("direction"), "price": doc.get("price"),
                  "entry_review": doc.get("entry_review"), "approval_status": approval_status,
                  "result": "PENDENTE" if approval_status == "CONFIRMADO" else "FALHA",
                  "expires_at": doc.get("expires_at"), "approved_at": iso_now()}},
    )
    if not executed:
        if not trade.get("order_id") and str(trade.get("status") or "").upper() != "ENVIO_INDETERMINADO":
            await db.signals.delete_one({
                "id": signal_id, "user_id": user_id,
                "trade.order_id": {"$in": [None, ""]},
                "approval_status": {"$ne": "ENVIO_INDETERMINADO"},
            })
        raise HTTPException(status_code=409, detail=state.get("message", "A ordem não foi enviada."))
    return {"ok": True, "approval_status": approval_status, "trade": trade, "message": "Confirmação registrada e ordem enviada."}


@api.post("/signals/{signal_id}/reject")
async def reject_signal(signal_id: str, payload: Optional[SignalDecisionIn] = None, user=Depends(get_current_user)):
    removed = await db.signals.delete_one({
        "id": signal_id, "user_id": user["id"], "result": "PENDENTE",
        "approval_status": "AGUARDANDO_CONFIRMACAO", "trade.order_id": {"$in": [None, ""]},
    })
    if removed.deleted_count != 1:
        raise HTTPException(status_code=409, detail="Sinal não está mais aguardando confirmação ou já possui envio de ordem.")
    return {"ok": True, "discarded": True, "message": "Sinal descartado e removido das listas recentes e dos históricos; nenhuma ordem foi enviada."}


@api.post("/signals/reset-study")
async def reset_signal_study(payload: SignalHistoryResetIn, user=Depends(get_current_user)):
    """Apaga somente sinais e operações; preserva integralmente a aprendizagem."""
    if payload.confirmation != "APAGAR HISTORICO DE OPERACOES":
        raise HTTPException(status_code=400, detail="Confirmação inválida.")
    user_id = user["id"]

    active_records = await db.signals.count_documents({
        "user_id": user_id,
        "$or": [
            {"approval_status": {"$in": ["AGUARDANDO_CONFIRMACAO", "EXECUTANDO"]}},
            {"trade.status": "ABERTA"},
        ],
    })
    if active_records:
        raise HTTPException(
            status_code=409,
            detail=f"Limpeza bloqueada: existem {active_records} sinais aguardando confirmação ou ordens abertas. Finalize ou resolva essas operações antes de apagar o histórico.",
        )

    deleted_signals = await db.signals.delete_many({"user_id": user_id})
    state = _state(user_id)
    _start_new_session(state, "Histórico operacional apagado; aprendizagem preservada")
    await _refresh_risk_state(user_id)
    return {
        "ok": True,
        "deleted_signals": deleted_signals.deleted_count,
        "learning_preserved": True,
        "session_id": state["session_id"],
        "message": f"{deleted_signals.deleted_count} registros operacionais apagados. A aprendizagem acumulada foi preservada.",
    }


@api.post("/brain/reset")
async def reset_learning_brain(payload: SignalHistoryResetIn, user=Depends(get_current_user)):
    """Zera somente a memória estatística; preserva sinais e operações."""
    if payload.confirmation != "ZERAR APRENDIZAGEM":
        raise HTTPException(status_code=400, detail="Confirmação inválida.")
    deleted = await db.strategy_brain_events.delete_many({"user_id": user["id"]})
    _QUANTUM_BRAIN_CACHE.pop(user["id"], None)
    return {
        "ok": True,
        "deleted_learning_events": deleted.deleted_count,
        "history_preserved": True,
        "message": f"Aprendizagem zerada: {deleted.deleted_count} registros removidos. Histórico operacional preservado.",
    }

@api.get("/signals/history")
async def signals_history(
    user=Depends(get_current_user),
    limit: int = Query(default=50, ge=1, le=500),
):
    state = _state(user["id"])
    query = {
        "user_id": user["id"],
        "session_id": state["session_id"],
        "result": {"$nin": ["REJEITADO", "FALHA", "DESCARTADO", "EXPIRADO"]},
        "approval_status": {"$nin": ["REJEITADO", "EXPIRADO", "FALHA"]},
    }
    stats_cursor = db.signals.find(query, {"_id": 0}).sort("ts", DESCENDING)
    all_session_items = await stats_cursor.to_list(length=5000)

    # O histórico contém operações válidas e sinais ativos; rejeições e expirações
    # anteriores ao envio são excluídas no próprio filtro do banco.
    history_items = all_session_items

    # A fila de aprovação continua separada para preservar o fluxo semiautomático.
    pending_approvals = [
        item for item in history_items
        if item.get("result") == "PENDENTE"
        and item.get("approval_status") == "AGUARDANDO_CONFIRMACAO"
    ]

    return {
        "items": history_items[:limit],
        "pending_approvals": pending_approvals,
        "stats": _history_stats(history_items),
        "session_id": state["session_id"],
        "session_started_at": state["session_started_at"],
    }


@api.get("/signals/sessions")
async def signals_sessions(
    user=Depends(get_current_user),
    limit: int = Query(default=100, ge=1, le=500),
):
    pipeline = [
        {"$match": {
            "user_id": user["id"], "session_id": {"$exists": True},
            "result": {"$nin": ["REJEITADO", "FALHA", "DESCARTADO", "EXPIRADO"]},
            "approval_status": {"$nin": ["REJEITADO", "EXPIRADO", "FALHA"]},
        }},
        {
            "$group": {
                "_id": "$session_id",
                "session_started_at": {"$first": "$session_started_at"},
                "first_signal_at": {"$min": "$ts"},
                "last_signal_at": {"$max": "$ts"},
                "signals": {"$sum": 1},
                "wins": {
                    "$sum": {"$cond": [{"$eq": ["$result", "WIN"]}, 1, 0]}
                },
                "losses": {
                    "$sum": {"$cond": [{"$eq": ["$result", "LOSS"]}, 1, 0]}
                },
            }
        },
        {"$sort": {"last_signal_at": -1}},
        {"$limit": limit},
    ]
    sessions = await db.signals.aggregate(pipeline).to_list(length=limit)

    for item in sessions:
        total = item.get("wins", 0) + item.get("losses", 0)
        item["session_id"] = item.pop("_id")
        item["winrate"] = round(item["wins"] * 100 / total, 1) if total else 0

    return {"sessions": sessions}


@api.get("/signals/archive")
async def signals_archive(
    user=Depends(get_current_user),
    result: Optional[str] = Query(default=None),
    asset: Optional[str] = Query(default=None),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    time_from: Optional[str] = Query(default=None),
    time_to: Optional[str] = Query(default=None),
    session_id: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
):
    query: dict = {
        "user_id": user["id"],
        "session_id": {"$exists": True},
        "result": {"$nin": ["REJEITADO", "FALHA", "DESCARTADO", "EXPIRADO"]},
        "approval_status": {"$nin": ["REJEITADO", "EXPIRADO", "FALHA"]},
    }

    if session_id:
        query["session_id"] = session_id

    if result:
        normalized = result.upper()
        if normalized not in {"WIN", "LOSS", "PENDENTE", "EMPATE"}:
            raise HTTPException(status_code=400, detail="Filtro de resultado inválido")
        query["result"] = normalized

    if asset:
        query["asset"] = {"$regex": asset.strip(), "$options": "i"}

    # Filtros de data e horário são convertidos em intervalo ISO UTC.
    if date_from or date_to or time_from or time_to:
        # Se o usuário filtrar apenas por horário, aplica o intervalo ao dia atual (UTC).
        today_utc = utc_now().date().isoformat()
        start_date = date_from or (today_utc if (time_from or time_to) else "1970-01-01")
        end_date = date_to or today_utc
        start_clock = time_from or "00:00"
        end_clock = time_to or "23:59"

        try:
            start_dt = datetime.fromisoformat(f"{start_date}T{start_clock}:00").replace(tzinfo=timezone.utc)
            end_dt = datetime.fromisoformat(f"{end_date}T{end_clock}:59").replace(tzinfo=timezone.utc)
        except ValueError:
            raise HTTPException(status_code=400, detail="Data ou horário inválido")

        query["ts"] = {
            "$gte": start_dt.isoformat(),
            "$lte": end_dt.isoformat(),
        }

    cursor = (
        db.signals.find(query, {"_id": 0})
        .sort("ts", DESCENDING)
        .limit(limit)
    )
    items = await cursor.to_list(length=limit)
    return {"items": items, "count": len(items), "filters": {
        "result": result,
        "asset": asset,
        "date_from": date_from,
        "date_to": date_to,
        "time_from": time_from,
        "time_to": time_to,
        "session_id": session_id,
    }}


@api.post("/signals/clear-current-session")
async def clear_current_session_history(user=Depends(get_current_user)):
    """Zera somente o placar corrente, preservando sessões arquivadas."""
    state = _state(user["id"])
    old_session_id = state["session_id"]

    # Em vez de apagar documentos, encerra a sessão e inicia outra.
    _start_new_session(state, "Placar limpo: nova sessão")
    await _refresh_risk_state(user["id"])

    return {
        "ok": True,
        "previous_session_id": old_session_id,
        "session_id": state["session_id"],
        "message": "Placar corrente zerado; sessão anterior preservada no arquivo.",
    }


# ---------------------------------------------------------------------------
# Gráfico
# ---------------------------------------------------------------------------

@api.get("/chart")
async def chart(
    asset: str,
    market_type: Optional[str] = Query(default=None, pattern="^(open|otc)$"),
    user=Depends(get_current_user),
):
    state = _state(user["id"])
    requested_asset = str(asset or "").strip()
    actual_market = market_type_for_asset(requested_asset)
    if market_type and market_type != actual_market:
        raise HTTPException(status_code=400, detail="O tipo de mercado informado não corresponde ao ativo selecionado.")

    session = _BROKER_SESSIONS.get(user["id"])
    if session and session.connected and requested_asset not in session.assets:
        raise HTTPException(status_code=404, detail="Ativo não confirmado na lista atual da corretora.")
    candles = state["candles"].get(requested_asset)

    # Tenta localizar a chave sem depender de maiúsculas/minúsculas.
    if not candles:
        matched_key = next(
            (key for key in state["candles"] if str(key).casefold() == requested_asset.casefold()),
            None,
        )
        if matched_key is not None:
            candles = state["candles"].get(matched_key)

    # Se o ativo não estiver no cache atual, consulta a corretora diretamente.
    if not candles:
        session = _BROKER_SESSIONS.get(user["id"])
        if session and session.connected:
            try:
                fetched = await get_candles(
                    session, requested_asset, "M1", count=120
                )
                tf_seconds = TIMEFRAME_SECONDS["M1"]
                now_ts = int(utc_now().timestamp())
                candles = [
                    c for c in (fetched or [])
                    if int(c.get("ts", 0)) + tf_seconds <= now_ts
                ]
                if candles:
                    state["candles"][requested_asset] = candles
            except Exception as exc:  # noqa: BLE001
                logger.warning("Falha ao recuperar candles do gráfico %s: %s", requested_asset, exc)
                candles = []

    if not candles:
        raise HTTPException(
            status_code=404,
            detail=f"Sem candles fechados disponíveis para {requested_asset} no timeframe M1",
        )

    close = pd.Series([c["close"] for c in candles])
    ma9 = sma(close, 9)
    ma21 = sma(close, 20)

    out = candles[-80:]
    offset = len(candles) - len(out)

    return {
        "asset": asset,
        "market_type": actual_market,
        "market_label": "OTC" if actual_market == "otc" else "Mercado Aberto",
        "timeframe": "M1",
        "candles": out,
        "ma9": [
            {"ts": c["ts"], "value": float(ma9.iloc[offset + i])}
            for i, c in enumerate(out)
            if not pd.isna(ma9.iloc[offset + i])
        ],
        "ma21": [
            {"ts": c["ts"], "value": float(ma21.iloc[offset + i])}
            for i, c in enumerate(out)
            if not pd.isna(ma21.iloc[offset + i])
        ],
    }




# ---------------------------------------------------------------------------
# Purple Bank: integração IQ Option somente leitura (DEMO e REAL independentes)
# ---------------------------------------------------------------------------
class PurpleBankConnectIn(BaseModel):
    broker: str = Field(default="iqoption", pattern="^iqoption$")
    email: EmailStr
    password: str = Field(min_length=1, max_length=256)


_PURPLE_BANK_SESSIONS: dict[str, dict[str, BrokerSession]] = {}
_PURPLE_BANK_TFS = {"M1", "M5", "M15"}


def _purple_bank_session_out(session: Optional[BrokerSession]) -> dict:
    if not session or not session.connected:
        return {"connected": False}
    return {
        "connected": True,
        "broker": session.broker,
        "account_type": session.account_type,
        "balance": float(session.balance),
        "currency": session.currency,
        "assets_count": len(session.assets),
        "assets": session.assets,
        "read_only": True,
        "message": session.message,
    }


@api.post("/purple-bank/{account_type}/connect")
async def purple_bank_connect(
    account_type: str,
    payload: PurpleBankConnectIn,
    user=Depends(get_current_user),
):
    if account_type not in {"demo", "real"}:
        raise HTTPException(status_code=422, detail="Conta deve ser demo ou real")
    user_id = user["id"]
    accounts = _PURPLE_BANK_SESSIONS.setdefault(user_id, {})
    previous = accounts.pop(account_type, None)
    if previous:
        disconnect_broker(previous)
    try:
        session = await connect_broker(
            "iqoption", str(payload.email), payload.password,
            account_type, simulate=False, read_only=True,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except ConnectionError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    accounts[account_type] = session
    return _purple_bank_session_out(session)


@api.post("/purple-bank/{account_type}/disconnect")
async def purple_bank_disconnect(account_type: str, user=Depends(get_current_user)):
    if account_type not in {"demo", "real"}:
        raise HTTPException(status_code=422, detail="Conta deve ser demo ou real")
    accounts = _PURPLE_BANK_SESSIONS.get(user["id"], {})
    session = accounts.pop(account_type, None)
    if session:
        disconnect_broker(session)
    return {"ok": True, "connected": False, "account_type": account_type}


@api.get("/purple-bank/history")
async def purple_bank_history(
    account_type: Optional[str] = Query(default=None, pattern="^(demo|real)$"),
    limit: int = Query(default=100, ge=1, le=500),
    user=Depends(get_current_user),
):
    """Histórico financeiro apenas de operações do Purple Signal já liquidadas.

    Operações manuais da corretora não são incluídas porque esta integração
    não possui uma fonte de histórico manual validada.
    """
    query = {
        "user_id": user["id"],
        "trade.order_id": {"$nin": [None, ""]},
        "trade.status": "FECHADA",
        "trade.profit": {"$ne": None},
        "settled_at": {"$ne": None},
        "result": {"$in": ["WIN", "LOSS", "EMPATE"]},
    }
    if account_type:
        query["account_type"] = account_type

    cursor = (
        db.signals.find(query, {"_id": 0})
        .sort("settled_at", DESCENDING)
        .limit(limit)
    )
    docs = await cursor.to_list(length=limit)
    items = []
    totals = {"wins": 0, "losses": 0, "ties": 0, "profit": 0.0}
    for doc in docs:
        trade = doc.get("trade") or {}
        try:
            profit = float(trade.get("profit", doc.get("profit", 0)) or 0)
        except (TypeError, ValueError):
            profit = 0.0
        result = str(doc.get("result", "")).upper()
        if result == "WIN":
            totals["wins"] += 1
        elif result == "LOSS":
            totals["losses"] += 1
        elif result == "EMPATE":
            totals["ties"] += 1
        totals["profit"] += profit
        items.append({
            "id": doc.get("id"),
            "asset": doc.get("asset"),
            "direction": doc.get("direction"),
            "result": result,
            "profit": round(profit, 2),
            "amount": trade.get("amount"),
            "order_id": trade.get("order_id"),
            "broker": doc.get("broker"),
            "account_type": doc.get("account_type"),
            "simulated": bool(doc.get("simulated", False)),
            "opened_at": trade.get("opened_at") or doc.get("trade_opened_at") or doc.get("ts"),
            "settled_at": doc.get("settled_at"),
            "source": "purple_signal_confirmed",
        })
    totals["profit"] = round(totals["profit"], 2)
    return {
        "items": items,
        "totals": totals,
        "count": len(items),
        "manual_trades_included": False,
        "message": "Somente operações do Purple Signal com resultado confirmado pela corretora.",
    }


@api.get("/purple-bank/status")
async def purple_bank_status(user=Depends(get_current_user)):
    accounts = _PURPLE_BANK_SESSIONS.get(user["id"], {})
    return {
        "demo": _purple_bank_session_out(accounts.get("demo")),
        "real": _purple_bank_session_out(accounts.get("real")),
        "orders_enabled": False,
    }


@api.get("/purple-bank/{account_type}/snapshot")
async def purple_bank_snapshot(
    account_type: str,
    refresh: bool = Query(default=True),
    user=Depends(get_current_user),
):
    if account_type not in {"demo", "real"}:
        raise HTTPException(status_code=422, detail="Conta deve ser demo ou real")
    session = _PURPLE_BANK_SESSIONS.get(user["id"], {}).get(account_type)
    if not session or not session.connected:
        raise HTTPException(status_code=409, detail=f"Conta {account_type.upper()} não conectada")
    if refresh:
        try:
            await refresh_balance(session)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Falha ao consultar saldo: {str(exc)[:160]}")
    # A biblioteca conectada nesta versão não oferece uma consulta de payout
    # validada. Não inventamos valores: o saldo é consultado e payouts fica indisponível.
    return {
        **_purple_bank_session_out(session),
        "payouts": {},
        "payout_status": "unavailable",
        "balance_updated_at": iso_now() if refresh else None,
    }


@api.get("/purple-bank/{account_type}/candles")
async def purple_bank_candles(
    account_type: str,
    asset: str = Query(min_length=1, max_length=80),
    timeframe: str = Query(default="M1", pattern="^(M1|M5|M15)$"),
    count: int = Query(default=120, ge=10, le=500),
    user=Depends(get_current_user),
):
    if account_type not in {"demo", "real"}:
        raise HTTPException(status_code=422, detail="Conta deve ser demo ou real")
    session = _PURPLE_BANK_SESSIONS.get(user["id"], {}).get(account_type)
    if not session or not session.connected:
        raise HTTPException(status_code=409, detail=f"Conta {account_type.upper()} não conectada")
    if asset not in session.assets:
        raise HTTPException(status_code=404, detail="Ativo não consta na lista recebida da corretora")
    try:
        candles = await get_candles(session, asset, timeframe, count)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Falha ao consultar candles: {str(exc)[:160]}")
    return {
        "account_type": account_type,
        "asset": asset,
        "timeframe": timeframe,
        "count": len(candles),
        "candles": candles,
        "source": "IQ Option" if not session.simulated else "SIMULATED",
    }


# ---------------------------------------------------------------------------
# Servir o HTML
# ---------------------------------------------------------------------------

app.include_router(api)



@app.get("/purple-bank", include_in_schema=False)
async def serve_purple_bank():
    html_file = ROOT_DIR / "PurpleBank_IQOption.html"
    if not html_file.is_file():
        raise HTTPException(status_code=404, detail="Interface Purple Bank não encontrada.")
    return FileResponse(html_file, media_type="text/html")


@app.get("/", include_in_schema=False)
async def serve_frontend():
    candidates = (
        ROOT_DIR / "template" / "index.html",
        ROOT_DIR / "templates" / "index.html",
        ROOT_DIR / "index.html",
        ROOT_DIR / "Purple_Signal_robo_interface.html",
    )
    for html_file in candidates:
        if html_file.is_file():
            return FileResponse(html_file)

    raise HTTPException(
        status_code=404,
        detail="Interface HTML não encontrada na raiz do projeto.",
    )


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Índices e migração única do histórico antigo
# ---------------------------------------------------------------------------

INDEXES: dict[str, list[IndexModel]] = {
    "users": [
        IndexModel([("email", ASCENDING)], unique=True, name="email_unique"),
        IndexModel([("id", ASCENDING)], unique=True, name="id_unique"),
    ],
    "signals": [
        IndexModel([("user_id", ASCENDING), ("ts", DESCENDING)], name="user_ts"),
        IndexModel(
            [("user_id", ASCENDING), ("session_id", ASCENDING), ("ts", DESCENDING)],
            name="user_session_ts",
        ),
        IndexModel(
            [("user_id", ASCENDING), ("result", ASCENDING), ("asset", ASCENDING), ("ts", DESCENDING)],
            name="archive_filters",
        ),
    ],
    "strategy_brain_events": [
        IndexModel([("signal_id", ASCENDING)], unique=True, name="brain_signal_unique"),
        IndexModel([("user_id", ASCENDING), ("pattern_key", ASCENDING)], name="brain_user_pattern"),
    ],
}


async def seed_admin() -> None:
    email = os.environ.get("ADMIN_EMAIL", "admin@sinais.com").lower()
    password = os.environ.get("ADMIN_PASSWORD", "admin123")

    existing = await db.users.find_one({"email": email})
    if existing:
        return

    await db.users.insert_one(
        {
            "id": str(uuid.uuid4()),
            "email": email,
            "name": "Administrador",
            "password_hash": hash_password(password),
            "role": "admin",
            "created_at": iso_now(),
        }
    )
    logger.info("Admin seed criado: %s", email)


async def clear_legacy_signals_once() -> None:
    """Compatibilidade com o startup antigo; preserva integralmente o histórico."""
    logger.info("Migração de histórico ignorada: sinais existentes foram preservados.")


@app.on_event("startup")
async def startup() -> None:
    for collection, models in INDEXES.items():
        for model in models:
            with suppress(Exception):
                await db[collection].create_indexes([model])

    # Mantém compatibilidade com a inicialização sem apagar o histórico.
    await clear_legacy_signals_once()
    await seed_admin()


@app.on_event("shutdown")
async def shutdown() -> None:
    for task in list(_SCAN_TASKS.values()):
        task.cancel()
    _SCAN_TASKS.clear()

    for session in list(_BROKER_SESSIONS.values()):
        with suppress(Exception):
            disconnect_broker(session)

    for account_sessions in list(_PURPLE_BANK_SESSIONS.values()):
        for session in list(account_sessions.values()):
            with suppress(Exception):
                disconnect_broker(session)

    client.close()