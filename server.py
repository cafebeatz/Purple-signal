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
import secrets
from contextlib import suppress
from datetime import datetime, timedelta, timezone, time
from typing import Optional

import bcrypt
import jwt
import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, Response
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

mongo_url = os.environ.get("MONGO_URL") or os.environ.get("mongo_url")
if not mongo_url:
    raise RuntimeError("Variável MONGO_URL não configurada (também aceita o nome legado mongo_url).")
mongo_db_name = (os.environ.get("DB_NAME") or "").strip()
if not mongo_db_name:
    raise RuntimeError("Variável DB_NAME não configurada.")

# Timeouts curtos evitam que uma indisponibilidade do MongoDB impeça o
# Uvicorn de abrir a porta HTTP durante a inicialização do serviço.
client = AsyncIOMotorClient(
    mongo_url,
    serverSelectionTimeoutMS=5000,
    connectTimeoutMS=5000,
    socketTimeoutMS=10000,
    appname="PurpleSignal",
)
db = client[mongo_db_name]
MONGO_READY = False
_DB_INIT_TASK: asyncio.Task | None = None


async def _robot_maintenance_enabled() -> bool:
    setting = await db.app_settings.find_one({"_id": "robot_control"}, {"maintenance": 1})
    return bool((setting or {}).get("maintenance", False))


JWT_SECRET = os.environ.get("JWT_SECRET") or os.environ.get("Jtw_secrets")
if not JWT_SECRET:
    raise RuntimeError("Variável JWT_SECRET não configurada (também aceita o nome legado Jtw_secrets).")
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
    affiliate_ref: Optional[str] = Field(default=None, max_length=160)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class MemberSupportIn(BaseModel):
    subject: str = Field(min_length=3, max_length=120)
    message: str = Field(min_length=5, max_length=3000)


class MemberReplyIn(BaseModel):
    message: str = Field(min_length=1, max_length=3000)


class MemberAutoGrantIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=80)
    days: int = Field(default=30, ge=1, le=30)


class MemberStatusIn(BaseModel):
    blocked: bool
    reason: Optional[str] = Field(default=None, max_length=240)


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
    strategy_mode: str = Field(default="balanced", pattern="^(balanced|rsi_trend|rsi_exhaustion|macd_candle|combo|flow_only|flow_trend|rsi_kdj|trend_rsi_kdj|rsi_macd_flow|trend_macd_flow)$")
    combo_indicators: list[str] = Field(default_factory=lambda: ["flow", "trend", "rsi", "kdj", "ema", "macd", "candle_strength"], min_length=1, max_length=9)
    combo_min_confirmations: int = Field(default=3, ge=1, le=9)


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


# Até dois aparelhos ativos por conta Purple Signal. O identificador é gerado
# pelo frontend e enviado em X-Purple-Device-Id em todas as chamadas autenticadas.
_DEVICE_LIMIT = 2
_DEVICE_TTL = timedelta(minutes=5)
_DEVICE_LOCKS: dict[str, asyncio.Lock] = {}


async def _register_account_device(user_id: str, request: Request) -> None:
    device_id = str(request.headers.get("X-Purple-Device-Id", "")).strip()
    # Compatibilidade com painéis antigos/cacheados: ausência ou ID legado
    # nunca deve impedir o login. O controle de limite aplica-se aos IDs válidos.
    if not re.fullmatch(r"[A-Za-z0-9._:-]{8,128}", device_id):
        logger.warning("Aparelho sem identificador válido; acesso mantido em modo compatível user=%s", user_id)
        return

    lock = _DEVICE_LOCKS.setdefault(user_id, asyncio.Lock())
    async with lock:
        now = utc_now()
        record = await db.device_sessions.find_one({"_id": user_id}, {"devices": 1})
        devices = (record or {}).get("devices", [])
        active = [
            item for item in devices
            if isinstance(item, dict)
            and item.get("device_id")
            and isinstance(item.get("last_seen"), datetime)
            # MongoDB/BSON devolve datetimes sem tzinfo em UTC; normaliza
            # antes de comparar com utc_now(), que é timezone-aware.
            and (
                item["last_seen"].replace(tzinfo=timezone.utc)
                if item["last_seen"].tzinfo is None
                else item["last_seen"]
            ) >= now - _DEVICE_TTL
        ]
        known = next((item for item in active if item.get("device_id") == device_id), None)
        if not known and len(active) >= _DEVICE_LIMIT:
            raise HTTPException(
                status_code=403,
                detail="Limite atingido: esta conta Purple Signal já está conectada em 2 aparelhos. Encerre a sessão de um deles para liberar outro.",
            )
        active = [item for item in active if item.get("device_id") != device_id]
        active.append({"device_id": device_id, "last_seen": now})
        await db.device_sessions.update_one(
            {"_id": user_id},
            {"$set": {"devices": active, "updated_at": now}},
            upsert=True,
        )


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
    if str(user.get("membership_status", "active")).lower() in {"blocked", "suspended", "banned"} and str(user.get("role", "")).lower() != "admin":
        raise HTTPException(status_code=403, detail="Conta bloqueada. Entre em contato com o suporte.")
    # Contas comuns só acessam a Área do Cliente até a Affstore confirmar
    # um evento Registration associado ao token individual deste membro.
    if str(user.get("role", "")).lower() != "admin":
        await _register_account_device(user["id"], request)
    if str(user.get("role", "")).lower() != "admin" and not user.get("affiliate_verified"):
        allowed_prefixes = ("/api/auth/", "/api/members/", "/api/admin/")
        if not request.url.path.startswith(allowed_prefixes):
            raise HTTPException(status_code=403, detail="Acesso pendente: conclua o cadastro IQ Option pelo link da Área do Cliente e aguarde a confirmação da Affstore.")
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
            "strategy_mode": "balanced",
            "combo_indicators": ["flow", "trend", "rsi", "kdj", "ema", "macd", "candle_strength"],
            "combo_min_confirmations": 3,
            "progression_level": 0,
            "progression_profit_pool": 0.0,
            "gale_asset": None,
            "gale_parent_signal_id": None,
            "gale_after_candle_ts": 0,
            "risk_halted": False,
            "risk_reason": "",
            "daily_profit": 0.0,
            "last_scan_ts": None,
            "best": None,
            "ranking": [],
            "candles": {},
            "live_candles": {},
            "candle_fetch_ts": {},
            "scan_progress": {"total": 0, "fetched": 0, "analyzed": 0, "remaining": 0, "errors": 0, "empty": 0, "broker_errors": 0, "not_active": 0, "missing": 0, "analysis_errors": 0},
            "last_signal_candle": {},
            "message": "Aguardando início do scanner",
            "session_id": new_session_id(),
            "session_started_at": iso_now(),
            "session_reason": "Sessão inicial",
        }
        _SCAN_STATE[user_id] = state
    return state


def _strategy_config_from_state(state: dict) -> dict:
    # Perfil fixo original: sem seletor de comportamento ou combinações pelo usuário.
    return {"strategy_mode": "balanced"}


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




def _m1_confirmed_modes(session: BrokerSession, asset: str) -> list[str]:
    """Modalidades confirmadas pela corretora; usadas para incluir o ativo na varredura."""
    available = {
        str(mode).strip().lower()
        for mode in (session.asset_modes.get(asset) or [])
    }
    return [mode for mode in ("turbo", "binary") if mode in available]


def _m1_operable_modes(session: BrokerSession, asset: str) -> list[str]:
    """Modalidades realmente enviáveis no M1; não limita a análise do ativo."""
    available = set(_m1_confirmed_modes(session, asset))
    if session.simulated:
        supported = {"binary"}
    elif str(session.broker).lower() == "iqoption":
        # A ordem M1 da IQ Option é enviada como Turbo.
        supported = {"turbo"}
    else:
        # A integração Polarium envia operações M1 como Binary.
        supported = {"binary"}
    return [mode for mode in ("turbo", "binary") if mode in available and mode in supported]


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
        "asset_mode_counts": {
            "binary": sum("binary" in modes for modes in session.asset_modes.values()),
            "turbo": sum("turbo" in modes for modes in session.asset_modes.values()),
        },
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

def _analyze_with_confirmed_momentum_reversal(candles: list[dict], strategy_config: dict | None = None) -> dict:
    """Reutiliza exatamente a assinatura do motor principal para pré-validação e confirmação."""
    # analyze_candles recebe somente candles; strategy_config é mantido no wrapper
    # por compatibilidade com os documentos de sinal, mas não é argumento do motor.
    return analyze_candles(candles)


def _entry_status_approved(status: str) -> bool:
    """Aceita estados legados e os estados dinâmicos do motor V16."""
    normalized = str(status or "").strip().upper()
    return normalized in {
        "APPROVED", "CONFIRMED", "CONFIRMED_AFTER_OPPOSING_FORCE",
        "FUSION_APPROVED", "PRICE_ACTION_APPROVED",
    } or normalized.endswith("_CONFIRMED")


def _select_parallel_strategy_candidate(analysis: dict) -> dict:
    """Usa os módulos como filtros exploratórios e de prioridade, nunca como travas."""
    result = dict(analysis)
    indicators = dict(result.get("indicators") or {})
    modules = dict(indicators.get("strategy_modules") or {})
    if not modules:
        indicators["parallel_selector"] = {
            "status": "NO_MODULE_DATA",
            "reason": "Módulos paralelos ainda sem amostra; estratégia principal preservada.",
            "active_modules": [], "aligned_modules": [], "opposing_modules": [],
            "module_filter_score": 0.0,
        }
        indicators["strategy_modules_mode"] = "ADVISORY_FILTERS"
        result["indicators"] = indicators
        return result

    weights = {
        "liquidity_sweep_rsi_kdj": 1.35,
        "order_block_fvg": 1.35,
        "bos": 1.35,
        "ema_9_20": 1.0,
        "adx_strength": 0.9,
    }
    votes = {}
    for name in weights:
        item = modules.get(name) or {}
        side = str(item.get("direction") or "NEUTRO").upper()
        votes[name] = side if item.get("active") and side in {"CALL", "PUT"} else "NEUTRO"

    call_score = sum(weights[name] for name, side in votes.items() if side == "CALL")
    put_score = sum(weights[name] for name, side in votes.items() if side == "PUT")
    base_direction = str(result.get("direction") or "NEUTRO").upper()
    if base_direction not in {"CALL", "PUT"}:
        base_direction = str(indicators.get("candidate_direction") or "NEUTRO").upper()
    if base_direction not in {"CALL", "PUT"}:
        base_direction = "NEUTRO"

    # A estratégia principal sempre tem prioridade. Quando ela estiver neutra,
    # os módulos só podem criar um CANDIDATO DE OBSERVAÇÃO (nunca uma entrada).
    # Exigimos ao menos dois módulos alinhados e pelo menos um gatilho estrutural.
    structural_modules = {"liquidity_sweep_rsi_kdj", "order_block_fvg", "bos"}
    if base_direction in {"CALL", "PUT"}:
        selected, source = base_direction, "PRIMARY_STRATEGY"
    else:
        discovery_side = "CALL" if call_score > put_score else "PUT" if put_score > call_score else "NEUTRO"
        discovery_aligned = [
            name for name, side in votes.items()
            if side == discovery_side and discovery_side in {"CALL", "PUT"}
        ]
        has_structural_trigger = any(name in structural_modules for name in discovery_aligned)
        if (
            discovery_side in {"CALL", "PUT"}
            and len(discovery_aligned) >= 2
            and has_structural_trigger
        ):
            selected, source = discovery_side, "PARALLEL_DISCOVERY"
        else:
            selected, source = "NEUTRO", "NO_DIRECTIONAL_EDGE"

    aligned = [name for name, side in votes.items()
               if selected in {"CALL", "PUT"} and side == selected]
    opposing = [name for name, side in votes.items()
                if selected in {"CALL", "PUT"} and side in {"CALL", "PUT"} and side != selected]
    active = [name for name, side in votes.items() if side in {"CALL", "PUT"}]
    aligned_score = call_score if selected == "CALL" else put_score if selected == "PUT" else 0.0
    opposing_score = put_score if selected == "CALL" else call_score if selected == "PUT" else 0.0
    net_score = round(aligned_score - opposing_score, 2)
    grade = (
        "A" if len(aligned) >= 3 and net_score >= 2.0 else
        "B" if len(aligned) >= 2 and net_score > 0 else "C"
    )
    reason = (
        "Divergência registrada como informação; nenhum módulo veta o candidato."
        if opposing else
        "Módulos alinhados reforçam a prioridade do ativo."
        if aligned else
        "Sem leitura paralela direcional; estratégia principal continua válida."
    )
    indicators["parallel_selector"] = {
        "status": "DIVERGENCE_RECORDED" if opposing else "SUPPORT" if aligned else "DISCOVERY",
        "direction": selected, "grade": grade, "source": source,
        "active_modules": active, "aligned_modules": aligned,
        "opposing_modules": opposing,
        "trigger_modules": [n for n in ("liquidity_sweep_rsi_kdj", "order_block_fvg", "bos") if votes[n] != "NEUTRO"],
        "confirming_modules": [n for n in ("ema_9_20", "adx_strength") if votes[n] == selected and selected in {"CALL", "PUT"}],
        "call_score": round(call_score, 2), "put_score": round(put_score, 2),
        "module_filter_score": net_score, "reason": reason,
    }
    indicators.update({
        "candidate_direction": selected if selected in {"CALL", "PUT"} else base_direction,
        "opportunity_grade": grade,
        "candidate_stage": {"A": "A_FORTE", "B": "B_OPORTUNIDADE", "C": "C_OBSERVACAO"}[grade],
        "strategy_modules_mode": "ADVISORY_FILTERS",
        "strategy_modules_auto_connected": True,
        "module_filter_score": net_score,
        "module_filter_source": source,
    })
    if base_direction == "NEUTRO":
        # Descoberta paralela fica apenas como candidato no ranking.
        # A direção principal permanece NEUTRO e a confirmação final continua reprovada.
        result["direction"] = "NEUTRO"
        result["candidate_direction"] = selected if source == "PARALLEL_DISCOVERY" else "NEUTRO"
        indicators["candidate_direction"] = result["candidate_direction"]
    else:
        result["candidate_direction"] = base_direction
        indicators["candidate_direction"] = base_direction

    # A confirmação de entrada e os filtros da estratégia principal são preservados.
    result["indicators"] = indicators
    return result


def _analyze_last_three_closed(candles: list[dict], strategy_config: dict | None = None) -> dict:
    """
    Analisa o histórico completo de candles fechados em uma única leitura.
    A confirmação vem da estratégia aplicada às velas OHLCV e da confirmação
    técnica final; não exige três análises recentes nem consenso 2-de-3.
    """
    if len(candles) < 100:
        return {
            "ready": False, "direction": "NEUTRO", "confidence": 0,
            "price": float(candles[-1].get("close", 0)) if candles else 0,
            "indicators": {},
            "candle_confirmation": {
                "ready": False, "confirmation_passed": False,
                "reason": "Aguardando mínimo de 50 candles fechados para calcular os indicadores."
            },
        }

    # Uma única análise sobre toda a série fechada. A estratégia examina
    # tendência, estrutura, fluxo estimado e a formação OHLCV mais recente.
    latest = _select_parallel_strategy_candidate(
        _analyze_with_confirmed_momentum_reversal(candles, strategy_config)
    )
    latest = dict(latest or {})
    indicators = dict(latest.get("indicators") or {})
    primary_direction = str(latest.get("direction") or "NEUTRO").upper()
    candidate_direction = str(
        latest.get("candidate_direction")
        or indicators.get("candidate_direction")
        or primary_direction
    ).upper()
    if primary_direction not in {"CALL", "PUT"}:
        primary_direction = "NEUTRO"
    if candidate_direction not in {"CALL", "PUT"}:
        candidate_direction = "NEUTRO"

    # Um candidato descoberto por módulos paralelos pode aparecer no radar,
    # mas só a direção aprovada pela estratégia principal pode ser executável.
    direction = primary_direction if primary_direction in {"CALL", "PUT"} else candidate_direction
    is_ready = bool(latest.get("ready")) and direction in {"CALL", "PUT"}
    final_status = str(
        indicators.get("final_entry_confirmation", "NO_CANDIDATE")
    ).upper()
    final_passed = bool(indicators.get("final_entry_confirmation_passed"))
    final_approved = _entry_status_approved(final_status)

    # Os módulos paralelos são consultivos. A confirmação direcional considera
    # a leitura das velas, mas não exige que três janelas de análise concordem.
    candle_confirmation_passed = bool(is_ready)
    entry_confirmed = bool(
        is_ready
        and primary_direction == direction
        and final_passed
        and final_approved
    )

    indicators["candidate_direction"] = direction
    indicators["candle_confirmation_passed"] = candle_confirmation_passed
    indicators["single_candle_analysis"] = True
    indicators["final_entry_confirmation_passed"] = entry_confirmed
    indicators["entry_filter_passed"] = bool(
        indicators.get("entry_filter_passed") and candle_confirmation_passed and final_passed
    )

    latest["ready"] = is_ready
    latest["direction"] = direction
    latest["candidate_direction"] = direction
    latest["entry_confirmed"] = entry_confirmed
    latest["pending_final_confirmation"] = bool(is_ready and not entry_confirmed)
    latest["indicators"] = indicators
    latest["candle_confirmation"] = {
        "ready": is_ready,
        "confirmation_passed": candle_confirmation_passed,
        "analysis_count": 1,
        "candle_timestamps": [int(c.get("ts", 0)) for c in candles[-2:]],
        "latest_candle": {
            "open": float(candles[-1].get("open", 0)),
            "high": float(candles[-1].get("high", 0)),
            "low": float(candles[-1].get("low", 0)),
            "close": float(candles[-1].get("close", 0)),
        },
        "reason": (
            "Direção identificada pela leitura dos candles fechados; confirmação técnica final aprovada."
            if entry_confirmed else
            "Candidato identificado pela leitura dos candles; aguardando a confirmação técnica final."
            if is_ready else
            "As condições das velas ainda não formam uma direção válida."
        ),
    }
    return latest



def _evaluate_asset_once(candles: list[dict], strategy_config: dict | None = None) -> tuple[dict, dict]:
    """Executa uma única avaliação integrada do ativo.

    Mantém todos os critérios originais do scanner e da estratégia:
    o score de mercado continua disponível para ranking, mas não funciona
    como pré-filtro independente nem elimina uma direção aprovada pela estratégia.
    """
    scan_quality = score_asset(candles)
    analysis = _analyze_last_three_closed(candles, strategy_config)
    indicators = dict(analysis.get("indicators") or {})
    indicators["scanner_snapshot"] = {
        "qualified": bool(scan_quality.get("qualified")),
        "score": float(scan_quality.get("score") or 0),
        "direction_bias": str(scan_quality.get("direction_bias") or "NEUTRO"),
        "criteria": scan_quality.get("criteria") or {},
        "reason": str(scan_quality.get("reason") or ""),
        "source": "OHLCV_ESTIMADO",
        "role": "AVALIACAO_INTEGRADA_E_RANKING_SEM_PRE_FILTRO",
    }
    analysis["indicators"] = indicators
    return scan_quality, analysis


def _evaluate_asset_guarded(asset: str, candles: list[dict], strategy_config: dict | None = None) -> tuple[tuple[dict, dict] | None, str | None]:
    """Isola falhas de análise: um ativo com dados problemáticos não interrompe o lote."""
    try:
        return _evaluate_asset_once(candles, strategy_config), None
    except Exception as exc:  # noqa: BLE001
        logger.exception("Falha isolada na análise do ativo %s", asset)
        return None, f"{type(exc).__name__}: {str(exc)[:180]}"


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
    # Semiautomático: libera a pré-validação nos 20 segundos finais da vela.
    # Automático: mantém a aprovação do scanner e agenda o envio após fechar a vela atual.
    prepare_ts = (
        max(now.timestamp(), candle_close_ts - 20)
        if not state.get("auto_trade") else now.timestamp()
    )
    candle_close_iso = datetime.fromtimestamp(candle_close_ts, timezone.utc).isoformat()
    expires_ts = candle_close_ts + tf_seconds if state.get("auto_trade") else candle_close_ts
    expires_iso = datetime.fromtimestamp(expires_ts, timezone.utc).isoformat()
    prepare_iso = datetime.fromtimestamp(prepare_ts, timezone.utc).isoformat()
    return {
        "id": str(uuid.uuid4()),
        "user_id": user_id,
        "session_id": state["session_id"],
        "session_started_at": state["session_started_at"],
        "asset": best["asset"],
        "option_type": (
            "turbo" if session.broker == "iqoption" and tf == "M1"
            and "turbo" in session.asset_modes.get(best["asset"], [])
            else str(best.get("option_type") or "binary").lower()
        ),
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
        "strategy_config": _strategy_config_from_state(state),
        "ts": now.isoformat(),
        # A janela de análise termina no fechamento da vela; a expiração M1
        # da operação será redefinida somente após o aceite da corretora.
        "candle_close_at": candle_close_iso,
        "prepare_at": prepare_iso,
        "entry_preparation": {
            "status": (
                "APROVADA_AGUARDANDO_FECHAMENTO_DA_VELA"
                if state.get("auto_trade") else "PRONTA_PARA_PREPARACAO_MANUAL"
            ),
            "seconds_before_close": 20 if not state.get("auto_trade") else 0,
            "prepared_at": None,
        },
        "expires_at": expires_iso,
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
            "wins": {"$sum": {"$cond": [{"$eq": ["$result", "WIN"]}, {"$cond": [{"$eq": ["$user_selected", True]}, 2, 1]}, 0]}},
            "losses": {"$sum": {"$cond": [{"$eq": ["$result", "LOSS"]}, {"$cond": [{"$eq": ["$user_selected", True]}, 2, 1]}, 0]}},
            "ties": {"$sum": {"$cond": [{"$eq": ["$result", "EMPATE"]}, {"$cond": [{"$eq": ["$user_selected", True]}, 2, 1]}, 0]}},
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


def _quantum_brain_snapshot(item: dict, session: BrokerSession, strategy_config: dict | None = None) -> dict:
    """Resume o contexto técnico sem interferir nas regras que autorizam entradas."""
    indicators = item.get("indicators") or {}
    fields = {
        "asset": str(item.get("asset") or "UNKNOWN"),
        "timeframe": str(item.get("timeframe") or "UNKNOWN"),
        "market_type": str(item.get("market_type") or "UNKNOWN"),
        "direction": str(item.get("direction") or "NEUTRO").upper(),
        "signal_mode": str(indicators.get("signal_mode") or "UNKNOWN"),
        "strategy_mode": str((strategy_config or {}).get("strategy_mode") or indicators.get("strategy_mode") or "balanced"),
        "ema_confirmation": str(indicators.get("ema_confirmation") or "UNKNOWN"),
        "rsi_status": str(indicators.get("rsi_status") or "UNKNOWN"),
        "kdj_direction": str(indicators.get("kdj_direction") or "UNKNOWN"),
        "macd_status": str(indicators.get("macd_status") or indicators.get("macd_direction") or "UNKNOWN"),
        "adx_status": str(indicators.get("adx_status") or "UNKNOWN"),
    }
    pattern_key = "|".join(fields.values())
    return {
        "pattern_key": pattern_key,
        "features": fields,
        "indicators": {
            key: indicators.get(key)
            for key in (
                "ema9", "ema20", "ema21", "ema100", "rsi", "rsi14", "kdj_k", "kdj_d", "kdj_j",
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
            "operation_analysis": doc.get("operation_analysis"),
            "trade_amount": trade.get("amount"),
            "approval_status": _order_approval_status(sent, trade),
            "execution_state": "ACEITA" if sent and trade.get("order_id") else "ENVIO_INDETERMINADO" if indeterminate else "REJEITADA",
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
    """Serializa envios por usuário: uma ordem por vez até a liquidação confirmada."""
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
    if await _robot_maintenance_enabled():
        state["message"] = "Robô em manutenção. Novas ordens estão temporariamente bloqueadas."
        _mark_order_blocked(doc, "ROBO_EM_MANUTENCAO", state["message"])
        return False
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
    # A próxima entrada só é liberada após a liquidação confirmada da anterior;
    # o lock também serializa tentativas simultâneas deste mesmo ciclo.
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
    option_type = str(doc.get("option_type") or "binary").strip().lower()
    confirmed_modes = {
        str(mode).strip().lower()
        for mode in (session.asset_modes.get(doc.get("asset")) or [])
    }

    # Na IQ Option, a expiração M1 é roteada como TURBO pela API.
    # Alguns candidatos/seleções antigas chegam marcados como BINARY por
    # compatibilidade do ranking; normaliza antes do envio para não rejeitar
    # uma ordem válida por divergência de modalidade.
    if session.broker == "iqoption" and str(doc.get("timeframe") or "M1").upper() == "M1":
        if "turbo" in confirmed_modes:
            if option_type != "turbo":
                logger.warning(
                    "Modalidade M1 normalizada de %s para TURBO broker=iqoption ativo=%s",
                    option_type.upper(), doc.get("asset"),
                )
            option_type = "turbo"
            doc["option_type"] = "turbo"
        else:
            state["message"] = (
                f"Ordem bloqueada: {doc.get('asset')} não possui modalidade TURBO "
                "confirmada pela IQ Option para expiração M1."
            )
            _mark_order_blocked(doc, "TURBO_M1_NAO_CONFIRMADO", state["message"])
            return False

    if option_type not in confirmed_modes:
        state["message"] = f"Ordem bloqueada: ativo não confirmado na modalidade {option_type.upper()}."
        _mark_order_blocked(doc, "MODALIDADE_NAO_CONFIRMADA", state["message"])
        return False
    expected_market = market_type_for_asset(doc.get("asset", ""))
    if doc.get("market_type", expected_market) != expected_market:
        state["message"] = "Ordem bloqueada: identificação do mercado não corresponde ao ativo."
        _mark_order_blocked(doc, "MERCADO_INCONSISTENTE", state["message"])
        return False

    # O Gale pode usar qualquer ativo elegível do scanner; a estratégia e os filtros
    # de execução continuam sendo validados normalmente abaixo.
    amount = float(doc.get("trade_amount") or _next_progression_amount(state))
    if amount < 1 or amount > 10000:
        state["message"] = "Ordem bloqueada: valor fora do limite permitido."
        _mark_order_blocked(doc, "VALOR_FORA_LIMITE", state["message"], amount)
        return False
    # Em conta real/demo, session.balance é apenas um snapshot e pode estar
    # desatualizado. A corretora valida o saldo no envio. No modo simulado,
    # place_trade mantém a validação local do saldo.

    # Persiste o estado ENVIANDO antes de aguardar a resposta da corretora.
    # Mantém approval_status=EXECUTANDO para preservar o lock dos fluxos atuais.
    submission_started_at = iso_now()
    sending_trade = {
        "order_id": None,
        "option_type": option_type,
        "amount": amount,
        "status": "ENVIANDO",
        "submitted_at": submission_started_at,
        "profit": None,
    }
    doc["trade"] = sending_trade
    doc["execution_state"] = "ENVIANDO"
    doc["order_submission_started_at"] = submission_started_at
    await db.signals.update_one(
        {
            "id": doc.get("id"),
            "user_id": user_id,
            "approval_status": {"$in": ["EXECUTANDO", "EXECUTANDO_REAVALIACAO"]},
        },
        {"$set": {
            "trade": sending_trade,
            "execution_state": "ENVIANDO",
            "order_submission_started_at": submission_started_at,
        }},
    )
    logger.info(
        "Enviando ordem à corretora user=%s signal=%s broker=%s asset=%s direction=%s mode=%s amount=%.2f",
        user_id, doc.get("id"), session.broker, doc.get("asset"),
        doc.get("direction"), option_type, amount,
    )

    try:
        order_id = await place_trade(
            session,
            doc["asset"],
            doc["direction"],
            amount,
            doc["timeframe"],
            option_type=option_type,
        )
        doc["trade"] = {
            "order_id": order_id,
            "option_type": option_type,
            "amount": amount,
            "status": "ABERTA",
            "submitted_at": submission_started_at,
            "accepted_at": iso_now(),
            "profit": None,
        }
        doc["execution_state"] = "ACEITA"
        logger.info(
            "Ordem aceita pela corretora user=%s signal=%s broker=%s asset=%s order_id=%s",
            user_id, doc.get("id"), session.broker, doc.get("asset"), order_id,
        )
        # Congela a leitura técnica e as velas disponíveis no instante do aceite.
        entry_candles = list((state.get("candles") or {}).get(doc.get("asset"), []) or [])
        doc["operation_analysis"] = {
            "entry_at": iso_now(),
            "entry_price": float(doc.get("price") or 0),
            "entry_reason": (
                (doc.get("indicators") or {}).get("final_entry_confirmation_reason")
                or (doc.get("indicators") or {}).get("reason")
                or (doc.get("entry_review") or {}).get("reason")
                or "Entrada aprovada pela estratégia principal; indicadores registrados abaixo."
            ),
            "indicators": dict(doc.get("indicators") or {}),
            "entry_review": dict(doc.get("entry_review") or {}),
            "candles_before": entry_candles[-30:],
            "candles_after": [],
            "snapshot_source": "cache_do_scanner_no_aceite_da_ordem",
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
            "submitted_at": submission_started_at,
            "error": str(exc)[:300],
            "profit": None,
        }
        doc["execution_state"] = "ENVIO_INDETERMINADO"
        state["message"] = str(exc)
        logger.error("Envio indeterminado user=%s signal=%s asset=%s", user_id, doc.get("id"), doc.get("asset"))
        return False
    except ConnectionError as exc:
        doc["trade"] = {
            "order_id": None, "amount": amount, "status": "ERRO_CONEXAO",
            "submitted_at": submission_started_at,
            "error_code": "CONEXAO_CORRETORA", "error": str(exc)[:300], "profit": None,
        }
        doc["execution_state"] = "REJEITADA"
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
        doc["execution_state"] = "REJEITADA"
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
    if len(candles) < 50:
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
    """Envia diretamente sinais já aprovados na análise inicial do scanner.

    Não executa uma segunda análise técnica nem aguarda nova atualização de candle.
    A confirmação da estratégia, direção e confiança já foram verificadas pelo
    scanner antes de registrar o sinal. Aqui ficam apenas as proteções operacionais,
    a reivindicação atômica do sinal e o envio à corretora.
    """
    waiting = await db.signals.find(
        {
            "user_id": user_id,
            "session_id": state["session_id"],
            "result": "PENDENTE",
            "approval_status": "AGUARDANDO_REAVALIACAO",
        },
        {"_id": 0},
    ).to_list(100)

    # Uma seleção explícita no ranking tem prioridade absoluta: somente ela
    # pode atravessar a fila e chegar ao envio. Os demais candidatos ficam
    # aguardando/cancelados pela rota de seleção, nunca são enviados junto.
    manual_selected = await db.signals.find_one(
        {
            "user_id": user_id,
            "session_id": state["session_id"],
            "result": "PENDENTE",
            "approval_status": "AGUARDANDO_REAVALIACAO",
            "manual_rank_selection": True,
        },
        {"_id": 0, "id": 1},
    )
    if manual_selected:
        selected_id = manual_selected.get("id")
        waiting = [doc for doc in waiting if doc.get("id") == selected_id]
    else:
        # Sem escolha manual, o automático também despacha no máximo um
        # candidato por ciclo; evita consumir várias entradas enfileiradas.
        waiting = waiting[:1]

    for doc in waiting:
        if not state.get("auto_trade") or state.get("paused") or not session.connected:
            continue

        # Revalida a prioridade imediatamente antes do envio para cobrir
        # corrida entre o scanner e o clique do usuário no ranking.
        current_manual = await db.signals.find_one(
            {
                "user_id": user_id,
                "session_id": state["session_id"],
                "result": "PENDENTE",
                "approval_status": "AGUARDANDO_REAVALIACAO",
                "manual_rank_selection": True,
            },
            {"_id": 0, "id": 1},
        )
        if current_manual and current_manual.get("id") != doc.get("id"):
            continue

        # Aguarda o encerramento da vela que originou o sinal. Isso é apenas
        # uma espera temporal: não refaz a análise nem pede uma segunda confirmação.
        tf_seconds = TIMEFRAME_SECONDS.get(
            str(doc.get("timeframe") or "M1").upper(), TIMEFRAME_SECONDS["M1"]
        )
        try:
            raw_close_at = doc.get("candle_close_at")
            candle_close_at = parse_iso(raw_close_at) if raw_close_at else None
        except (TypeError, ValueError):
            candle_close_at = None

        # Compatibilidade com sinais antigos/selecionados pelo ranking que
        # não tenham candle_close_at válido: deriva o fechamento da vela original.
        if candle_close_at is None:
            try:
                signal_candle_ts = int(doc.get("candle_ts") or 0)
            except (TypeError, ValueError):
                signal_candle_ts = 0
            if signal_candle_ts <= 0:
                logger.error(
                    "Sinal automático sem candle_close_at e candle_ts válido; "
                    "mantido pendente para diagnóstico signal=%s asset=%s",
                    doc.get("id"), doc.get("asset"),
                )
                continue
            candle_close_at = datetime.fromtimestamp(
                signal_candle_ts + tf_seconds, timezone.utc
            )
            logger.warning(
                "Fechamento da vela recuperado por candle_ts signal=%s asset=%s close_at=%s",
                doc.get("id"), doc.get("asset"), candle_close_at.isoformat(),
            )
        if utc_now() < candle_close_at:
            continue

        indicators = doc.get("indicators") or {}
        final_status = str(
            indicators.get("final_entry_confirmation", "NO_CANDIDATE")
        ).upper()
        final_passed = bool(indicators.get("final_entry_confirmation_passed"))
        direction = str(doc.get("direction") or "").upper()
        confidence = float(doc.get("confidence") or 0)
        required_confidence = float(state.get("min_confidence") or 0)

        # A única confirmação técnica é a já concluída no scanner.
        # Se o registro não trouxer essa aprovação, não se tenta aprová-lo
        # por uma nova análise nem se envia uma ordem sem autorização.
        initially_approved = (
            direction in {"CALL", "PUT"}
            and final_passed
            and _entry_status_approved(final_status)
            and confidence >= required_confidence
        )
        if not initially_approved:
            logger.warning(
                "Envio direto recusado: sinal sem aprovação inicial completa "
                "signal=%s asset=%s direction=%s final_status=%s final_passed=%s "
                "confidence=%.1f required=%.1f",
                doc.get("id"), doc.get("asset"), direction, final_status,
                final_passed, confidence, required_confidence,
            )
            await db.signals.update_one(
                {
                    "id": doc["id"],
                    "user_id": user_id,
                    "approval_status": "AGUARDANDO_REAVALIACAO",
                },
                {"$set": {
                    "approval_status": "APROVACAO_INICIAL_INVALIDA",
                    "result": "FALHA",
                    "settled_at": iso_now(),
                    "failure_reason": "SINAL_SEM_CONFIRMACAO_INICIAL_COMPLETA",
                }},
            )
            continue

        review = dict(doc.get("entry_review") or {})
        review.update({
            "status": "CONFIRMADO_NO_SCANNER_ENVIO_DIRETO",
            "decision": "CONFIRMACAO_INICIAL_APROVADA_SEM_SEGUNDA_REAVALIACAO",
            "final_direction": direction,
            "final_metrics": {
                "final_entry_confirmation": final_status,
                "final_entry_confirmation_passed": final_passed,
                "flow_direction": indicators.get("flow_direction"),
                "flow_strength": indicators.get("flow_strength"),
                "rsi_direction": indicators.get("rsi_direction"),
                "kdj_fast_direction": indicators.get("kdj_fast_direction"),
            },
            "dispatch_ready_at": iso_now(),
        })

        claimed = await db.signals.update_one(
            {
                "id": doc["id"],
                "user_id": user_id,
                "result": "PENDENTE",
                "approval_status": "AGUARDANDO_REAVALIACAO",
                "trade.order_id": {"$in": [None, ""]},
            },
            {"$set": {
                "approval_status": "EXECUTANDO_REAVALIACAO",
                "revaluation_started_at": iso_now(),
                "entry_review": review,
            }},
        )
        if claimed.modified_count != 1:
            logger.info(
                "Envio direto ignorado: sinal já reivindicado ou alterado signal=%s asset=%s",
                doc.get("id"), doc.get("asset"),
            )
            continue

        logger.info(
            "Sinal aprovado no scanner enviado diretamente à corretora "
            "signal=%s asset=%s direction=%s mode=%s confidence=%.1f",
            doc.get("id"), doc.get("asset"), direction,
            doc.get("option_type"), confidence,
        )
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
        # A cache intrabar pode ser limpa na virada da vela. Usa candles
        # fechados como fallback para não deixar a preparação presa.
        candles = (
            state.get("live_candles", {}).get(asset)
            or state.get("candles", {}).get(asset)
            or []
        )
        if len(candles) < 100:
            current = doc.get("entry_preparation") or {}
            await db.signals.update_one(
                {"id": doc["id"], "user_id": user_id, "result": "PENDENTE", "approval_status": "AGUARDANDO_CONFIRMACAO"},
                {"$set": {"entry_preparation": {**current, "status": "AGUARDANDO_DADOS", "prepared_at": None, "last_checked_at": iso_now(), "reason": f"Aguardando 100 candles válidos para KDJ 21, RSI 14 e EMA 100 (recebidos: {len(candles)})."}}},
            )
            continue

        analysis = _analyze_with_confirmed_momentum_reversal(candles, doc.get("strategy_config") or _strategy_config_from_state(state))
        indicators = analysis.get("indicators") or {}
        final_status = str(indicators.get("final_entry_confirmation", "NO_CANDIDATE")).upper()
        final_passed = bool(indicators.get("final_entry_confirmation_passed"))
        direction = str(analysis.get("direction") or "NEUTRO").upper()
        if direction not in {"CALL", "PUT"}:
            direction = str(analysis.get("candidate_direction") or indicators.get("candidate_direction") or "NEUTRO").upper()
        expected_direction = str(doc.get("direction") or "NEUTRO").upper()

        await _refresh_risk_state(user_id)
        option_type = str(doc.get("option_type") or "binary").lower()
        mode_ready = option_type in _m1_operable_modes(session, asset)
        confidence_value = float(analysis.get("confidence") or 0)
        confidence_ready = confidence_value >= float(state.get("min_confidence") or 0)
        direction_ready = direction == expected_direction and direction in {"CALL", "PUT"}
        technical_ready = (
            bool(analysis.get("ready")) and direction_ready and final_passed
            and _entry_status_approved(final_status) and confidence_ready
        )
        ready = (
            session.connected and not state.get("paused") and asset in session.assets
            and mode_ready and not state.get("risk_halted") and technical_ready
        )
        current = doc.get("entry_preparation") or {}
        status = (
            "PREPARADA" if ready else
            "BLOQUEADA_MODALIDADE_M1" if not mode_ready else
            "AGUARDANDO_CONFIRMACAO_TECNICA"
        )
        reason = (
            "Pré-validação concluída; aguardando autorização do operador."
            if ready else
            f"Modalidade {option_type.upper()} não está habilitada para execução M1 neste ativo/corretora."
            if not mode_ready else
            "Corretora desconectada." if not session.connected else
            "Scanner pausado." if state.get("paused") else
            "Proteção diária ativada: " + str(state.get("risk_reason") or "limite atingido")
            if state.get("risk_halted") else
            f"Confiança {confidence_value:.0f}% abaixo do mínimo configurado ({state.get('min_confidence')}%)."
            if not confidence_ready else
            "A direção ou a confirmação técnica mudou; aguardando nova leitura."
        )
        preparation = {
            "status": status, "seconds_before_close": 0,
            "prepared_at": iso_now() if ready else None,
            "last_checked_at": iso_now(), "reason": reason,
            "confidence": confidence_value,
            "required_confidence": float(state.get("min_confidence") or 0),
            "final_confirmation": final_status, "direction": direction,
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


def _advance_progression(state: dict, result: str, profit: float, asset: str | None = None, signal: dict | None = None) -> None:
    mode = str(state.get("progression_mode") or "none").lower()
    level = int(state.get("progression_level") or 0)
    if mode == "gale":
        if result == "LOSS" and level == 0:
            state["progression_level"] = 1
            state["gale_asset"] = str(asset or "").strip() or None
            state["gale_parent_signal_id"] = (signal or {}).get("id")
            state["gale_after_candle_ts"] = int((signal or {}).get("candle_ts") or 0)
        else:
            state["progression_level"] = 0
            state["gale_asset"] = None
            state["gale_parent_signal_id"] = None
            state["gale_after_candle_ts"] = 0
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


async def _process_semiauto_gale(user_id: str, state: dict, session: BrokerSession) -> None:
    """Após LOSS semiautomático, reavalia e envia no máximo um Gale no melhor ativo M1 elegível."""
    if (
        not state.get("running")
        or state.get("auto_trade")
        or state.get("paused")
        or str(state.get("progression_mode") or "none").lower() != "gale"
        or int(state.get("progression_level") or 0) != 1
        or not session.connected
    ):
        return

    parent_id = state.get("gale_parent_signal_id")
    if not parent_id:
        return
    parent = await db.signals.find_one({
        "id": parent_id,
        "user_id": user_id,
        "result": "LOSS",
        "broker": session.broker,
        "account_type": session.account_type,
        "simulated": bool(session.simulated),
    }, {"_id": 0})
    if not parent:
        return

    # Se já existe um Gale derivado desta perda, nunca tenta enviar outro.
    existing_gale = await db.signals.find_one(
        {"user_id": user_id, "gale_parent_signal_id": parent_id},
        {"_id": 1, "id": 1, "approval_status": 1, "result": 1},
    )
    if existing_gale:
        return
    if str(parent.get("gale_auto_status") or "").upper() in {"PROCESSING", "SENT", "FAILED", "INDETERMINATE"}:
        return

    await _refresh_risk_state(user_id)
    if state.get("risk_halted"):
        return

    # Seleciona a melhor oportunidade M1 do ranking geral, sem limitar ao ativo
    # que originou o LOSS. Cada candidato já passou pela estratégia da varredura.
    parent_candle_ts = int(parent.get("candle_ts") or state.get("gale_after_candle_ts") or 0)
    candidates = list(state.get("ranking") or [])
    candidates.sort(
        key=lambda item: (
            bool(item.get("entry_confirmed")),
            float(item.get("confidence") or 0) >= float(state.get("min_confidence") or 0),
            float((item.get("indicators") or {}).get("module_filter_score") or 0),
            float(item.get("scanner_score") or 0),
            float(item.get("learning_score", item.get("confidence") or 0)),
            float(item.get("confidence") or 0),
            int(item.get("candle_ts") or 0),
        ),
        reverse=True,
    )

    selected = None
    analysis = None
    candles = []
    asset = ""
    option_type = "binary"
    latest_candle_ts = 0
    for candidate in candidates:
        candidate_asset = str(candidate.get("asset") or "").strip()
        candidate_option = str(candidate.get("option_type") or "binary").lower()
        if (
            not candidate_asset
            or candidate_asset not in session.assets
            or not candidate.get("execution_available")
            or not candidate.get("entry_confirmed")
            or not candidate.get("signal_ready")
            or str(candidate.get("direction") or "").upper() not in {"CALL", "PUT"}
            or float(candidate.get("confidence") or 0) < float(state.get("min_confidence") or 0)
            or int(candidate.get("candle_ts") or 0) <= parent_candle_ts
            or candidate_option not in _m1_operable_modes(session, candidate_asset)
        ):
            continue
        candidate_candles = state.get("candles", {}).get(candidate_asset) or []
        if len(candidate_candles) < 50:
            continue
        candidate_ts = int(candidate_candles[-1].get("ts") or 0)
        if candidate_ts <= parent_candle_ts:
            continue

        # Revalida os candles fechados; nunca reaproveita a direção do LOSS.
        candidate_analysis = _analyze_last_three_closed(candidate_candles, _strategy_config_from_state(state))
        candidate_indicators = candidate_analysis.get("indicators") or {}
        candidate_direction = str(candidate_analysis.get("direction") or "NEUTRO").upper()
        candidate_final = str(candidate_indicators.get("final_entry_confirmation") or "").upper()
        candidate_confidence = float(candidate_analysis.get("confidence") or 0)
        if not (
            bool(candidate_analysis.get("ready"))
            and bool(candidate_analysis.get("entry_confirmed"))
            and candidate_direction in {"CALL", "PUT"}
            and bool(candidate_indicators.get("final_entry_confirmation_passed"))
            and _entry_status_approved(candidate_final)
            and candidate_confidence >= float(state.get("min_confidence") or 0)
        ):
            continue

        selected = candidate
        analysis = candidate_analysis
        candles = candidate_candles
        asset = candidate_asset
        option_type = candidate_option
        latest_candle_ts = candidate_ts
        break

    if not selected or not analysis:
        state["message"] = (
            "Martingale prioritário: aguardando sinal M1 confirmado em qualquer ativo; "
            "a estratégia permanece ativa e nenhuma entrada será forçada."
        )
        return

    indicators = analysis.get("indicators") or {}
    direction = str(analysis.get("direction") or "NEUTRO").upper()
    final_status = str(indicators.get("final_entry_confirmation") or "").upper()
    confidence = float(analysis.get("confidence") or 0)

    # Reserva a tentativa no registro original antes de criar/enviar a ordem.
    claimed = await db.signals.update_one(
        {"id": parent_id, "user_id": user_id, "result": "LOSS",
         "gale_auto_status": {"$nin": ["PROCESSING", "SENT", "FAILED", "INDETERMINATE"]}},
        {"$set": {"gale_auto_status": "PROCESSING", "gale_auto_started_at": iso_now()}},
    )
    if claimed.modified_count != 1:
        return

    now = utc_now()
    best = {
        "asset": asset,
        "option_type": option_type,
        "market_type": parent.get("market_type") or market_type_for_asset(asset),
        "direction": direction,
        "confidence": confidence,
        "learning_score": analysis.get("learning_score", confidence),
        "price": float(analysis.get("price") or candles[-1].get("close") or 0),
        "candle_ts": latest_candle_ts,
        "candle_close_at": int(now.timestamp()) + TIMEFRAME_SECONDS["M1"],
        "indicators": indicators,
        "scanner_snapshot": {"source": "SEMIAUTO_GALE_REVALIDATED_ANY_ASSET", "parent_signal_id": parent_id},
        "brain_snapshot": analysis.get("brain_snapshot"),
    }
    gale_doc = _signal_doc(user_id, best, "M1", session, state)
    gale_doc.update({
        "manual_rank_selection": True,
        "semiauto_gale": True,
        "gale_parent_signal_id": parent_id,
        "gale_level": 1,
        "trade_amount": _next_progression_amount(state),
        "approval_status": "EXECUTANDO",
        "execution_started_at": iso_now(),
        "entry_review": {
            "status": "GALE_REVALIDADO_AUTOMATICAMENTE",
            "selected_by": "RANKING_GERAL_M1",
            "selected_asset": asset,
            "final_direction": direction,
            "final_confirmation": final_status,
            "confidence": confidence,
            "parent_signal_id": parent_id,
            "last_checked_candle_ts": latest_candle_ts,
        },
    })
    await db.signals.insert_one(gale_doc)

    executed = await _auto_trade(user_id, state, session, gale_doc, manual_confirmation=True)
    trade = gale_doc.get("trade") or {"order_id": None, "status": "FALHA"}
    if executed and trade.get("order_id"):
        gale_doc["expires_at"] = (utc_now() + timedelta(seconds=TIMEFRAME_SECONDS["M1"])).isoformat()
        approval = "CONFIRMADO"
        parent_status = "SENT"
        state["message"] = (
            f"GALE enviado automaticamente em {asset}: {direction}, "
            f"valor {session.currency} {float(trade.get('amount') or 0):.2f}."
        )
    else:
        trade_status = str(trade.get("status") or "").upper()
        uncertain = trade_status == "ENVIO_INDETERMINADO"
        approval = "ENVIO_INDETERMINADO" if uncertain else "FALHA"
        parent_status = "INDETERMINATE" if uncertain else "FAILED"
        state["message"] = (
            f"Gale não confirmado em {asset}. Nenhuma nova tentativa automática será feita "
            "para evitar duplicidade; verifique o estado da ordem na corretora."
        )
        if not uncertain:
            state["progression_level"] = 0
            state["gale_asset"] = None
            state["gale_parent_signal_id"] = None
            state["gale_after_candle_ts"] = 0

    await db.signals.update_one(
        {"id": gale_doc["id"], "user_id": user_id},
        {"$set": {
            "trade": trade,
            "operation_analysis": gale_doc.get("operation_analysis"),
            "approval_status": approval,
            "execution_state": "ACEITA" if approval == "CONFIRMADO" else "ENVIO_INDETERMINADO" if approval == "ENVIO_INDETERMINADO" else "REJEITADA",
            "result": "PENDENTE" if approval == "CONFIRMADO" else "FALHA",
            "expires_at": gale_doc.get("expires_at"),
            "approved_at": iso_now(),
        }},
    )
    await db.signals.update_one(
        {"id": parent_id, "user_id": user_id},
        {"$set": {"gale_auto_status": parent_status, "gale_auto_finished_at": iso_now(),
                  "gale_signal_id": gale_doc["id"]}},
    )


async def _settle_pending(user_id: str, session: BrokerSession) -> None:
    """Liquida sinais vencidos; ordens reais usam o resultado informado pela corretora."""
    now = utc_now()
    account_scope = {
        "user_id": user_id,
        "broker": session.broker,
        "account_type": session.account_type,
        "simulated": bool(session.simulated),
    }

    # Recupera envios automáticos e confirmações manuais interrompidas.
    # Sem resposta conclusiva, mantém quarentena até expiração + tolerância.
    stale_execution_cutoff = (now - timedelta(seconds=120)).isoformat()
    await db.signals.update_many(
        {
            **account_scope,
            "result": "PENDENTE",
            "trade.order_id": {"$in": [None, ""]},
            "$or": [
                {
                    "approval_status": "EXECUTANDO_REAVALIACAO",
                    "revaluation_started_at": {"$lte": stale_execution_cutoff},
                },
                {
                    "approval_status": "EXECUTANDO",
                    "$or": [
                        {"execution_started_at": {"$lte": stale_execution_cutoff}},
                        {"approved_at": {"$lte": stale_execution_cutoff}},
                    ],
                },
            ],
        },
        {"$set": {
            "approval_status": "ENVIO_INDETERMINADO",
            "trade.status": "ENVIO_INDETERMINADO",
            "trade.error_code": "EXECUCAO_INTERROMPIDA",
            "trade.error": "Processo interrompido durante o envio; conferir o histórico da corretora antes de nova ordem.",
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
            # Sem ID não existe consulta individual segura. Mantém a ordem em
            # quarentena por 15 min após expiração para absorver atrasos da API.
            final_reconciliation_at = (
                safe_release_at + timedelta(minutes=15) if safe_release_at else None
            )
            if final_reconciliation_at is None or now < final_reconciliation_at:
                continue
            update = {
                "result": "NAO_CONCILIADA",
                "approval_status": "EXPIRADA_SEM_CONFIRMACAO",
                "trade": {
                    **trade,
                    "order_id": trade.get("order_id"),
                    "status": "NAO_CONCILIADA",
                    "error_code": "ORDEM_SEM_ID_APOS_TENTATIVAS",
                    "reconciliation_status": "REVISAO_MANUAL_NECESSARIA",
                    "profit": None,
                },
                "settled_at": now.isoformat(),
                "settlement_note": "Após 15 min da expiração, não foi possível localizar um ID confirmado para consultar o histórico. P&L não contabilizado; verificar histórico da corretora manualmente.",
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
            # Evita martelar o endpoint de histórico: uma tentativa a cada 3s.
            last_check = trade.get("last_settlement_check_at")
            if last_check:
                try:
                    if now - parse_iso(last_check) < timedelta(seconds=3):
                        continue
                except (TypeError, ValueError):
                    pass
            result_data = await check_trade(
                session, trade["order_id"],
                trade.get("option_type") or sig.get("option_type") or "binary",
                expected_amount=float(trade.get("amount") or sig.get("trade_amount") or 0),
            )
            if not result_data.get("done"):
                attempts = int(trade.get("settlement_attempts") or 0) + 1
                await db.signals.update_one(
                    {"id": sig["id"], **account_scope, "result": "PENDENTE"},
                    {"$set": {
                        "trade.last_settlement_check_at": now.isoformat(),
                        "trade.last_settlement_error": str(result_data.get("error") or "Resultado ainda não disponível.")[:300],
                        "trade.last_settlement_source_checked": "SOCKET_AND_HISTORY",
                    }, "$inc": {"trade.settlement_attempts": 1}},
                )
                # A consulta segue tentando durante 15 min após a tolerância
                # original; só então libera o bloqueio como não conciliada.
                final_reconciliation_at = (
                    safe_release_at + timedelta(minutes=15) if safe_release_at else None
                )
                if final_reconciliation_at is None or now < final_reconciliation_at:
                    continue
                update = {
                    "result": "NAO_CONCILIADA",
                    "approval_status": "EXPIRADA_SEM_CONFIRMACAO",
                    "trade.status": "NAO_CONCILIADA",
                    "trade.error_code": "CORRETORA_SEM_CONFIRMACAO_APOS_TENTATIVAS",
                    "trade.reconciliation_status": "REVISAO_MANUAL_NECESSARIA",
                    "trade.settlement_attempts": attempts,
                    "trade.last_settlement_error": str(result_data.get("error") or "Histórico não confirmou resultado.")[:300],
                    "settled_at": now.isoformat(),
                    "settlement_note": "Após tentativas no socket e no histórico por 15 min após a tolerância, a corretora não confirmou o resultado. P&L não contabilizado; verificar histórico manualmente.",
                }
                saved = await db.signals.update_one(
                    {"id": sig["id"], **account_scope, "result": "PENDENTE"},
                    {"$set": update},
                )
                if saved.modified_count == 1:
                    state = _state(user_id)
                    state["message"] = "Ordem expirou sem retorno de liquidação; bloqueio liberado sem contabilizar resultado."
                continue

            raw_outcome = result_data.get("result")
            raw_win = str(result_data.get("win", "")).strip().lower()
            outcome_text = str(raw_outcome or raw_win).strip().lower()
            outcome_aliases = {
                "win": "WIN", "won": "WIN", "winner": "WIN",
                "success": "WIN", "profitable": "WIN", "1": "WIN",
                "loose": "LOSS", "loss": "LOSS", "lost": "LOSS",
                "lose": "LOSS", "defeat": "LOSS", "-1": "LOSS",
                "equal": "EMPATE", "draw": "EMPATE", "tie": "EMPATE",
                "refund": "EMPATE", "refunded": "EMPATE",
                "empate": "EMPATE", "0": "EMPATE",
            }
            result = outcome_aliases.get(outcome_text)
            if result is None:
                # Não converter estado desconhecido em empate: aguarda nova
                # consulta e, se não houver confirmação, termina não conciliada.
                logger.warning(
                    "Resultado não reconhecido pela corretora; mantendo pendente "
                    "user=%s broker=%s order_id=%s raw=%r",
                    user_id, session.broker, trade.get("order_id"),
                    raw_outcome if raw_outcome is not None else result_data.get("win"),
                )
                continue
            profit = float(result_data["profit"])
            settled_amount = float(result_data.get("amount") or trade.get("amount") or sig.get("trade_amount") or 0)
            gross_return = float(result_data.get("gross_return") or 0)
            payout_percent = float(result_data.get("payout_percent") or 0)
            update = {
                "result": result,
                "approval_status": "LIQUIDADO",
                "trade.status": "FECHADA",
                "trade.closed_at": now.isoformat(),
                "trade.amount": round(settled_amount, 2),
                "trade.gross_return": round(gross_return, 2),
                "trade.payout_percent": round(payout_percent, 2),
                "trade.profit": round(profit, 2),
                "profit": round(profit, 2),
                "settlement_source": result_data.get("settlement_source") or "BROKER_CONFIRMED",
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

        analysis_candles = ((_state(user_id).get("candles") or {}).get(sig.get("asset"), []) or [])
        if analysis_candles:
            update["operation_analysis.candles_after"] = analysis_candles[-12:]
        update["operation_analysis.settled_at"] = now.isoformat()
        saved = await db.signals.update_one(
            {"id": sig["id"], "user_id": user_id, "result": "PENDENTE"},
            {"$set": update},
        )
        if saved.modified_count == 1:
            state = _state(user_id)
            confirmed_profit = float(update.get("trade.profit") or update.get("profit") or 0)
            _advance_progression(state, result, confirmed_profit, sig.get("asset"), signal=sig)
            if result == "LOSS" and str(state.get("progression_mode") or "none").lower() == "gale" and int(state.get("progression_level") or 0) == 1:
                settled_asset_candles = state.get("candles", {}).get(str(sig.get("asset") or "")) or []
                latest_closed_ts = int(settled_asset_candles[-1].get("ts") or 0) if settled_asset_candles else 0
                state["gale_after_candle_ts"] = max(
                    int(state.get("gale_after_candle_ts") or 0),
                    latest_closed_ts,
                    int(sig.get("candle_ts") or 0),
                )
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
                await asyncio.sleep(0.5)
                continue

            # Liquida ordens vencidas antes da varredura pesada de ativos.
            # Assim o resultado não precisa esperar o ciclo completo do scanner.
            await _settle_pending(user_id, session)

            tf = "M1"
            state["timeframe"] = "M1"
            tf_seconds = TIMEFRAME_SECONDS["M1"]
            # Varre TODO ativo confirmado em Binary e/ou Turbo. A compatibilidade
            # de execução M1 é validada separadamente, apenas na hora de enviar ordem.
            assets = [
                asset for asset in session.assets
                if _m1_confirmed_modes(session, asset)
            ]
            progress = {
                "total": len(assets), "fetched": 0, "analyzed": 0,
                "remaining": len(assets), "errors": 0, "empty": 0,
                "broker_errors": 0, "not_active": 0, "analysis_errors": 0,
            }
            state["scan_progress"] = dict(progress)

            ranking_results = []
            signal_results = []
            candle_cache = state.setdefault("candles", {})
            fetch_times = state.setdefault("candle_fetch_ts", {})
            brain_profile = await _load_quantum_brain_profile(user_id)

            # Prioriza ativos que já forneceram candles válidos em rodadas anteriores.
            # Isso faz oportunidades recorrentes aparecerem antes, sem excluir nenhum ativo.
            assets.sort(key=lambda asset: 0 if candle_cache.get(asset) else 1)

            # Lotes de 30 ativos equilibram a varredura e mantêm a prioridade operacional das ordens.
            # O ranking continua sendo atualizado a cada lote, sem limitar o total de ativos.
            batch_size = 30
            for batch_start in range(0, len(assets), batch_size):
                batch = assets[batch_start:batch_start + batch_size]
                counts = {
                    asset: _incremental_candle_count(fetch_times.get(asset), tf_seconds)
                    for asset in batch
                }
                request_count = max(counts.values(), default=5)
                batch_failed = False
                try:
                    batch_data = await get_candles_many(
                        session, batch, tf, count=request_count
                    )
                except (ConnectionError, TimeoutError):
                    raise
                except Exception as batch_exc:  # noqa: BLE001
                    logger.warning("Falha no lote de candles: %s", batch_exc)
                    batch_data = {}
                    batch_failed = True
                    batch_diagnostics = {"error": len(batch), "empty": 0, "not_active": 0, "details": []}
                else:
                    batch_diagnostics = getattr(session, "last_candle_diagnostics", {}) or {}
                detail_by_asset = (
                    {str(asset): "error" for asset in batch}
                    if batch_failed else {
                        str(detail.get("asset")): str(detail.get("status") or "error")
                        for detail in batch_diagnostics.get("details", [])
                    }
                )
                fetched_at = utc_now().timestamp()
                progress["fetched"] += len(batch)

                for asset in batch:
                    incoming = batch_data.get(asset) or []
                    if not incoming:
                        candle_status = detail_by_asset.get(asset, "missing" if asset not in batch_data else "empty")
                        if candle_status == "not_active":
                            progress["not_active"] += 1
                        elif candle_status == "error":
                            progress["errors"] += 1
                            progress["broker_errors"] += 1
                        elif candle_status == "missing":
                            progress["missing"] += 1
                        else:
                            progress["empty"] += 1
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

                # Analisa cada ativo isoladamente: uma exceção não cancela as demais análises.
                evaluable_assets = [asset for asset in batch if candle_cache.get(asset)]
                strategy_config = _strategy_config_from_state(state)
                evaluation_results = await asyncio.gather(*(
                    asyncio.to_thread(_evaluate_asset_guarded, asset, candle_cache[asset], strategy_config)
                    for asset in evaluable_assets
                ))
                evaluations = {}
                evaluation_errors = {}
                for asset, (evaluation, error) in zip(evaluable_assets, evaluation_results):
                    if error:
                        evaluation_errors[asset] = error
                        progress["errors"] = int(progress.get("errors", 0)) + 1
                        progress["analysis_errors"] = int(progress.get("analysis_errors", 0)) + 1
                    elif evaluation is not None:
                        evaluations[asset] = evaluation

                # A montagem do ranking e o estado compartilhado continuam no loop principal.
                batch_diagnostics = {
                    "candles_missing": 0,
                    "insufficient_history": 0,
                    "analysis_errors": len(evaluation_errors),
                    "neutral": 0,
                    "candidate": 0,
                    "confirmed": 0,
                    "confirmation_pending": 0,
                }
                neutral_reasons: dict[str, int] = {}
                for asset in batch:
                    closed = candle_cache.get(asset, [])
                    if closed:
                        if asset in evaluation_errors:
                            error_reason = evaluation_errors[asset]
                            waiting_item = {
                                "asset": asset,
                                "timeframe": tf,
                                "market_type": market_type_for_asset(asset),
                                "market_label": ("Criptomoeda" if is_crypto_asset(asset) else ("OTC" if market_type_for_asset(asset) == "otc" else "Mercado Aberto")),
                                "candle_ts": int(closed[-1].get("ts", 0)) if closed else 0,
                                "candle_close_at": 0,
                                "signal_ready": False,
                                "entry_confirmed": False,
                                "execution_available": False,
                                "candidate_stage": "ERRO_ANALISE",
                                "status": "ERRO_ANALISE",
                                "direction": "NEUTRO",
                                "candidate_direction": "NEUTRO",
                                "confidence": 0,
                                "ready": False,
                                "reason": f"Falha isolada na análise: {error_reason}",
                                "scanner_score": 0,
                                "scanner_snapshot": {"qualified": False, "score": 0, "reason": "ERRO_ANALISE", "source": "OHLCV_ESTIMADO"},
                                "indicators": {},
                            }
                            for option_type in (_m1_operable_modes(session, asset) or _m1_confirmed_modes(session, asset)):
                                executable = option_type in _m1_operable_modes(session, asset)
                                ranking_results.append({
                                    **waiting_item,
                                    "option_type": option_type,
                                    "execution_available": executable,
                                    "execution_block_reason": "" if executable else "Ativo analisado, mas sem modalidade compatível para execução M1.",
                                })
                            continue
                        scan_quality, analysis = evaluations[asset]
                        # Uma única avaliação integrada aplica os critérios do scanner
                        # e da estratégia ao mesmo histórico M1 fechado. A nota do scanner
                        # só contribui para o ranking; não elimina candidato aprovado.
                        if not scan_quality.get("qualified") and not analysis.get("ready"):
                            batch_diagnostics["insufficient_history"] += 1
                            reason = str(
                                analysis.get("reason")
                                or scan_quality.get("reason")
                                or "DADOS_INSUFICIENTES"
                            )
                            logger.debug(
                                "Ativo aguardando histórico válido: broker=%s ativo=%s motivo=%s",
                                session.broker, asset, reason,
                            )
                            # Histórico curto/inválido não elimina o ativo do ranking:
                            # ele aparece como aguardando dados, sem gerar sinal.
                            waiting_item = {
                                "asset": asset,
                                "timeframe": tf,
                                "market_type": market_type_for_asset(asset),
                                "market_label": (
                                    "Criptomoeda" if is_crypto_asset(asset)
                                    else ("OTC" if market_type_for_asset(asset) == "otc" else "Mercado Aberto")
                                ),
                                "candle_ts": int(closed[-1].get("ts", 0)) if closed else 0,
                                "candle_close_at": 0,
                                "signal_ready": False,
                                "entry_confirmed": False,
                                "execution_available": False,
                                "candidate_stage": "AGUARDANDO_DADOS",
                                "status": "AGUARDANDO_HISTORICO",
                                "direction": "NEUTRO",
                                "candidate_direction": "NEUTRO",
                                "confidence": 0,
                                "ready": False,
                                "reason": reason,
                                "scanner_score": float(scan_quality.get("score") or 0),
                                "scanner_snapshot": {
                                    "qualified": False,
                                    "score": float(scan_quality.get("score") or 0),
                                    "reason": str(scan_quality.get("reason") or reason),
                                    "source": "OHLCV_ESTIMADO",
                                },
                                "indicators": {},
                            }
                            for option_type in (_m1_operable_modes(session, asset) or _m1_confirmed_modes(session, asset)):
                                executable = option_type in _m1_operable_modes(session, asset)
                                ranking_results.append({
                                    **waiting_item,
                                    "option_type": option_type,
                                    "execution_available": executable,
                                    "execution_block_reason": "" if executable else
                                        "Ativo analisado, mas sem modalidade compatível para execução M1.",
                                })
                        else:
                            # A avaliação estratégica já foi calculada no lote paralelo;
                            # reutiliza o resultado para evitar uma segunda análise por ativo.
                            signal_candle_ts = int(closed[-1].get("ts", 0))
                            live_for_asset = state.get("live_candles", {}).get(asset) or []
                            active_candle_ts = int((live_for_asset[-1] if live_for_asset else {}).get("ts", 0) or 0)
                            candle_close_ts = (
                                active_candle_ts + tf_seconds
                                if active_candle_ts > 0
                                else (int(utc_now().timestamp() // tf_seconds) + 1) * tf_seconds
                            )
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
                            candle_confirmation = analysis.get("candle_confirmation") or indicators.get("candle_confirmation") or {}
                            is_confirmed = bool(
                                is_candidate
                                and direction in {"CALL", "PUT"}
                                and bool(candle_confirmation.get("confirmation_passed"))
                                and final_passed
                                and _entry_status_approved(final_status)
                            )
                            if is_confirmed:
                                batch_diagnostics["confirmed"] += 1
                            elif is_candidate:
                                batch_diagnostics["candidate"] += 1
                                batch_diagnostics["confirmation_pending"] += 1
                            else:
                                batch_diagnostics["neutral"] += 1
                                neutral_reason = str(
                                    indicators.get("price_action_primary_gate_reason")
                                    or indicators.get("final_entry_confirmation_reason")
                                    or analysis.get("reason")
                                    or indicators.get("candidate_stage")
                                    or "SEM_MOTIVO_INFORMADO"
                                )[:160]
                                neutral_reasons[neutral_reason] = neutral_reasons.get(neutral_reason, 0) + 1
                            item = {
                                "asset": asset,
                                "timeframe": tf,
                                "market_type": market_type_for_asset(asset),
                                "market_label": (
                                    "Criptomoeda" if is_crypto_asset(asset)
                                    else ("OTC" if market_type_for_asset(asset) == "otc" else "Mercado Aberto")
                                ),
                                "candle_ts": signal_candle_ts,
                                "candle_close_at": candle_close_ts,
                                "confirmation_candle_timestamps": [
                                    int(candle.get("ts", 0)) for candle in closed[-2:]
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
                                    else "AGUARDANDO_CONFIRMACAO_DAS_VELAS" if not is_ready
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
                            # Todo ativo analisado aparece no ranking, mesmo quando sua
                            # modalidade não permite enviar ordem M1 nesta corretora.
                            executable_modes = _m1_operable_modes(session, asset)
                            display_modes = executable_modes or _m1_confirmed_modes(session, asset)
                            for option_type in display_modes:
                                can_execute_m1 = option_type in executable_modes
                                mode_item = {
                                    **item,
                                    "option_type": option_type,
                                    "execution_available": can_execute_m1,
                                    "execution_block_reason": (
                                        "" if can_execute_m1 else
                                        "Ativo analisado, mas sem modalidade compatível para execução M1."
                                    ),
                                    "entry_confirmed": bool(is_confirmed and can_execute_m1),
                                    "status": (
                                        item.get("status") if can_execute_m1
                                        else "ANALISE_SEM_EXECUCAO_M1"
                                    ),
                                }
                                ranking_results.append(mode_item)
                                if is_candidate and can_execute_m1:
                                    signal_results.append(mode_item)
                    else:
                        batch_diagnostics["candles_missing"] += 1
                        # Ativo confirmado sem retorno de candles também permanece
                        # visível, distinguindo falha/ausência de uma reprovação técnica.
                        candle_reason = detail_by_asset.get(asset, "empty")
                        waiting_item = {
                            "asset": asset,
                            "timeframe": tf,
                            "market_type": market_type_for_asset(asset),
                            "market_label": (
                                "Criptomoeda" if is_crypto_asset(asset)
                                else ("OTC" if market_type_for_asset(asset) == "otc" else "Mercado Aberto")
                            ),
                            "candle_ts": 0,
                            "candle_close_at": 0,
                            "signal_ready": False,
                            "entry_confirmed": False,
                            "execution_available": False,
                            "candidate_stage": "AGUARDANDO_CANDLES",
                            "status": "AGUARDANDO_CANDLES",
                            "direction": "NEUTRO",
                            "candidate_direction": "NEUTRO",
                            "confidence": 0,
                            "ready": False,
                            "reason": f"Sem candles nesta consulta ({candle_reason}).",
                            "scanner_score": 0,
                            "scanner_snapshot": {"qualified": False, "score": 0, "reason": candle_reason},
                            "indicators": {},
                        }
                        for option_type in (_m1_operable_modes(session, asset) or _m1_confirmed_modes(session, asset)):
                            executable = option_type in _m1_operable_modes(session, asset)
                            ranking_results.append({
                                **waiting_item,
                                "option_type": option_type,
                                "execution_available": executable,
                                "execution_block_reason": "" if executable else
                                    "Ativo analisado, mas sem modalidade compatível para execução M1.",
                            })

                    progress["analyzed"] += 1
                    progress["remaining"] = max(0, progress["total"] - progress["analyzed"])
                    state["scan_progress"] = dict(progress)

                logger.info(
                    "Scanner lote broker=%s tf=%s total=%d com_candles=%d sem_candles=%d "
                    "historico_insuficiente=%d neutros=%d candidatos=%d confirmados=%d "
                    "aguardando_confirmacao=%d motivos_neutros=%s",
                    session.broker, tf, len(batch),
                    len(batch) - batch_diagnostics["candles_missing"],
                    batch_diagnostics["candles_missing"],
                    batch_diagnostics["insufficient_history"],
                    batch_diagnostics["neutral"],
                    batch_diagnostics["candidate"],
                    batch_diagnostics["confirmed"],
                    batch_diagnostics["confirmation_pending"],
                    sorted(neutral_reasons.items(), key=lambda pair: pair[1], reverse=True)[:8],
                )
                # Publica os resultados deste lote imediatamente. Antes, o
                # painel só recebia o ranking depois que TODOS os ativos terminavam.
                state["ranking"] = sorted(
                    ranking_results,
                    key=lambda item: (
                        bool(item.get("entry_confirmed")),
                        bool(item.get("signal_ready")),
                        float((item.get("indicators") or {}).get("module_filter_score") or 0),
                        float(item.get("scanner_score") or 0),
                        float(item.get("learning_score", item.get("confidence") or 0)),
                        float(item.get("confidence") or 0),
                        int(item.get("candle_ts") or 0),
                    ),
                    reverse=True,
                )
                partial_signals = sorted(
                    signal_results,
                    key=lambda item: (
                        bool(item.get("entry_confirmed")),
                        float(item.get("confidence") or 0) >= float(state.get("min_confidence") or 0),
                        float((item.get("indicators") or {}).get("module_filter_score") or 0),
                        float(item.get("scanner_score") or 0),
                        float(item.get("learning_score", item.get("confidence") or 0)),
                        float(item.get("confidence") or 0),
                    ),
                    reverse=True,
                )
                state["best"] = partial_signals[0] if partial_signals else None
                state["candles"] = candle_cache

                # Despacha sinais aprovados assim que o lote termina, sem aguardar
                # a varredura de todos os ativos. O broker mantém prioridade BUY
                # sobre consultas de candles no canal compartilhado.
                manual_selection_waiting = bool(state.get("auto_trade") and await db.signals.find_one({
                    "user_id": user_id,
                    "session_id": state["session_id"],
                    "result": "PENDENTE",
                    "approval_status": {"$in": [
                        "AGUARDANDO_REAVALIACAO",
                        "EXECUTANDO_REAVALIACAO",
                        "AUTOMATICO_ENVIADO",
                        "CONFIRMADO",
                        "ENVIO_INDETERMINADO",
                    ]},
                    "manual_rank_selection": True,
                }, {"_id": 1}))
                dispatch_candidate = None
                for ranked_candidate in sorted(
                    signal_results,
                    key=lambda item: (
                        bool(item.get("entry_confirmed")),
                        float(item.get("confidence") or 0) >= float(state.get("min_confidence") or 0),
                        float((item.get("indicators") or {}).get("module_filter_score") or 0),
                        float(item.get("scanner_score") or 0),
                        float(item.get("learning_score", item.get("confidence") or 0)),
                        float(item.get("confidence") or 0),
                    ),
                    reverse=True,
                ):
                    ranked_asset = str(ranked_candidate.get("asset") or "")
                    ranked_option = str(ranked_candidate.get("option_type") or "binary").lower()
                    ranked_candle = int(ranked_candidate.get("candle_ts") or 0)
                    ranked_key = f"{ranked_asset}:{ranked_option}"
                    if not ranked_asset or ranked_candle <= 0:
                        continue
                    if state["last_signal_candle"].get(ranked_key) == ranked_candle:
                        continue
                    already_registered = await db.signals.find_one(
                        {
                            "user_id": user_id,
                            "session_id": state["session_id"],
                            "asset": ranked_asset,
                            "option_type": ranked_option,
                            "candle_ts": ranked_candle,
                        },
                        {"_id": 1},
                    )
                    if already_registered:
                        state["last_signal_candle"][ranked_key] = ranked_candle
                        continue
                    dispatch_candidate = ranked_candidate
                    break

                auto_candidate_ready = bool(
                    state.get("auto_trade")
                    and dispatch_candidate
                    and dispatch_candidate.get("entry_confirmed")
                    and dispatch_candidate.get("signal_ready")
                    and str(dispatch_candidate.get("direction") or "").upper() in {"CALL", "PUT"}
                    and dispatch_candidate.get("execution_available")
                    and float(dispatch_candidate.get("confidence") or 0) >= float(state.get("min_confidence") or 0)
                )
                confirmed_candidate_ready = bool(
                    dispatch_candidate
                    and dispatch_candidate.get("entry_confirmed")
                    and float(dispatch_candidate.get("confidence") or 0) >= float(state.get("min_confidence") or 0)
                )
                if dispatch_candidate and (confirmed_candidate_ready or auto_candidate_ready) and not manual_selection_waiting:
                    selected = dispatch_candidate
                    signal_key = f"{selected['asset']}:{selected.get('option_type') or 'binary'}"
                    doc = _signal_doc(user_id, selected, tf, session, state)
                    state["last_signal_candle"][signal_key] = int(selected["candle_ts"])
                    await db.signals.insert_one(doc)
                    logger.info(
                        "Oportunidade confirmada encaminhada imediatamente após lote "
                        "signal=%s asset=%s direction=%s confidence=%.1f lote=%d/%d",
                        doc.get("id"), selected.get("asset"), selected.get("direction"),
                        float(selected.get("confidence") or 0), batch_start // batch_size + 1,
                        (len(assets) + batch_size - 1) // batch_size,
                    )
                    state["message"] = (
                        f"Sinal automático aprovado {tf} {str(selected.get('option_type') or 'binary').upper()}: "
                        f"{selected['asset']} {selected['direction']} ({selected['confidence']}%) — aguardando fechamento da vela para envio."
                        if auto_candidate_ready and not confirmed_candidate_ready else
                        f"Sinal identificado {tf} {str(selected.get('option_type') or 'binary').upper()}: "
                        f"{selected['asset']} {selected['direction']} ({selected['confidence']}%) — preparando entrada."
                    )
                elif dispatch_candidate and not manual_selection_waiting:
                    logger.debug(
                        "Candidato ainda não autorizado para despacho signal_asset=%s direction=%s "
                        "confirmed=%s confidence=%.1f required=%.1f",
                        dispatch_candidate.get("asset"), dispatch_candidate.get("direction"),
                        bool(dispatch_candidate.get("entry_confirmed")),
                        float(dispatch_candidate.get("confidence") or 0),
                        float(state.get("min_confidence") or 0),
                    )

                # Processa entradas pendentes a cada lote. A função preserva o
                # fechamento temporal da vela e as proteções/claim atômico.
                await _process_delayed_entries(user_id, state, session)

                # Confere liquidações entre lotes de 30 ativos. A consulta de
                # resultado tem prioridade sobre novas leituras de candles no broker.
                await _settle_pending(user_id, session)

            state["candles"] = candle_cache
            # A memória é única para DEMO e REAL. A origem é anotada, mas
            # todos os resultados válidos contribuem para a estatística conjunta.
            if signal_results:
                brain_profile = await _load_quantum_brain_profile(user_id)
                for candidate in signal_results:
                    snapshot = _quantum_brain_snapshot(candidate, session, _strategy_config_from_state(state))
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
                    float((item.get("indicators") or {}).get("module_filter_score") or 0),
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
                    float((item.get("indicators") or {}).get("module_filter_score") or 0),
                    float(item.get("scanner_score") or 0),
                    float(item.get("learning_score", item.get("confidence") or 0)),
                    float(item.get("confidence") or 0),
                ),
                reverse=True,
            )
            # Durante o Gale, todos os ativos seguem concorrendo pelo ranking normal.
            # A recuperação não força direção nem ignora confirmação/confiança da estratégia.
            # Todos os ativos analisados ficam disponíveis no ranking.
            state["ranking"] = sorted(
                ranking_results,
                key=lambda item: (
                    bool(item.get("entry_confirmed")),
                    bool(item.get("signal_ready")),
                    float((item.get("indicators") or {}).get("module_filter_score") or 0),
                    float(item.get("scanner_score") or 0),
                    float(item.get("learning_score", item.get("confidence") or 0)),
                    float(item.get("confidence") or 0),
                    int(item.get("candle_ts") or 0),
                ),
                reverse=True,
            )
            state["last_scan_ts"] = iso_now()
            state["best"] = signal_results[0] if signal_results else None

            # Uma escolha explícita feita no ranking tem prioridade sobre a
            # seleção automática. Enquanto ela aguarda o fechamento da vela,
            # não enfileira outro candidato por conta própria.
            # Mantém a seleção manual exclusiva até a ordem escolhida ser
            # liquidada. Assim o scanner não cria outra fila enquanto a ordem
            # selecionada aguarda a vela, está sendo enviada ou segue aberta.
            manual_selection_waiting = bool(state.get("auto_trade") and await db.signals.find_one({
                "user_id": user_id,
                "session_id": state["session_id"],
                "result": "PENDENTE",
                "approval_status": {"$in": [
                    "AGUARDANDO_REAVALIACAO",
                    "EXECUTANDO_REAVALIACAO",
                    "AUTOMATICO_ENVIADO",
                    "CONFIRMADO",
                    "ENVIO_INDETERMINADO",
                ]},
                "manual_rank_selection": True,
            }, {"_id": 1}))
            # O ranking pode manter no topo um sinal já registrado para este candle.
            dispatch_candidate = None
            for ranked_candidate in signal_results:
                ranked_asset = str(ranked_candidate.get("asset") or "")
                ranked_option = str(ranked_candidate.get("option_type") or "binary").lower()
                ranked_candle = int(ranked_candidate.get("candle_ts") or 0)
                ranked_key = f"{ranked_asset}:{ranked_option}"
                if not ranked_asset or ranked_candle <= 0:
                    continue
                if state["last_signal_candle"].get(ranked_key) == ranked_candle:
                    continue
                already_registered = await db.signals.find_one(
                    {
                        "user_id": user_id,
                        "session_id": state["session_id"],
                        "asset": ranked_asset,
                        "option_type": ranked_option,
                        "candle_ts": ranked_candle,
                    },
                    {"_id": 1},
                )
                if already_registered:
                    state["last_signal_candle"][ranked_key] = ranked_candle
                    continue
                dispatch_candidate = ranked_candidate
                break

            best = state["best"]
            auto_candidate_ready = bool(
                state.get("auto_trade")
                and dispatch_candidate
                and dispatch_candidate.get("entry_confirmed")
                and dispatch_candidate.get("signal_ready")
                and str(dispatch_candidate.get("direction") or "").upper() in {"CALL", "PUT"}
                and dispatch_candidate.get("execution_available")
                and float(dispatch_candidate.get("confidence") or 0) >= float(state.get("min_confidence") or 0)
            )
            confirmed_candidate_ready = bool(
                dispatch_candidate
                and dispatch_candidate.get("entry_confirmed")
                and float(dispatch_candidate.get("confidence") or 0) >= float(state.get("min_confidence") or 0)
            )
            if dispatch_candidate and (confirmed_candidate_ready or auto_candidate_ready) and not manual_selection_waiting:
                selected = dispatch_candidate
                signal_key = f"{selected['asset']}:{selected.get('option_type') or 'binary'}"
                doc = _signal_doc(user_id, selected, tf, session, state)
                state["last_signal_candle"][signal_key] = int(selected["candle_ts"])
                await db.signals.insert_one(doc)

                state["message"] = (
                    f"Sinal automático aprovado {tf} {str(selected.get('option_type') or 'binary').upper()}: "
                    f"{selected['asset']} {selected['direction']} ({selected['confidence']}%) — aguardando fechamento da vela para envio."
                    if auto_candidate_ready and not confirmed_candidate_ready else
                    f"Sinal identificado {tf} {str(selected.get('option_type') or 'binary').upper()}: "
                    f"{selected['asset']} {selected['direction']} ({selected['confidence']}%) — preparando entrada."
                )

            elif manual_selection_waiting:
                state["message"] = "Seleção manual do ranking em processamento ou ordem aberta; nenhuma outra entrada automática será enfileirada."
            elif best and bool(best.get("entry_confirmed")):
                state["message"] = (
                    f"Sinal {best['direction']} {str(best.get('option_type') or 'binary').upper()} identificado em {best['asset']} "
                    f"({best['confidence']}%), abaixo da confiança mínima de {state['min_confidence']}%. "
                    "O candidato permanece no ranking; nenhum registro de ordem foi criado."
                )
            elif best:
                state["message"] = (
                    f"Candidato {best['direction']} {str(best.get('option_type') or 'binary').upper()} em formação: {best['asset']} "
                    f"({best['confidence']}%). Aguardando confirmação técnica final; nenhuma ordem foi autorizada."
                )
            elif not signal_results:
                state["message"] = (
                    f"Scanner analisando {len(ranking_results)} oportunidade(s) nas modalidades M1 disponíveis; "
                    "sem confluência CALL/PUT suficiente nesta rodada; a varredura continuará procurando condições."
                    if ranking_results else "Aguardando candles confirmados da corretora..."
                )

            # Liquida resultados e processa entradas normais aguardando confirmação.
            await _settle_pending(user_id, session)
            await _process_semiauto_gale(user_id, state, session)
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
    if await _robot_maintenance_enabled():
        raise HTTPException(status_code=503, detail="Robô em manutenção. Tente novamente mais tarde.")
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

    supported_assets = [
        asset for asset in session.assets
        if _m1_confirmed_modes(session, asset)
    ]
    if not supported_assets:
        raise HTTPException(
            status_code=409,
            detail=(
                "A corretora conectou, mas não confirmou nenhum ativo Binary ou Turbo "
                "para análise. Atualize a lista de ativos e tente novamente."
            ),
        )
    if auto_trade and not any(_m1_operable_modes(session, asset) for asset in supported_assets):
        raise HTTPException(
            status_code=409,
            detail=(
                "A varredura pode analisar os ativos Binary/Turbo confirmados, mas não há "
                "modalidade compatível para executar ordens M1 nesta sessão."
            ),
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
            "gale_asset": None,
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



# ---------------------------------------------------------------------------
# Affstore: recebimento de eventos Registration (sem liberação automática)
# ---------------------------------------------------------------------------

@api.get("/affstore/postback")
async def affstore_postback(
    request: Request,
    key: str = Query(default=""),
    event_id: str = Query(min_length=1, max_length=200),
    trader_id: str = Query(min_length=1, max_length=200),
    aff_model: str = Query(min_length=1, max_length=40),
    afftrack: Optional[str] = Query(default=None, max_length=200),
    clickid: Optional[str] = Query(default=None, max_length=200),
    country_code: Optional[str] = Query(default=None, max_length=8),
    platform: Optional[str] = Query(default=None, max_length=80),
    advertiser: Optional[str] = Query(default=None, max_length=120),
):
    """
    Endpoint dedicado ao evento Registration da Affstore.
    Só aceita chamadas quando AFFSTORE_POSTBACK_SECRET estiver configurado.
    Registra eventos de forma idempotente e deixa a liberação exclusivamente para o administrador.
    """
    expected_secret = os.environ.get("AFFSTORE_POSTBACK_SECRET", "")
    if not expected_secret:
        raise HTTPException(status_code=503, detail="Postback Affstore ainda não foi habilitado no servidor.")
    if not hmac.compare_digest(key, expected_secret):
        raise HTTPException(status_code=401, detail="Postback não autorizado.")

    if aff_model.strip().lower() != "revenue":
        raise HTTPException(status_code=400, detail="Modelo de afiliado diferente de Revenue.")

    # O afftrack deve ser o token individual emitido para um membro Purple Signal.
    # Não aceitamos um sub-ID genérico: ele não identifica qual conta deve ser liberada.
    clean_afftrack = (afftrack or "").strip()
    if not clean_afftrack:
        raise HTTPException(status_code=422, detail="Afftrack individual ausente no postback.")

    member = await db.users.find_one({"affiliate_tracking_token": clean_afftrack, "role": {"$ne": "admin"}})
    if not member:
        raise HTTPException(status_code=404, detail="Afftrack não corresponde a uma conta Purple Signal pendente.")

    clean_event_id = event_id.strip()
    clean_trader_id = trader_id.strip()
    if not clean_event_id or not clean_trader_id:
        raise HTTPException(status_code=422, detail="event_id e trader_id são obrigatórios.")
    prior_event = await db.affstore_events.find_one({"event_id": clean_event_id}, {"_id": 0})
    if prior_event and (prior_event.get("afftrack") != clean_afftrack or prior_event.get("trader_id") != clean_trader_id):
        raise HTTPException(status_code=409, detail="event_id já utilizado em outro cadastro.")

    now = iso_now()
    event_doc = {
        "event_id": clean_event_id,
        "trader_id": clean_trader_id,
        "event_type": "registration",
        "aff_model": "revenue",
        "afftrack": (afftrack or "").strip() or None,
        "clickid": (clickid or "").strip() or None,
        "country_code": (country_code or "").strip() or None,
        "platform": (platform or "").strip() or None,
        "advertiser": (advertiser or "").strip() or None,
        "received_at": now,
        "status": "received_pending_review",
        "source": "affstore_postback",
    }
    try:
        await db.affstore_events.update_one(
            {"event_id": clean_event_id},
            {"$setOnInsert": event_doc},
            upsert=True,
        )
    except Exception as exc:
        # A chave única também protege contra eventos duplicados concorrentes.
        logger.warning("Falha ao gravar evento Affstore %s: %s", clean_event_id, exc)
        raise HTTPException(status_code=503, detail="Não foi possível registrar o evento.")

    # A Affstore apenas registra a conversão e a associa ao membro.
    # A liberação do painel é sempre manual, pelo administrador do Purple Signal.
    await db.affiliate_clicks.update_one(
        {"user_id": member["id"]},
        {"$set": {"user_id": member["id"], "user_name": member.get("name"),
                  "email": member.get("email"), "affiliate_id": "844436",
                  "aff_model": "revenue", "status": "pending_admin_review",
                  "trader_id": clean_trader_id, "registration_received_at": now}},
        upsert=True,
    )
    await db.affstore_events.update_one(
        {"event_id": clean_event_id},
        {"$set": {"status": "pending_admin_review", "purple_signal_user_id": member["id"],
                  "purple_signal_email": member.get("email")}},
    )
    stored = await db.affstore_events.find_one({"event_id": clean_event_id}, {"_id": 0})
    return {
        "ok": True,
        "duplicate": bool(stored and stored.get("received_at") != now),
        "status": (stored or {}).get("status", "pending_admin_review"),
        "message": "Cadastro recebido. A liberação depende da aprovação do administrador.",
    }


@api.get("/admin/affstore/events")
async def admin_affstore_events(
    user=Depends(get_current_user),
    limit: int = Query(default=100, ge=1, le=500),
):
    if not _member_admin(user):
        raise HTTPException(status_code=403, detail="Acesso exclusivo do administrador.")
    events = await db.affstore_events.find({}, {"_id": 0}).sort("received_at", DESCENDING).to_list(limit)
    return {"items": events, "count": len(events)}




# ---------------------------------------------------------------------------
# Área de membros: ranking, suporte e liberação temporária do automático
# ---------------------------------------------------------------------------

def _member_admin(user: dict) -> bool:
    return str(user.get("role", "")).lower() == "admin"


def _member_auto_active(user: dict) -> bool:
    access = user.get("member_auto_access") or {}
    try:
        return bool(access.get("password_hash")) and parse_iso(access.get("expires_at", "")) > utc_now()
    except Exception:
        return False


async def _member_daily_points(user_id: str, start_day: str, end_day: str) -> int:
    rows = await db.member_activity.find(
        {"user_id": user_id, "day": {"$gte": start_day, "$lte": end_day}},
        {"_id": 0, "points": 1},
    ).to_list(60)
    return sum(int(row.get("points", 1)) for row in rows)


async def _member_record_today(user_id: str) -> None:
    day = utc_now().date().isoformat()
    await db.member_activity.update_one(
        {"user_id": user_id, "day": day},
        {"$setOnInsert": {"user_id": user_id, "day": day, "points": 1, "created_at": iso_now()}},
        upsert=True,
    )


@api.get("/members/overview")
async def members_overview(user=Depends(get_current_user)):
    await _member_record_today(user["id"])
    if not user.get("affiliate_tracking_token") and not _member_admin(user):
        token = secrets.token_urlsafe(24)
        await db.users.update_one({"id": user["id"], "affiliate_tracking_token": {"$exists": False}},
                                  {"$set": {"affiliate_tracking_token": token, "affiliate_verified": False}})
        user["affiliate_tracking_token"] = token
        user["affiliate_verified"] = bool(user.get("affiliate_verified", False))
    today = utc_now().date()
    monday = today - timedelta(days=today.weekday())
    start, end = monday.isoformat(), today.isoformat()
    auto = user.get("member_auto_access") or {}
    return {
        "user": {"id": user["id"], "name": user.get("name"), "role": user.get("role", "user"), "affiliate_verified": bool(user.get("affiliate_verified"))},
        "today": {"points": 1, "day": today.isoformat()},
        "week_points": await _member_daily_points(user["id"], start, end),
        "auto_access": {"active": _member_auto_active(user), "expires_at": auto.get("expires_at")},
        "affiliate": {
            "affiliate_id": "844436",
            "model": "revenue",
            "link": "https://iqoption.net/lp/mobile-partner-pwa/pt/?aff=844436&aff_model=revenue&afftrack=" + str(user.get("affiliate_tracking_token") or ""),
            "status": "verified" if user.get("affiliate_verified") else (await db.affiliate_clicks.find_one({"user_id": user["id"]}, {"_id": 0, "status": 1}) or {}).get("status", "not_started"),
            "verified": bool(user.get("affiliate_verified")),
        },
    }


@api.post("/members/affiliate/click")
async def member_affiliate_click(user=Depends(get_current_user)):
    if _member_admin(user):
        raise HTTPException(status_code=400, detail="A conta administradora não precisa de indicação.")
    now = iso_now()
    await db.affiliate_clicks.update_one(
        {"user_id": user["id"]},
        {"$set": {"user_id": user["id"], "user_name": user.get("name"),
                  "email": user.get("email"), "affiliate_id": "844436",
                  "aff_model": "revenue", "affiliate_link": "https://iqoption.net/lp/mobile-partner-pwa/pt/?aff=844436&aff_model=revenue",
                  "status": "awaiting_affstore_confirmation", "last_clicked_at": now},
         "$setOnInsert": {"created_at": now}},
        upsert=True,
    )
    return {"ok": True, "status": "awaiting_affstore_confirmation",
            "message": "Indicação registrada. A confirmação do cadastro depende do evento válido da Affstore."}


@api.get("/members/leaderboard")
async def members_leaderboard(period: str = Query(default="weekly", pattern="^(daily|weekly)$"), user=Depends(get_current_user)):
    today = utc_now().date()
    start = today if period == "daily" else today - timedelta(days=today.weekday())
    users = await db.users.find(
        {"role": {"$ne": "admin"}},
        {"_id": 0, "id": 1, "name": 1},
    ).to_list(2000)
    ranking = []
    for member in users:
        points = await _member_daily_points(member["id"], start.isoformat(), today.isoformat())
        if points:
            ranking.append({"name": member.get("name") or "Membro", "points": points})
    ranking.sort(key=lambda row: (-row["points"], row["name"].lower()))
    return {"period": period, "top3": ranking[:3], "total_active": len(ranking)}


@api.post("/members/support")
async def member_support_create(payload: MemberSupportIn, user=Depends(get_current_user)):
    ticket = {
        "id": str(uuid.uuid4()), "user_id": user["id"], "user_name": user.get("name"),
        "subject": payload.subject.strip(), "status": "aberto",
        "messages": [{"from": "member", "message": payload.message.strip(), "created_at": iso_now()}],
        "created_at": iso_now(), "updated_at": iso_now(),
    }
    await db.member_support.insert_one(ticket)
    return {"ok": True, "ticket_id": ticket["id"]}


@api.get("/members/support")
async def member_support_list(user=Depends(get_current_user)):
    query = {} if _member_admin(user) else {"user_id": user["id"]}
    items = await db.member_support.find(query, {"_id": 0}).sort("updated_at", DESCENDING).to_list(200)
    return {"items": items}


@api.post("/members/support/{ticket_id}/reply")
async def member_support_reply(ticket_id: str, payload: MemberReplyIn, user=Depends(get_current_user)):
    ticket = await db.member_support.find_one({"id": ticket_id})
    if not ticket or (not _member_admin(user) and ticket.get("user_id") != user["id"]):
        raise HTTPException(status_code=404, detail="Chamado não encontrado.")
    sender = "admin" if _member_admin(user) else "member"
    status = "aguardando_membro" if sender == "admin" else "aguardando_admin"
    await db.member_support.update_one(
        {"id": ticket_id},
        {"$push": {"messages": {"from": sender, "message": payload.message.strip(), "created_at": iso_now()}},
         "$set": {"updated_at": iso_now(), "status": status}},
    )
    return {"ok": True}


@api.post("/members/auto/request")
async def member_auto_request(user=Depends(get_current_user)):
    if _member_admin(user):
        raise HTTPException(status_code=400, detail="A conta administradora já possui acesso.")
    doc = {"id": str(uuid.uuid4()), "user_id": user["id"], "user_name": user.get("name"),
           "email": user.get("email"), "status": "aguardando_pagamento", "created_at": iso_now()}
    await db.member_auto_requests.insert_one(doc)
    return {"ok": True, "request_id": doc["id"], "status": doc["status"]}


@api.get("/admin/users/profit-ranking")
async def admin_users_profit_ranking(user=Depends(get_current_user)):
    """Ranking de lucro líquido realizado em operações REAIS confirmadas."""
    if not _member_admin(user):
        raise HTTPException(status_code=403, detail="Acesso exclusivo do administrador.")

    pipeline = [
        {"$match": {
            "account_type": {"$in": ["real", "REAL"]},
            "simulated": {"$ne": True},
            "trade.order_id": {"$nin": [None, ""]},
            "trade.status": "FECHADA",
            "trade.profit": {"$ne": None},
            "settled_at": {"$ne": None},
            "result": {"$in": ["WIN", "LOSS", "EMPATE"]},
            "user_id": {"$exists": True, "$ne": None},
        }},
        {"$group": {
            "_id": "$user_id",
            "profit": {"$sum": "$trade.profit"},
            "trades": {"$sum": 1},
            "wins": {"$sum": {"$cond": [{"$eq": ["$result", "WIN"]}, 1, 0]}},
            "losses": {"$sum": {"$cond": [{"$eq": ["$result", "LOSS"]}, 1, 0]}},
        }},
        {"$match": {"profit": {"$gt": 0}}},
        {"$sort": {"profit": -1}},
        {"$limit": 100},
    ]
    rows = await db.signals.aggregate(pipeline).to_list(length=100)
    if not rows:
        return {"items": [], "source": "real_broker_confirmed", "simulated_included": False}

    user_ids = [row["_id"] for row in rows]
    members = await db.users.find(
        {"id": {"$in": user_ids}, "role": {"$ne": "admin"}},
        {"_id": 0, "id": 1, "name": 1, "email": 1},
    ).to_list(length=100)
    members_by_id = {member["id"]: member for member in members}
    items = []
    for row in rows:
        member = members_by_id.get(row["_id"])
        if not member:
            continue
        decisive = int(row.get("wins", 0)) + int(row.get("losses", 0))
        items.append({
            "user_id": row["_id"],
            "name": member.get("name") or "Usuário",
            "email": member.get("email") or "",
            "profit": round(float(row.get("profit") or 0), 2),
            "trades": int(row.get("trades") or 0),
            "wins": int(row.get("wins") or 0),
            "losses": int(row.get("losses") or 0),
            "winrate": round(int(row.get("wins") or 0) * 100 / decisive, 1) if decisive else 0,
        })
    return {"items": items, "source": "real_broker_confirmed", "simulated_included": False}


@api.get("/robot/status")
async def robot_public_status():
    maintenance = await _robot_maintenance_enabled()
    return {
        "maintenance": maintenance,
        "message": "Robô em manutenção" if maintenance else "Robô disponível",
    }


@api.get("/admin/robot-control")
async def admin_robot_control(user=Depends(get_current_user)):
    if not _member_admin(user):
        raise HTTPException(status_code=403, detail="Acesso exclusivo do administrador.")
    maintenance = await _robot_maintenance_enabled()
    return {"maintenance": maintenance, "enabled": not maintenance}


@api.post("/admin/robot-control")
async def admin_set_robot_control(request: Request, user=Depends(get_current_user)):
    if not _member_admin(user):
        raise HTTPException(status_code=403, detail="Acesso exclusivo do administrador.")
    payload = await request.json()
    maintenance = bool(payload.get("maintenance", False))
    await db.app_settings.update_one(
        {"_id": "robot_control"},
        {"$set": {"maintenance": maintenance, "updated_at": iso_now(), "updated_by": user.get("email", "")}},
        upsert=True,
    )
    if maintenance:
        for user_id, state in list(_SCAN_STATE.items()):
            state["running"] = False
            state["auto_trade"] = False
            state["paused"] = False
            state["message"] = "Robô em manutenção. O administrador desativou temporariamente o sistema."
    return {
        "ok": True,
        "maintenance": maintenance,
        "enabled": not maintenance,
        "message": "Robô em manutenção ativada." if maintenance else "Robô reativado.",
    }


@api.get("/admin/competition/participants")
async def admin_competition_participants(user=Depends(get_current_user)):
    if not _member_admin(user):
        raise HTTPException(status_code=403, detail="Acesso exclusivo do administrador.")

    participants = await db.competition_participants.find(
        {}, {"_id": 0}
    ).sort("joined_at", DESCENDING).to_list(5000)
    user_ids = [p.get("user_id") for p in participants if p.get("user_id")]
    stats_by_user = {}

    if user_ids:
        local_tz = timezone(timedelta(hours=-3))
        local_now = datetime.now(local_tz)
        week_start_local = datetime.combine(
            local_now.date() - timedelta(days=local_now.weekday()),
            time.min,
            tzinfo=local_tz,
        )
        week_start_utc = week_start_local.astimezone(timezone.utc).isoformat()
        settled = await db.signals.find(
            {
                "user_id": {"$in": user_ids},
                "account_type": {"$regex": "^real$", "$options": "i"},
                "simulated": {"$ne": True},
                "trade.order_id": {"$nin": [None, ""]},
                "trade.status": "FECHADA",
                "trade.profit": {"$ne": None},
                "result": {"$in": ["WIN", "LOSS", "EMPATE"]},
                "settled_at": {"$ne": None},
            },
            {
                "_id": 0, "user_id": 1, "result": 1,
                "trade.profit": 1, "settled_at": 1,
            },
        ).to_list(20000)

        for participant in participants:
            uid = participant.get("user_id")
            stats_by_user[uid] = {
                "trades": 0, "wins": 0, "losses": 0, "ties": 0,
                "profit": 0.0, "week_trades": 0,
                "week_wins": 0, "week_losses": 0, "week_ties": 0,
                "week_profit": 0.0,
            }

        for signal in settled:
            stats = stats_by_user.get(signal.get("user_id"))
            if stats is None:
                continue
            try:
                profit = float((signal.get("trade") or {}).get("profit"))
            except (TypeError, ValueError):
                continue
            result = str(signal.get("result") or "").upper()
            stats["trades"] += 1
            stats["profit"] += profit
            if result == "WIN":
                stats["wins"] += 1
            elif result == "LOSS":
                stats["losses"] += 1
            else:
                stats["ties"] += 1

            if str(signal.get("settled_at") or "") >= week_start_utc:
                stats["week_trades"] += 1
                stats["week_profit"] += profit
                if result == "WIN":
                    stats["week_wins"] += 1
                elif result == "LOSS":
                    stats["week_losses"] += 1
                else:
                    stats["week_ties"] += 1

    items = []
    for participant in participants:
        stats = stats_by_user.get(participant.get("user_id"), {})
        items.append({
            **participant,
            **{
                key: round(value, 2) if key in {"profit", "week_profit"} else value
                for key, value in stats.items()
            },
        })
    items.sort(
        key=lambda item: (item.get("profit", 0), item.get("week_profit", 0)),
        reverse=True,
    )
    return {
        "items": items,
        "total": len(items),
        "account_scope": "REAL",
        "week_start": week_start_utc if user_ids else None,
        "counting_rule": "Somente ordens reais fechadas, não simuladas e confirmadas pela corretora.",
    }


@api.get("/admin/members")
async def admin_members(user=Depends(get_current_user)):
    if not _member_admin(user):
        raise HTTPException(status_code=403, detail="Acesso exclusivo do administrador.")
    members = await db.users.find({"role": {"$ne": "admin"}}, {"_id": 0, "password_hash": 0}).to_list(2000)
    requests = await db.member_auto_requests.find({}, {"_id": 0}).sort("created_at", DESCENDING).to_list(200)
    tickets = await db.member_support.find({}, {"_id": 0}).sort("updated_at", DESCENDING).to_list(200)
    affiliate_clicks = await db.affiliate_clicks.find({}, {"_id": 0}).sort("last_clicked_at", DESCENDING).to_list(500)
    return {"members": members, "auto_requests": requests, "support_tickets": tickets,
            "affiliate_clicks": affiliate_clicks}


@api.post("/admin/members/{user_id}/status")
async def admin_set_member_status(user_id: str, payload: MemberStatusIn, user=Depends(get_current_user)):
    if not _member_admin(user):
        raise HTTPException(status_code=403, detail="Acesso exclusivo do administrador.")
    member = await db.users.find_one({"id": user_id, "role": {"$ne": "admin"}})
    if not member:
        raise HTTPException(status_code=404, detail="Membro não encontrado.")
    status = "blocked" if payload.blocked else "active"
    update = {"membership_status": status, "membership_status_updated_at": iso_now(),
              "membership_status_updated_by": user["id"]}
    if payload.blocked:
        update["blocked_at"] = iso_now()
        update["blocked_reason"] = (payload.reason or "").strip() or "Bloqueio administrativo"
    else:
        update["blocked_at"] = None
        update["blocked_reason"] = None
    await db.users.update_one({"id": user_id}, {"$set": update})
    return {"ok": True, "user_id": user_id, "membership_status": status}


@api.post("/admin/members/{user_id}/affiliate-decision")
async def admin_decide_member_affiliate(user_id: str, request: Request, user=Depends(get_current_user)):
    """Aceita ou recusa um cadastro afiliado após revisão do administrador."""
    if not _member_admin(user):
        raise HTTPException(status_code=403, detail="Acesso exclusivo do administrador.")
    member = await db.users.find_one({"id": user_id, "role": {"$ne": "admin"}})
    if not member:
        raise HTTPException(status_code=404, detail="Membro não encontrado.")
    click = await db.affiliate_clicks.find_one({"user_id": user_id})
    if not click:
        raise HTTPException(status_code=409, detail="Este membro ainda não possui registro de clique ou conversão afiliada.")
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    decision = str(payload.get("decision", "")).strip().lower()
    if decision not in {"approve", "reject"}:
        raise HTTPException(status_code=422, detail="Decisão inválida. Use approve ou reject.")
    now = iso_now()
    if decision == "approve":
        await db.users.update_one({"id": user_id}, {"$set": {
            "affiliate_verified": True,
            "affiliate_verified_at": now,
            "affiliate_verification_method": "admin_review",
            "affiliate_verified_by": user["id"],
            "affiliate_review_status": "approved",
        }})
        status = "approved"
        message = "Cadastro aprovado e áreas do Purple Signal liberadas."
    else:
        await db.users.update_one({"id": user_id}, {"$set": {
            "affiliate_verified": False,
            "affiliate_reviewed_at": now,
            "affiliate_review_status": "rejected",
            "affiliate_rejected_by": user["id"],
        }})
        status = "rejected"
        message = "Cadastro recusado. O acesso às áreas permanece restrito."
    await db.affiliate_clicks.update_one({"user_id": user_id}, {"$set": {
        "status": status, "reviewed_at": now, "reviewed_by": user["id"],
    }})
    await db.affstore_events.update_many(
        {"purple_signal_user_id": user_id},
        {"$set": {"status": status, "reviewed_at": now, "reviewed_by": user["id"]}},
    )
    return {"ok": True, "user_id": user_id, "status": status, "message": message}


@api.post("/admin/members/{user_id}/affiliate-release")
async def admin_release_member_affiliate(user_id: str, user=Depends(get_current_user)):
    """Liberação manual das áreas do robô após conferência administrativa do cadastro afiliado."""
    if not _member_admin(user):
        raise HTTPException(status_code=403, detail="Acesso exclusivo do administrador.")
    member = await db.users.find_one({"id": user_id, "role": {"$ne": "admin"}})
    if not member:
        raise HTTPException(status_code=404, detail="Membro não encontrado.")
    click = await db.affiliate_clicks.find_one({"user_id": user_id})
    if not click:
        raise HTTPException(status_code=409, detail="Este membro ainda não aparece na lista de cliques do link afiliado.")
    now = iso_now()
    await db.users.update_one({"id": user_id}, {"$set": {
        "affiliate_verified": True,
        "affiliate_verified_at": now,
        "affiliate_verification_method": "admin_manual",
        "affiliate_verified_by": user["id"],
    }})
    await db.affiliate_clicks.update_one({"user_id": user_id}, {"$set": {
        "status": "manual_verified",
        "verified_at": now,
        "verified_by": user["id"],
    }})
    return {"ok": True, "user_id": user_id, "status": "manual_verified",
            "message": "Áreas do Purple Signal liberadas manualmente pelo administrador."}


@api.post("/admin/members/{user_id}/auto-grant")
async def admin_grant_member_auto(user_id: str, payload: MemberAutoGrantIn, user=Depends(get_current_user)):
    if not _member_admin(user):
        raise HTTPException(status_code=403, detail="Acesso exclusivo do administrador.")
    member = await db.users.find_one({"id": user_id, "role": {"$ne": "admin"}})
    if not member:
        raise HTTPException(status_code=404, detail="Membro não encontrado.")
    code = "PS-" + secrets.token_urlsafe(12)
    expires = (utc_now() + timedelta(days=payload.days)).isoformat()
    await db.users.update_one({"id": user_id}, {"$set": {
        "member_auto_access": {"password_hash": hash_password(code), "expires_at": expires, "issued_at": iso_now()}
    }})
    await db.member_auto_requests.update_many({"user_id": user_id}, {"$set": {"status": "liberado", "updated_at": iso_now()}})
    return {"ok": True, "temporary_password": code, "expires_at": expires}



@api.post("/auth/register")
async def register(payload: RegisterIn, request: Request, response: Response):
    email = payload.email.lower()
    if await db.users.find_one({"email": email}):
        raise HTTPException(status_code=400, detail="E-mail já cadastrado")

    user = {
        "id": str(uuid.uuid4()),
        "email": email,
        "name": payload.name,
        "password_hash": hash_password(payload.password),
        "role": "user",
        "affiliate_ref": (payload.affiliate_ref or "").strip() or None,
        "affiliate_tracking_token": secrets.token_urlsafe(24),
        "affiliate_verified": False,
        "membership_status": "active",
        "created_at": iso_now(),
    }
    await db.users.insert_one(user)
    await _register_account_device(user["id"], request)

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
async def login(payload: LoginIn, request: Request, response: Response):
    email = payload.email.lower()
    user = await db.users.find_one({"email": email})

    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Credenciais inválidas")

    await _member_record_today(user["id"])
    if str(user.get("role", "")).lower() != "admin":
        await _register_account_device(user["id"], request)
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
    await _member_record_today(user["id"])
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
    old = _BROKER_SESSIONS.get(user_id)
    requested_broker = str(payload.broker).strip().lower()
    requested_email = str(payload.email).strip().lower()
    requested_type = str(payload.account_type).strip().lower()

    # O segundo aparelho reutiliza a sessão da mesma conta IQ Option.
    # Não derruba scanner nem conexão já ativos.
    if old and old.connected:
        same_broker_account = (
            str(old.broker).strip().lower() == requested_broker
            and str(old.email).strip().lower() == requested_email
            and str(old.account_type).strip().lower() == requested_type
        )
        if same_broker_account:
            return {**_session_out(old), "shared_session": True, "message": "Esta conta IQ Option já está conectada. Painel e operações compartilhados."}
        raise HTTPException(
            status_code=409,
            detail="Já existe uma conta IQ Option conectada neste usuário Purple Signal. Para manter os dois aparelhos sincronizados, conecte a mesma conta IQ Option nos dois.",
        )

    if old:
        _BROKER_SESSIONS.pop(user_id, None)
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
    return {**_session_out(session), "shared_session": False}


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
        "shared_session": True,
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
        "strategy_mode": "balanced",
        "combo_indicators": [],
        "combo_min_confirmations": 0,
    })
    await db.user_strategy_settings.update_one(
        {"user_id": user["id"]},
        {"$set": {
            "timeframe": "M1",
            "min_confidence": payload.min_confidence,
            "amount": payload.amount,
            "target_gain": payload.target_gain,
            "max_loss": payload.max_loss,
            "progression_mode": payload.progression_mode,
            "soros_steps": payload.soros_steps,
            "strategy_mode": "balanced",
            "combo_indicators": [],
            "combo_min_confirmations": 0,
            "updated_at": iso_now(),
        }},
        upsert=True,
    )
    state["progression_level"] = 0
    state["progression_profit_pool"] = 0.0
    state["gale_asset"] = None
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


class ScanRankSelectionIn(BaseModel):
    asset: str = Field(min_length=1, max_length=120)
    option_type: str = Field(default="binary", max_length=30)
    candle_ts: int


@api.post("/scan/select")
async def scan_select_ranked_signal(payload: ScanRankSelectionIn, user=Depends(get_current_user)):
    """Prioriza um candidato do ranking no automático ou prepara a aprovação semiautomática."""
    user_id = user["id"]
    state = _state(user_id)
    session = _BROKER_SESSIONS.get(user_id)
    automatic = bool(state.get("auto_trade"))

    if not state.get("running"):
        raise HTTPException(status_code=409, detail="Ative o scanner antes de selecionar um sinal do ranking.")
    if not session or not session.connected:
        raise HTTPException(status_code=400, detail="Conecte a corretora antes de selecionar um sinal.")
    if state.get("paused"):
        raise HTTPException(status_code=409, detail="Robô pausado; retome antes de selecionar um sinal.")
    if state.get("risk_halted"):
        raise HTTPException(status_code=423, detail="Proteção de banca ativada; nenhuma nova entrada pode ser criada.")

    asset = payload.asset.strip()
    option_type = payload.option_type.strip().lower()
    candidate = next((
        item for item in (state.get("ranking") or [])
        if str(item.get("asset") or "") == asset
        and str(item.get("option_type") or "binary").lower() == option_type
        and int(item.get("candle_ts") or 0) == int(payload.candle_ts)
    ), None)
    if not candidate:
        raise HTTPException(status_code=409, detail="Este item saiu do ranking ou foi atualizado. Selecione o sinal atual.")

    direction = str(candidate.get("direction") or "").upper()
    confidence = float(candidate.get("confidence") or 0)
    if direction not in {"CALL", "PUT"} or not bool(candidate.get("signal_ready")):
        raise HTTPException(status_code=409, detail="Este ativo ainda não possui um candidato direcional CALL/PUT.")
    if automatic:
        final_status = str((candidate.get("indicators") or {}).get("final_entry_confirmation") or "").upper()
        final_passed = bool((candidate.get("indicators") or {}).get("final_entry_confirmation_passed"))
        if not bool(candidate.get("entry_confirmed")) or not final_passed or not _entry_status_approved(final_status):
            raise HTTPException(status_code=409, detail="No automático, selecione somente um sinal com confirmação técnica final aprovada.")
        if confidence < float(state.get("min_confidence") or 0):
            raise HTTPException(status_code=409, detail="A confiança deste sinal está abaixo do mínimo configurado.")
    if not bool(candidate.get("execution_available")) or option_type not in _m1_operable_modes(session, asset):
        reason = str(candidate.get("execution_block_reason") or "Modalidade não confirmada para execução M1.")
        raise HTTPException(status_code=409, detail=f"{asset}: {reason}")
    if asset not in session.assets or option_type not in session.asset_modes.get(asset, ["binary"]):
        raise HTTPException(status_code=409, detail="Ativo ou modalidade não confirmado pela corretora.")

    close_ts = int(candidate.get("candle_close_at") or 0)
    if close_ts <= int(utc_now().timestamp()):
        raise HTTPException(status_code=409, detail="A vela atual já fechou. Aguarde a próxima leitura do ativo.")

    scope = {
        "user_id": user_id,
        "session_id": state["session_id"],
        "asset": asset,
        "option_type": option_type,
        "candle_ts": int(payload.candle_ts),
    }
    if automatic:
        active_order = await db.signals.find_one({
            "user_id": user_id,
            "broker": session.broker,
            "account_type": session.account_type,
            "simulated": bool(session.simulated),
            "result": "PENDENTE",
            "$or": [
                {"approval_status": {"$in": ["EXECUTANDO", "EXECUTANDO_REAVALIACAO"]}},
                {
                    "approval_status": {"$in": ["AUTOMATICO_ENVIADO", "CONFIRMADO"]},
                    "trade.order_id": {"$exists": True, "$nin": [None, ""]},
                },
                {"approval_status": "ENVIO_INDETERMINADO"},
            ],
        }, {"_id": 0, "id": 1})
        if active_order:
            raise HTTPException(status_code=409, detail="Já existe uma ordem em andamento ou aberta. Aguarde a liquidação antes de escolher outra.")

    existing = await db.signals.find_one(scope, {"_id": 0, "id": 1, "approval_status": 1})
    if automatic:
        pending_manual = await db.signals.find_one({
            "user_id": user_id, "session_id": state["session_id"],
            "result": "PENDENTE", "approval_status": "AGUARDANDO_REAVALIACAO",
            "manual_rank_selection": True,
        }, {"_id": 0, "id": 1})
        if pending_manual and (not existing or pending_manual.get("id") != existing.get("id")):
            raise HTTPException(status_code=409, detail="Já existe uma seleção do ranking aguardando o fechamento da vela.")
    if existing:
        if automatic and existing.get("approval_status") == "AGUARDANDO_REAVALIACAO":
            # A escolha do usuário substitui toda a fila ainda não enviada,
            # preservando apenas o sinal escolhido. Ordens já reivindicadas,
            # enviadas ou com resultado indeterminado não são tocadas.
            await db.signals.delete_many({
                "user_id": user_id,
                "session_id": state["session_id"],
                "result": "PENDENTE",
                "approval_status": "AGUARDANDO_REAVALIACAO",
                "trade.order_id": {"$in": [None, ""]},
                "id": {"$ne": existing["id"]},
            })
            await db.signals.update_one(scope, {"$set": {
                "manual_rank_selection": True,
                "selected_from": "scanner_ranking",
                "selected_at": iso_now(),
            }})
            state["last_signal_candle"][f"{asset}:{option_type}"] = int(payload.candle_ts)
            return {
                "ok": True, "signal_id": existing["id"],
                "message": f"{asset} {direction} selecionado. O envio ficará aguardando o fechamento desta vela.",
            }
        if not automatic and existing.get("approval_status") == "AGUARDANDO_CONFIRMACAO":
            return {"ok": True, "signal_id": existing["id"], "message": "Este sinal já está aguardando sua confirmação."}
        raise HTTPException(status_code=409, detail="Este sinal já foi processado ou está registrado.")

    if automatic:
        # A escolha explícita no ranking substitui somente sinais automáticos
        # ainda não enviados. Ordens em execução/abertas nunca são canceladas.
        await db.signals.delete_many({
            "user_id": user_id,
            "session_id": state["session_id"],
            "result": "PENDENTE",
            "approval_status": "AGUARDANDO_REAVALIACAO",
            "manual_rank_selection": {"$ne": True},
            "trade.order_id": {"$in": [None, ""]},
        })

    doc = _signal_doc(user_id, candidate, "M1", session, state)
    doc["manual_rank_selection"] = True
    doc["selected_from"] = "scanner_ranking"
    doc["selected_at"] = iso_now()
    await db.signals.insert_one(doc)
    state["last_signal_candle"][f"{asset}:{option_type}"] = int(payload.candle_ts)
    if automatic:
        state["message"] = f"Seleção do ranking: {asset} {direction}. Aguardando o fechamento da vela para enviar uma única ordem."
        message = f"{asset} {direction} selecionado. A ordem será enviada automaticamente somente depois que a vela atual fechar."
    else:
        message = f"Sinal {direction} de {asset} selecionado. O sistema está preparando a confirmação para envio à corretora."
    return {"ok": True, "signal_id": doc["id"], "message": message}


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
        "remaining": len(session.assets), "errors": 0, "empty": 0,
        "broker_errors": 0, "not_active": 0, "missing": 0,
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
    saved_strategy = await db.user_strategy_settings.find_one({"user_id": user_id}, {"_id": 0})
    if saved_strategy:
        # Preferências operacionais persistidas são reaplicadas ao abrir outro
        # aparelho ou após recriação do estado em memória.
        for key in ("min_confidence", "amount", "target_gain", "max_loss", "progression_mode", "soros_steps"):
            if saved_strategy.get(key) is not None:
                state[key] = saved_strategy[key]
        state.update({
            "strategy_mode": "balanced",
            "combo_indicators": [],
            "combo_min_confirmations": 0,
        })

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
        "auto_trade_password_configured": bool(os.environ.get("AUTO_TRADE_PASSWORD") or os.environ.get("AUTO_TRADE_PASSOWORD")),
        "amount": state["amount"],
        "target_gain": state["target_gain"],
        "max_loss": state["max_loss"],
        "progression_mode": state.get("progression_mode", "none"),
        "soros_steps": state.get("soros_steps", 1),
        "strategy_mode": state.get("strategy_mode", "balanced"),
        "combo_indicators": state.get("combo_indicators", ["rsi", "kdj", "ema", "macd", "candle_strength"]),
        "combo_min_confirmations": state.get("combo_min_confirmations", 3),
        "progression_level": state.get("progression_level", 0),
        "gale_asset": state.get("gale_asset"),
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
# Rotas de controle do robô
# ---------------------------------------------------------------------------

@api.post("/robot/start")
async def robot_start(
    payload: RobotConfigIn,
    user=Depends(get_current_user),
):
    user_id = user["id"]
    if await _robot_maintenance_enabled():
        raise HTTPException(status_code=503, detail="Robô em manutenção. Novas ativações estão temporariamente bloqueadas.")
    configured_password = os.environ.get("AUTO_TRADE_PASSWORD") or os.environ.get("AUTO_TRADE_PASSOWORD", "")
    if not configured_password:
        raise HTTPException(status_code=503, detail="Senha geral do modo automático não foi configurada no servidor.")
    if not hmac.compare_digest(payload.password, configured_password):
        raise HTTPException(status_code=401, detail="Senha geral do modo automático inválida.")

    # A senha geral vem sempre do Environment (AUTO_TRADE_PASSWORD).
    # Membros continuam precisando de uma liberação ativa; isso é independente
    # da senha compartilhada que autoriza o modo automático.
    if not _member_admin(user) and not _member_auto_active(user):
        raise HTTPException(status_code=403, detail="Modo automático bloqueado. É necessária uma liberação paga válida por até 30 dias.")

    state = _state(user_id)
    session = _BROKER_SESSIONS.get(user_id)
    if not session or not session.connected:
        raise HTTPException(status_code=400, detail="A sessão da corretora não está conectada. Reconecte antes de ativar o automático.")
    await db.user_strategy_settings.update_one(
        {"user_id": user_id},
        {"$set": {
            "timeframe": "M1",
            "min_confidence": state.get("min_confidence", 60),
            "amount": payload.amount,
            "target_gain": payload.target_gain,
            "max_loss": payload.max_loss,
            "progression_mode": payload.progression_mode,
            "soros_steps": payload.soros_steps,
            "updated_at": iso_now(),
        }},
        upsert=True,
    )

    # Atualiza a lista diretamente na corretora antes de validar o Auto-trade.
    # A lista recebida durante a conexão pode vir vazia ou ficar desatualizada.
    try:
        asset_counts = await refresh_market_assets(session)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Falha ao atualizar ativos antes de ativar o Auto-trade")
        raise HTTPException(
            status_code=502,
            detail=f"Não foi possível confirmar os ativos na corretora: {str(exc)[:180]}",
        )

    if not session.assets:
        raise HTTPException(
            status_code=409,
            detail="A corretora respondeu à atualização, mas não confirmou ativos disponíveis. Verifique a conexão e atualize o mercado na corretora.",
        )
    logger.info(
        "Auto-trade: ativos atualizados antes da ativação; total=%s, turbo=%s",
        asset_counts.get("total", len(session.assets)),
        sum("turbo" in modes for modes in session.asset_modes.values()),
    )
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
        raise HTTPException(status_code=409, detail=str(preparation.get("reason") or "A preparação técnica ainda não foi concluída."))
    asset = pending_doc.get("asset")
    option_type = str(pending_doc.get("option_type") or "binary").lower()
    if option_type not in _m1_operable_modes(session, asset):
        raise HTTPException(status_code=409, detail=f"{asset}: modalidade {option_type.upper()} não está liberada para execução M1 pela corretora.")
    # A pré-validação ocorre em T-20s; antes do envio, confirma novamente o
    # candle mais recente para não encaminhar uma direção que já perdeu força.
    live_candles = (
        state.get("live_candles", {}).get(asset)
        or state.get("candles", {}).get(asset)
        or []
    )
    if len(live_candles) < 100:
        raise HTTPException(status_code=409, detail=f"Aguardando 100 candles válidos para revalidar a entrada (recebidos: {len(live_candles)}).")
    fresh_analysis = _analyze_with_confirmed_momentum_reversal(live_candles, pending_doc.get("strategy_config") or _strategy_config_from_state(state))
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
        and _entry_status_approved(manual_status)
        and float(fresh_analysis.get("confidence") or 0) >= float(state.get("min_confidence") or 0)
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
        {"$set": {
            "approval_status": "EXECUTANDO",
            "approved_at": iso_now(),
            "execution_started_at": iso_now(),
        }},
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
        {"$set": {"trade": trade, "operation_analysis": doc.get("operation_analysis"), "direction": doc.get("direction"), "price": doc.get("price"),
                  "entry_review": doc.get("entry_review"), "approval_status": approval_status,
                  "execution_state": "ACEITA" if executed and trade.get("order_id") else "ENVIO_INDETERMINADO" if str(trade.get("status") or "").upper() == "ENVIO_INDETERMINADO" else "REJEITADA",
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
    # O histórico atual é filtrado pela sessão compartilhada da conta.
    # Todos os aparelhos do mesmo usuário consultam o mesmo state/session_id;
    # as sessões anteriores continuam preservadas no arquivo.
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


@api.post("/brain/learn/{signal_id}")
async def submit_operation_to_brain(signal_id: str, user=Depends(get_current_user)):
    """Marca uma operação escolhida pelo usuário como exemplo explícito de aprendizagem."""
    user_id = user["id"]
    sig = await db.signals.find_one({"id": signal_id, "user_id": user_id}, {"_id": 0})
    if not sig:
        raise HTTPException(status_code=404, detail="Operação não encontrada.")
    result = str(sig.get("result") or "").upper()
    if result not in {"WIN", "LOSS", "EMPATE"}:
        raise HTTPException(status_code=409, detail="Só é possível ensinar o cérebro com uma operação finalizada.")
    trade = sig.get("trade") or {}
    if not trade.get("order_id"):
        raise HTTPException(status_code=409, detail="A operação não possui uma ordem confirmada para aprendizagem.")
    analysis = sig.get("operation_analysis") or {}
    indicators = dict(analysis.get("indicators") or sig.get("indicators") or {})
    snapshot = dict(sig.get("brain_snapshot") or {})
    features = dict(snapshot.get("features") or {})
    mode = str(indicators.get("strategy_mode") or features.get("strategy_mode") or "balanced")
    features.update({
        "asset": str(sig.get("asset") or "UNKNOWN"),
        "timeframe": str(sig.get("timeframe") or "M1"),
        "direction": str(sig.get("direction") or "NEUTRO").upper(),
        "strategy_mode": mode,
        "rsi_status": str(indicators.get("rsi_status") or "UNKNOWN"),
        "kdj_direction": str(indicators.get("kdj_direction") or "UNKNOWN"),
        "macd_status": str(indicators.get("macd_status") or indicators.get("macd_direction") or "UNKNOWN"),
    })
    pattern_key = str(snapshot.get("pattern_key") or "|".join(str(v) for v in features.values()))
    snapshot.update({
        "pattern_key": pattern_key, "features": features,
        "indicators": {
            key: indicators.get(key) for key in (
                "rsi", "rsi14", "rsi_direction", "ema9", "ema20", "ema50", "ema100",
                "kdj_k", "kdj_d", "kdj_j", "macd", "macd_signal", "macd_histogram",
                "macd_direction", "adx", "candle_strength_direction",
                "buyer_strength_score", "seller_strength_score", "strategy_mode",
                "strategy_votes", "strategy_confirmations",
            ) if indicators.get(key) is not None
        },
        "captured_at": snapshot.get("captured_at") or sig.get("ts") or iso_now(),
        "entry_reason": analysis.get("entry_reason") or (sig.get("entry_review") or {}).get("reason") or "",
        "entry_price": analysis.get("entry_price", sig.get("price")),
        "close_price": analysis.get("close_price"),
        "candles_before": (analysis.get("candles_before") or [])[-20:],
        "candles_after": (analysis.get("candles_after") or [])[-12:],
        "user_selected_for_learning": True,
    })
    selected_at = iso_now()
    event = {
        "signal_id": signal_id, "user_id": user_id, "pattern_key": pattern_key,
        "snapshot": snapshot, "result": result, "asset": sig.get("asset"),
        "timeframe": sig.get("timeframe"), "direction": sig.get("direction"),
        "broker": sig.get("broker"), "account_type": sig.get("account_type"),
        "simulated": bool(sig.get("simulated")),
        "account_source": "DEMO" if sig.get("simulated") or str(sig.get("account_type") or "").lower() == "demo" else "REAL",
        "settled_at": sig.get("settled_at") or selected_at,
        "user_selected": True, "learning_source": "USER_SELECTED",
        "user_selected_at": selected_at,
    }
    await db.strategy_brain_events.update_one(
        {"signal_id": signal_id, "user_id": user_id},
        {"$set": event},
        upsert=True,
    )
    await db.signals.update_one(
        {"id": signal_id, "user_id": user_id},
        {"$set": {"brain_learning_submitted": True, "brain_learning_submitted_at": selected_at}},
    )
    _QUANTUM_BRAIN_CACHE.pop(user_id, None)
    return {"ok": True, "learned": True, "result": result,
            "message": "Operação enviada ao cérebro. O padrão e o resultado foram associados à estratégia utilizada."}


@api.get("/signals/{signal_id}/analysis")
async def signal_operation_analysis(signal_id: str, user=Depends(get_current_user)):
    """Entrega a análise detalhada de uma operação pertencente ao usuário autenticado."""
    doc = await db.signals.find_one({"id": signal_id, "user_id": user["id"]}, {"_id": 0})
    if not doc:
        raise HTTPException(status_code=404, detail="Operação não encontrada.")
    trade = doc.get("trade") or {}
    if not trade.get("order_id") and str(trade.get("status") or "").upper() != "FECHADA":
        raise HTTPException(status_code=409, detail="Este registro ainda não possui uma ordem executada para analisar.")
    analysis = doc.get("operation_analysis") or {}
    return {
        "id": doc.get("id"), "asset": doc.get("asset"), "direction": doc.get("direction"),
        "timeframe": doc.get("timeframe"), "broker": doc.get("broker"),
        "account_type": doc.get("account_type"), "simulated": bool(doc.get("simulated")),
        "confidence": doc.get("confidence"), "entry_price": analysis.get("entry_price", doc.get("price")),
        "close_price": doc.get("close_price"), "entry_at": analysis.get("entry_at", doc.get("approved_at", doc.get("ts"))),
        "expires_at": doc.get("expires_at"), "settled_at": doc.get("settled_at"),
        "result": doc.get("result"), "profit": doc.get("profit", trade.get("profit")),
        "trade": trade, "reason": analysis.get("entry_reason"),
        "indicators": analysis.get("indicators") or doc.get("indicators") or {},
        "entry_review": analysis.get("entry_review") or doc.get("entry_review") or {},
        "candles_before": analysis.get("candles_before") or [],
        "candles_after": analysis.get("candles_after") or [],
        "exit_price": doc.get("close_price") or (
            (analysis.get("candles_after") or [{}])[-1].get("close")
            if analysis.get("candles_after") else None
        ),
        "snapshot_available": bool(analysis.get("candles_before")),
        "brain_learning_submitted": bool(doc.get("brain_learning_submitted")),
        "strategy_mode": str(((analysis.get("indicators") or {}).get("strategy_mode")) or "balanced"),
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
    timeframe: str = Query(default="M1", pattern="^M1$"),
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
# Ponte local MetaTrader 5 (ActivTrades) — somente dados nesta etapa
# ---------------------------------------------------------------------------
class MT5BridgeHeartbeatIn(BaseModel):
    connected: bool
    login: int
    server: str = Field(min_length=1, max_length=120)
    account_mode: str = Field(default="demo", pattern="^(demo|real)$")
    currency: str = Field(default="", max_length=12)
    balance: float = 0
    equity: float = 0
    margin: float = 0
    symbols: list[str] = Field(default_factory=list, max_length=500)
    positions: list[dict] = Field(default_factory=list, max_length=100)
    terminal_version: str = Field(default="", max_length=80)
    reported_at: str = Field(default_factory=iso_now)


class MT5BridgeCandlesIn(BaseModel):
    symbol: str = Field(min_length=1, max_length=80)
    timeframe: str = Field(default="M1", pattern="^M1$")
    candles: list[dict] = Field(min_length=1, max_length=150)
    tick_size: float = Field(default=0.0, ge=0.0)
    reported_at: str = Field(default_factory=iso_now)


class MT5AutoToggleIn(BaseModel):
    enabled: bool


class MT5OrderResultIn(BaseModel):
    command_id: str = Field(min_length=8, max_length=80)
    status: str = Field(min_length=2, max_length=40)
    order_ticket: int | None = None
    position_ticket: int | None = None
    volume: float | None = None
    price: float | None = None
    message: str = Field(default="", max_length=500)
    details: dict = Field(default_factory=dict)


def _verify_mt5_bridge_token(provided: str | None) -> None:
    expected = str(os.environ.get("MT5_BRIDGE_TOKEN") or "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="MT5_BRIDGE_TOKEN ainda não foi configurado no Render.")
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Token da ponte MT5 inválido.")


async def _mt5_bridge_fresh() -> dict:
    state = await db.mt5_bridge_state.find_one({"_id": "activtrades_demo"})
    if not state or state.get("status") != "connected":
        raise HTTPException(status_code=409, detail="Conector MT5 não está conectado.")
    updated = state.get("updated_at")
    if not isinstance(updated, datetime):
        raise HTTPException(status_code=409, detail="Heartbeat MT5 sem data válida.")
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=timezone.utc)
    if (utc_now() - updated).total_seconds() > 90:
        raise HTTPException(status_code=409, detail="Heartbeat MT5 expirado.")
    if int(state.get("login") or 0) != 6297698 or state.get("server") != "ActivTradesMarkets-Server" or state.get("account_mode") != "demo":
        raise HTTPException(status_code=403, detail="Conta não corresponde à ActivTrades Demo autorizada.")
    return state


@api.post("/mt5/bridge/heartbeat")
async def mt5_bridge_heartbeat(payload: MT5BridgeHeartbeatIn, x_mt5_bridge_token: str | None = Header(default=None)):
    _verify_mt5_bridge_token(x_mt5_bridge_token)
    if payload.account_mode != "demo" or payload.login != 6297698 or payload.server != "ActivTradesMarkets-Server":
        raise HTTPException(status_code=403, detail="Somente a conta Demo ActivTrades autorizada pode conectar.")
    if not payload.connected:
        raise HTTPException(status_code=409, detail="Terminal MT5 informou conexão indisponível.")
    document = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
    document.update({"_id":"activtrades_demo","provider":"MetaTrader 5","broker":"ActivTrades","account_mode":"demo","updated_at":utc_now(),"status":"connected"})
    await db.mt5_bridge_state.replace_one({"_id":"activtrades_demo"}, document, upsert=True)
    return {"ok":True,"status":"connected","symbols_received":len(payload.symbols),"orders_enabled":True}


def _mt5_three_signal_analysis(candles: list[dict]) -> dict:
    """Estratégia isolada do MT5: entrada quando 2 de 3 confirmações concordam."""
    frame = pd.DataFrame(candles)
    if len(frame) < 35:
        return {"direction":"NEUTRO","candidate_direction":"NEUTRO","ready":False,"reason":"Aguardando candles suficientes para MACD e RSI.","votes":0,"required_votes":2,"macd_status":"AGUARDANDO","rsi_status":"AGUARDANDO","candle_status":"AGUARDANDO","atr_value":0.0}
    for col in ("open","high","low","close"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["open","high","low","close"]).reset_index(drop=True)
    if len(frame) < 35:
        return {"direction":"NEUTRO","candidate_direction":"NEUTRO","ready":False,"reason":"Candles OHLC insuficientes.","votes":0,"required_votes":2,"macd_status":"AGUARDANDO","rsi_status":"AGUARDANDO","candle_status":"AGUARDANDO","atr_value":0.0}
    close, high, low = frame.close, frame.high, frame.low
    macd_line = close.ewm(span=5, adjust=False).mean() - close.ewm(span=13, adjust=False).mean()
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_direction = "CALL" if macd_line.iloc[-1] > macd_signal.iloc[-1] else "PUT" if macd_line.iloc[-1] < macd_signal.iloc[-1] else "NEUTRO"
    macd_status = "COMPRA" if macd_direction == "CALL" else "VENDA" if macd_direction == "PUT" else "NEUTRO"

    delta = close.diff()
    gains = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    losses = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gains / losses.replace(0, float("nan"))
    rsi_series = (100 - 100/(1+rs)).fillna(50)
    current_rsi = float(rsi_series.iloc[-1])
    previous_rsi = float(rsi_series.iloc[-2])
    rsi_direction = "CALL" if current_rsi > 50 or (previous_rsi <= 30 and current_rsi > previous_rsi) else "PUT" if current_rsi < 50 or (previous_rsi >= 70 and current_rsi < previous_rsi) else "NEUTRO"
    rsi_status = ("COMPRA" if rsi_direction == "CALL" else "VENDA" if rsi_direction == "PUT" else "NEUTRO") + f" ({current_rsi:.1f})"

    last = frame.iloc[-1]
    candle_range = max(float(last.high-last.low), 1e-12)
    body_ratio = abs(float(last.close-last.open))/candle_range
    close_position = (float(last.close)-float(last.low))/candle_range
    if float(last.close) > float(last.open) and body_ratio >= 0.50 and close_position >= 0.65:
        candle_direction, candle_status = "CALL", "FORÇA COMPRADORA"
    elif float(last.close) < float(last.open) and body_ratio >= 0.50 and close_position <= 0.35:
        candle_direction, candle_status = "PUT", "FORÇA VENDEDORA"
    else:
        candle_direction, candle_status = "NEUTRO", "SEM FORÇA DIRECIONAL"

    votes_call = sum(x == "CALL" for x in (macd_direction,rsi_direction,candle_direction))
    votes_put = sum(x == "PUT" for x in (macd_direction,rsi_direction,candle_direction))
    direction = "CALL" if votes_call >= 2 and votes_call > votes_put else "PUT" if votes_put >= 2 and votes_put > votes_call else "NEUTRO"
    atr = (pd.concat([high-low,(high-close.shift()).abs(),(low-close.shift()).abs()],axis=1).max(axis=1).ewm(alpha=1/14,adjust=False,min_periods=14).mean())
    atr_value = float(atr.iloc[-1]) if pd.notna(atr.iloc[-1]) else 0.0
    statuses = {"MACD":macd_status,"RSI":rsi_status,"CANDLE":candle_status}
    reason = ("Entrada autorizada: pelo menos 2 dos 3 sinais concordam." if direction in {"CALL","PUT"} else "Aguardando: são necessárias 2 confirmações na mesma direção.")
    return {"ready":direction in {"CALL","PUT"},"direction":direction,"candidate_direction":direction,"confidence":None,"votes":max(votes_call,votes_put),"required_votes":2,"macd_status":macd_status,"rsi_status":rsi_status,"candle_status":candle_status,"macd_line":float(macd_line.iloc[-1]),"macd_signal":float(macd_signal.iloc[-1]),"rsi":current_rsi,"candle_strength_direction":candle_direction,"candle_strength_label":candle_status,"atr_value":atr_value,"reason":reason,"entry_filter_passed":direction in {"CALL","PUT"},"final_entry_confirmation_passed":direction in {"CALL","PUT"},"entry_filter_reasons":[f"MACD: {macd_status}",f"RSI: {rsi_status}",f"Candle: {candle_status}"],"flow_direction":"NEUTRO","flow_pressure":0.0,"flow_strength":0.0,"signal_mode":"MT5_2_OF_3"}


@api.post("/mt5/bridge/candles")
async def mt5_bridge_candles(payload: MT5BridgeCandlesIn, x_mt5_bridge_token: str | None = Header(default=None)):
    _verify_mt5_bridge_token(x_mt5_bridge_token)
    state = await _mt5_bridge_fresh()
    clean=[]; previous_ts=0
    for candle in payload.candles:
        try:
            item={"time":int(candle["time"]),"open":float(candle["open"]),"high":float(candle["high"]),"low":float(candle["low"]),"close":float(candle["close"]),"tick_volume":int(candle.get("tick_volume",0)),"spread":int(candle.get("spread",0)),"real_volume":int(candle.get("real_volume",0))}
        except (KeyError,TypeError,ValueError,OverflowError):
            continue
        if item["time"]<=previous_ts or min(item["open"],item["high"],item["low"],item["close"])<=0: continue
        if item["high"]<max(item["open"],item["close"],item["low"]) or item["low"]>min(item["open"],item["close"],item["high"]): continue
        previous_ts=item["time"]; clean.append(item)
    if not clean: raise HTTPException(status_code=422,detail="Nenhum candle OHLC válido foi recebido.")
    doc={"_id":f"{payload.symbol}|M1","symbol":payload.symbol,"timeframe":"M1","candles":clean[-150:],"count":len(clean[-150:]),"source":"ActivTrades MT5 Demo","tick_size":float(payload.tick_size or 0.0),"reported_at":payload.reported_at,"updated_at":utc_now()}
    await db.mt5_market_candles.replace_one({"_id":doc["_id"]},doc,upsert=True)
    settings=await db.mt5_bridge_settings.find_one({"_id":"activtrades_demo"}) or {}
    if settings.get("auto_enabled") and payload.symbol in (state.get("symbols") or []):
        try:
            analysis=[{**x,"volume":x.get("tick_volume",x.get("real_volume",0))} for x in doc["candles"]]
            sr=_mt5_three_signal_analysis(analysis)
            direction=str(sr.get("direction") or "").upper()
            indicators=sr
            latest=int(doc["candles"][-1]["time"])
            signal_confirmed=direction in {"CALL","PUT"} and bool(sr.get("ready"))
            exists=await db.mt5_order_commands.find_one({"symbol":payload.symbol,"candle_time":latest},{"_id":1})
            if signal_confirmed and not exists and int(utc_now().timestamp())-latest<=90:
                entry=float(doc["candles"][-1]["close"])
                atr_value=float(indicators.get("atr_value") or 0)
                if not math.isfinite(entry) or not math.isfinite(atr_value) or entry<=0 or atr_value<=0:
                    raise ValueError("Preço/ATR inválido para calcular proteção da ordem.")
                stop_distance=atr_value*1.5
                tp1_distance=atr_value
                tp2_distance=atr_value*2.0
                if direction=="CALL":
                    stop_loss=entry-stop_distance
                    take_profit_1=entry+tp1_distance
                    take_profit_2=entry+tp2_distance
                else:
                    stop_loss=entry+stop_distance
                    take_profit_1=entry-tp1_distance
                    take_profit_2=entry-tp2_distance
                command={"_id":str(uuid.uuid4()),"command_id":str(uuid.uuid4()),"symbol":payload.symbol,"direction":direction,"volume":0.05,"entry_reference":entry,"stop_loss":stop_loss,"take_profit_1":take_profit_1,"take_profit_2":take_profit_2,"candle_time":latest,"confidence":None,"signal_mode":indicators.get("signal_mode"),"flow_direction":indicators.get("flow_direction"),"flow_pressure":indicators.get("flow_pressure"),"created_at":utc_now(),"status":"queued","account_login":6297698,"server":"ActivTradesMarkets-Server"}
                await db.mt5_order_commands.insert_one(command)
        except Exception as exc:
            logger.warning("MT5 auto-signal falhou para %s: %s",payload.symbol,exc)
    return {"ok":True,"symbol":payload.symbol,"count":doc["count"],"source":doc["source"]}


@api.get("/mt5/status")
async def mt5_bridge_status(user=Depends(get_current_user)):
    doc=await db.mt5_bridge_state.find_one({"_id":"activtrades_demo"},{"_id":0}); settings=await db.mt5_bridge_settings.find_one({"_id":"activtrades_demo"}) or {}
    if not doc: return {"connected":False,"status":"not_configured","orders_enabled":True,"auto_enabled":bool(settings.get("auto_enabled"))}
    updated=doc.get("updated_at"); age=max(0,int((utc_now()-(updated.replace(tzinfo=timezone.utc) if updated.tzinfo is None else updated)).total_seconds())) if isinstance(updated,datetime) else 999999
    connected=doc.get("status")=="connected" and age<=90
    return {"connected":connected,"status":"connected" if connected else "stale","broker":"ActivTrades","server":doc.get("server"),"login":doc.get("login"),"account_mode":doc.get("account_mode"),"currency":doc.get("currency"),"balance":doc.get("balance"),"equity":doc.get("equity"),"symbols":doc.get("symbols") or [],"positions":doc.get("positions") or [],"last_update_age_seconds":age,"orders_enabled":True,"auto_enabled":bool(settings.get("auto_enabled"))}


@api.post("/mt5/auto-trading")
async def mt5_auto_trading(payload: MT5AutoToggleIn,user=Depends(get_current_user)):
    if payload.enabled:
        state=await _mt5_bridge_fresh()
        if not state.get("symbols"): raise HTTPException(status_code=409,detail="Adicione ativos ao Market Watch.")
    await db.mt5_bridge_settings.update_one({"_id":"activtrades_demo"},{"$set":{"auto_enabled":bool(payload.enabled),"updated_at":utc_now(),"updated_by":str(user.get("id") or user.get("_id") or "")}},upsert=True)
    return {"ok":True,"auto_enabled":bool(payload.enabled)}


@api.get("/mt5/bridge/commands/next")
async def mt5_bridge_next_command(x_mt5_bridge_token: str | None = Header(default=None)):
    _verify_mt5_bridge_token(x_mt5_bridge_token); await _mt5_bridge_fresh()
    command=await db.mt5_order_commands.find_one_and_update({"status":"queued"},{"$set":{"status":"processing","claimed_at":utc_now()}},{"sort":[("created_at",1)],"return_document":True})
    if not command: return {"command":None}
    for key in ("_id","created_at","claimed_at"): command.pop(key,None)
    return {"command":command}


@api.post("/mt5/bridge/commands/result")
async def mt5_bridge_command_result(payload: MT5OrderResultIn,x_mt5_bridge_token: str | None = Header(default=None)):
    _verify_mt5_bridge_token(x_mt5_bridge_token); await _mt5_bridge_fresh()
    result=payload.model_dump() if hasattr(payload,"model_dump") else payload.dict()
    updated=await db.mt5_order_commands.update_one({"command_id":payload.command_id,"status":"processing"},{"$set":{"status":payload.status,"result":result,"updated_at":utc_now()}})
    if not updated.matched_count: raise HTTPException(status_code=404,detail="Comando não encontrado ou já finalizado.")
    return {"ok":True}


@api.get("/mt5/orders/history")
async def mt5_orders_history(user=Depends(get_current_user)):
    rows=await db.mt5_order_commands.find({},{"_id":0}).sort("created_at",-1).limit(50).to_list(length=50)
    return {"items":rows}


def _mt5_fibonacci_trade_plan(candles: list[dict], direction: str, tick_size: float = 0.0) -> dict:
    side=str(direction or "").upper()
    if side not in {"CALL","PUT"}: return {"ready":False,"reason":"Sem direção CALL/PUT confirmada pela estratégia."}
    rows=candles[-150:]
    if len(rows)<12: return {"ready":False,"reason":"Candles insuficientes para identificar a estrutura."}
    highs=[float(x["high"]) for x in rows]; lows=[float(x["low"]) for x in rows]; pivots=[]
    for i in range(2,len(rows)-2):
        if highs[i]>max(highs[i-2:i]+highs[i+1:i+3]): pivots.append((i,"H",highs[i]))
        if lows[i]<min(lows[i-2:i]+lows[i+1:i+3]): pivots.append((i,"L",lows[i]))
    pivots.sort(key=lambda x:x[0]); setup=None
    for j in range(len(pivots)-2):
        a,b,c=pivots[j:j+3]
        if side=="CALL" and a[1]=="L" and b[1]=="H" and c[1]=="L" and a[2]<b[2] and c[2]>a[2]: setup=(a,b,c)
        elif side=="PUT" and a[1]=="H" and b[1]=="L" and c[1]=="H" and a[2]>b[2] and c[2]<a[2]: setup=(a,b,c)
    if not setup: return {"ready":False,"reason":"Estrutura A-B-C de impulso e pullback ainda não confirmada."}
    a,b,c=setup; impulse=abs(b[2]-a[2])
    if impulse<=0: return {"ready":False,"reason":"Amplitude do impulso inválida."}
    tick=float(tick_size or 0.0)
    if not math.isfinite(tick) or tick<=0:
        sample=str(rows[-1].get("close","")); decimals=len(sample.split(".",1)[1].rstrip("0")) if "." in sample else 0
        tick=10**(-decimals) if decimals else max(abs(float(rows[-1]["close"]))*1e-6,1e-8)
    buffer=tick*2; pullback=c[2]
    stop=pullback-buffer if side=="CALL" else pullback+buffer
    tp1=pullback+impulse*1.272 if side=="CALL" else pullback-impulse*1.272
    tp2=pullback+impulse*1.618 if side=="CALL" else pullback-impulse*1.618
    txt=f"{tick:.10f}".rstrip("0").rstrip("."); digits=min(10,len(txt.split(".",1)[1]) if "." in txt else 0)
    return {"ready":True,"direction":side,"structure":{"A":{"time":int(rows[a[0]]["time"]),"price":a[2]},"B":{"time":int(rows[b[0]]["time"]),"price":b[2]},"C":{"time":int(rows[c[0]]["time"]),"price":c[2]}},"entry_reference":float(rows[-1]["close"]),"stop_loss":round(stop,digits),"take_profit_1":round(tp1,digits),"take_profit_2":round(tp2,digits),"fib_extension_1":1.272,"fib_extension_2":1.618,"stop_buffer_ticks":2,"tick_size":tick,"method":"ABC_CONFIRMED_SWINGS"}


@api.get("/mt5/candles/{symbol}")
async def mt5_bridge_get_candles(symbol: str,user=Depends(get_current_user)):
    doc=await db.mt5_market_candles.find_one({"_id":f"{symbol}|M1"},{"_id":0})
    if not doc: raise HTTPException(status_code=404,detail="Ainda não há candles M1 recebidos para esse ativo.")
    analysis=[{**x,"volume":x.get("tick_volume",x.get("real_volume",0))} for x in (doc.get("candles") or [])]
    try: strategy_result=_mt5_three_signal_analysis(analysis)
    except Exception as exc:
        logger.warning("Falha ao analisar estratégia exclusiva do MT5 para %s: %s",symbol,exc); strategy_result={"ready":False,"direction":"NEUTRO","reason":"Falha na análise técnica.","votes":0,"required_votes":2}
    doc["strategy"]=strategy_result
    settings=await db.mt5_bridge_settings.find_one({"_id":"activtrades_demo"}) or {}; doc["auto_enabled"]=bool(settings.get("auto_enabled"))
    return doc


# ---------------------------------------------------------------------------
# Servir o HTML
# ---------------------------------------------------------------------------

app.include_router(api)



@app.get("/admin", include_in_schema=False)
async def serve_admin_portal():
    html_file = ROOT_DIR / "admin.html"
    if not html_file.is_file():
        raise HTTPException(status_code=404, detail="Portal administrativo não encontrado.")
    return FileResponse(html_file, media_type="text/html")


@app.get("/purple-bank", include_in_schema=False)
async def serve_purple_bank():
    html_file = ROOT_DIR / "PurpleBank_IQOption.html"
    if not html_file.is_file():
        raise HTTPException(status_code=404, detail="Interface Purple Bank não encontrada.")
    return FileResponse(html_file, media_type="text/html")


@app.get("/manifest.json", include_in_schema=False)
async def serve_pwa_manifest():
    file_path = ROOT_DIR / "manifest.json"
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Manifest do aplicativo não encontrado.")
    return FileResponse(file_path, media_type="application/manifest+json", headers={"Cache-Control": "no-cache"})


@app.get("/service-worker.js", include_in_schema=False)
async def serve_pwa_service_worker():
    file_path = ROOT_DIR / "service-worker.js"
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Service worker não encontrado.")
    return FileResponse(file_path, media_type="application/javascript", headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"})


@app.get("/purple-signal-icon.svg", include_in_schema=False)
async def serve_pwa_icon():
    file_path = ROOT_DIR / "purple-signal-icon.svg"
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Ícone do aplicativo não encontrado.")
    return FileResponse(file_path, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/", include_in_schema=False)
async def serve_frontend():
    html_file = ROOT_DIR / "templates" / "index.html"
    if not html_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Interface não encontrada em templates/index.html.",
        )
    return FileResponse(html_file, media_type="text/html")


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
    "member_activity": [IndexModel([("user_id", ASCENDING), ("day", ASCENDING)], unique=True, name="member_daily_unique")],
    "affstore_events": [IndexModel([("event_id", ASCENDING)], unique=True, name="affstore_event_id_unique"), IndexModel([("trader_id", ASCENDING), ("received_at", DESCENDING)], name="affstore_trader_received")],
    "member_support": [IndexModel([("user_id", ASCENDING), ("updated_at", DESCENDING)], name="member_support_updated")],
    "member_auto_requests": [IndexModel([("user_id", ASCENDING), ("created_at", DESCENDING)], name="member_auto_requests_created")],
    "strategy_brain_events": [
        IndexModel([("signal_id", ASCENDING)], unique=True, name="brain_signal_unique"),
        IndexModel([("user_id", ASCENDING), ("pattern_key", ASCENDING)], name="brain_user_pattern"),
    ],
}


async def seed_admin() -> None:
    email = (os.environ.get("ADMIN_EMAIL") or os.environ.get("AdminEmail") or "admin@sinais.com").lower()
    password = os.environ.get("ADMIN_PASSWORD") or os.environ.get("AdminPassoWord") or "admin123"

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


async def _initialize_database_with_retry() -> None:
    """Inicializa índices/admin em segundo plano, sem bloquear a porta HTTP."""
    global MONGO_READY
    retry_delay = 2

    while True:
        try:
            await client.admin.command("ping")
            logger.info("MongoDB respondeu ao ping; iniciando índices e administrador.")

            index_errors = []
            for collection, models in INDEXES.items():
                for model in models:
                    try:
                        await asyncio.wait_for(
                            db[collection].create_indexes([model]),
                            timeout=15,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        index_errors.append(f"{collection}/{model.document.get('name', 'index')}: {exc}")
                        logger.exception(
                            "Falha ao criar índice MongoDB collection=%s index=%s",
                            collection, model.document.get("name", "index"),
                        )

            # Esta rotina é intencionalmente não destrutiva e preserva signals.
            await clear_legacy_signals_once()
            await seed_admin()
            MONGO_READY = True
            logger.info("Inicialização do MongoDB concluída; banco disponível.")
            if index_errors:
                logger.warning(
                    "MongoDB disponível, mas %d índice(s) não foram criados; verifique os logs.",
                    len(index_errors),
                )
            return

        except asyncio.CancelledError:
            raise
        except Exception:
            MONGO_READY = False
            logger.exception(
                "MongoDB ainda indisponível na inicialização; API HTTP continuará ativa. "
                "Nova tentativa em %s segundos.",
                retry_delay,
            )
            await asyncio.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 30)


@app.get("/health", include_in_schema=False)
async def health():
    return {
        "status": "ok" if MONGO_READY else "degraded",
        "mongo_ready": MONGO_READY,
    }


@app.on_event("startup")
async def startup() -> None:
    global _DB_INIT_TASK
    logger.info("Iniciando Purple Signal; inicialização do MongoDB será executada em segundo plano.")
    _DB_INIT_TASK = asyncio.create_task(
        _initialize_database_with_retry(),
        name="purple-signal-mongodb-initialization",
    )


@app.on_event("shutdown")
async def shutdown() -> None:
    global _DB_INIT_TASK
    if _DB_INIT_TASK is not None and not _DB_INIT_TASK.done():
        _DB_INIT_TASK.cancel()
        with suppress(asyncio.CancelledError):
            await _DB_INIT_TASK
    _DB_INIT_TASK = None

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