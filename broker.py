"""
Camada de corretoras: IQ Option e Polarium Broker.
Cada sessão real roda num processo separado (broker_worker) para não travar o servidor.
Modo simulado: mercado sintético persistente por ativo/timeframe.
"""
from __future__ import annotations
import asyncio
import contextlib
import heapq
import itertools
import logging
import multiprocessing as mp
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional, Callable, Awaitable
import numpy as np
from broker_worker import worker_main
logger = logging.getLogger(__name__)


class OrderSubmissionUnknown(TimeoutError):
    """Timeout após envio: a corretora pode ter aceitado a ordem sem resposta."""


class PriorityLock:
    """Exclusão mútua com prioridade: BUY > consultas auxiliares > candles.

    Uma operação já enviada ao worker nunca é interrompida. A prioridade vale
    para a próxima operação do Pipe, evitando corromper a sequência request/response.
    """
    def __init__(self) -> None:
        self._condition = asyncio.Condition()
        self._waiters: list[tuple[int, int, asyncio.Future]] = []
        self._sequence = itertools.count()
        self._locked = False

    @contextlib.asynccontextmanager
    async def hold(self, priority: int = 10):
        loop = asyncio.get_running_loop()
        waiter = loop.create_future()
        ticket = (int(priority), next(self._sequence), waiter)
        queued_at = time.monotonic()
        async with self._condition:
            heapq.heappush(self._waiters, ticket)
            try:
                while True:
                    while self._waiters and self._waiters[0][2].done():
                        heapq.heappop(self._waiters)
                    if not self._locked and self._waiters and self._waiters[0][2] is waiter:
                        heapq.heappop(self._waiters)
                        self._locked = True
                        break
                    await self._condition.wait()
            except BaseException:
                waiter.cancel()
                self._condition.notify_all()
                raise
        try:
            waited = time.monotonic() - queued_at
            if waited >= 0.10:
                logger.warning("Fila prioritária da corretora: prioridade=%d espera=%.3fs", priority, waited)
            yield
        finally:
            async with self._condition:
                self._locked = False
                self._condition.notify_all()




_CTX = mp.get_context("spawn")
DEFAULT_ASSETS = [
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD",
    "EURJPY", "EURGBP", "GBPJPY", "EURCHF", "AUDJPY", "AUDCAD", "CADJPY",
    "EURUSD-OTC", "GBPUSD-OTC", "USDJPY-OTC", "AUDCAD-OTC", "EURJPY-OTC",
]
# Mantido como constante legada para compatibilidade; a descoberta não limita a lista.
MAX_REAL_ASSETS = None
TIMEFRAME_SECONDS = {"M1": 60}  # Estratégia e candles operacionais exclusivamente M1
SIM_PAYOUT = 0.85
@dataclass
class BrokerSession:
    broker: str
    email: str
    account_type: str = "demo"
    connected: bool = False
    simulated: bool = True
    balance: float = 10000.0
    currency: str = "USD"
    message: str = ""
    assets: list[str] = field(default_factory=list)
    asset_modes: dict[str, list[str]] = field(default_factory=dict)
    market_assets: dict[str, list[str]] = field(default_factory=lambda: {"open": [], "otc": []})
    proc: Optional[object] = field(default=None, repr=False)
    conn: Optional[object] = field(default=None, repr=False)
    lock: PriorityLock = field(default_factory=PriorityLock, repr=False)
    last_candle_diagnostics: dict = field(default_factory=dict, repr=False)
async def _recv(conn, timeout: float):
    loop = asyncio.get_running_loop()
    ready = await loop.run_in_executor(None, conn.poll, timeout)
    if not ready:
        raise TimeoutError("Corretora não respondeu a tempo")
    return conn.recv()
async def _call(
    session: BrokerSession,
    cmd: dict,
    timeout: float = 45.0,
    on_partial: Optional[Callable[[dict], Awaitable[None]]] = None,
) -> dict:
    """Executa um comando; consome mensagens parciais até a resposta final."""
    operation = str(cmd.get("op") or "desconhecida")
    # BUY tem prioridade máxima; candles são trabalho de fundo; checagens e
    # saldo ficam no meio para não impedir liquidação/monitoramento da sessão.
    priority = 0 if operation == "buy" else 20 if operation == "candles_many" else 5
    async with session.lock.hold(priority=priority):
        if session.conn is None or session.proc is None or not session.proc.is_alive():
            session.connected = False
            raise ConnectionError("Conexão com a corretora perdida; reconecte a sessão.")
        try:
            session.conn.send(cmd)
        except (EOFError, OSError, BrokenPipeError) as exc:
            logger.exception("Falha ao transmitir comando %s pelo canal da corretora", operation)
            _kill(session)
            session.message = "Canal com a corretora encerrado. Reconecte."
            if operation == "buy":
                raise OrderSubmissionUnknown(
                    "ENVIO_INDETERMINADO: o canal caiu durante a transmissão da ordem; "
                    "confira o histórico da corretora antes de tentar novamente."
                ) from exc
            raise ConnectionError(f"Falha no canal ao enviar {operation}: {exc}") from exc

        deadline = asyncio.get_running_loop().time() + timeout
        try:
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise TimeoutError("Corretora não respondeu a tempo")
                response = await _recv(session.conn, remaining)
                if not isinstance(response, dict):
                    raise ConnectionError(f"Resposta inválida da corretora no comando {operation}.")
                if response.get("partial"):
                    if on_partial is not None:
                        try:
                            await on_partial(response)
                        except Exception:  # noqa: BLE001
                            # Não abandona mensagens do worker: isso deixaria
                            # respostas antigas no Pipe e dessincronizaria comandos.
                            logger.exception("Falha ao processar candle parcial do ativo %s", response.get("asset"))
                    continue
                if not response.get("ok", False):
                    logger.error(
                        "Corretora recusou comando=%s erro=%s trace=%s",
                        operation, str(response.get("error") or "sem detalhe")[:300],
                        str(response.get("trace") or "")[-700:],
                    )
                return response
        except TimeoutError as exc:
            logger.exception("Timeout aguardando resposta do comando %s (%.1fs)", operation, timeout)
            _kill(session)
            session.message = "A corretora parou de responder. Reconecte."
            if operation == "buy":
                raise OrderSubmissionUnknown(
                    "ENVIO_INDETERMINADO: a ordem foi transmitida, mas não houve confirmação. "
                    "Confira o histórico da corretora antes de qualquer nova tentativa."
                ) from exc
            raise
        except (EOFError, OSError, BrokenPipeError, ConnectionError) as exc:
            logger.exception("Canal/worker falhou durante comando %s", operation)
            _kill(session)
            session.message = "Conexão com a corretora perdida. Reconecte."
            if operation == "buy":
                raise OrderSubmissionUnknown(
                    "ENVIO_INDETERMINADO: o worker perdeu a comunicação durante o envio. "
                    "Confira o histórico da corretora antes de tentar novamente."
                ) from exc
            raise ConnectionError(f"Worker da corretora falhou durante {operation}: {exc}") from exc
def _kill(session: BrokerSession) -> None:
    if session.proc is not None:
        try:
            session.proc.terminate()
            session.proc.join(2)
            if session.proc.is_alive():
                session.proc.kill()
        except Exception:  # noqa: BLE001
            pass
    session.proc = None
    session.conn = None
    session.connected = False
def _broker_name(broker: str) -> str:
    return "Polarium Broker" if broker == "polarium" else "IQ Option"
def market_type_for_asset(asset: str) -> str:
    """Tipo operacional binário: OTC ou mercado regular (inclui cripto binária)."""
    return "otc" if "OTC" in str(asset).upper() else "open"


def is_crypto_asset(asset: str) -> bool:
    """Identifica pares cripto pelo símbolo, sem depender de uma lista fixa."""
    name = str(asset).upper().replace("-OTC", "").replace("_", "").replace("/", "").replace("-", "")
    bases = ("BTC", "ETH", "LTC", "XRP", "BCH", "ETC", "DASH", "EOS", "ADA",
             "SOL", "DOGE", "DOT", "LINK", "TRX", "XLM", "NEO", "ZEC", "BNB")
    return any(name.startswith(base) for base in bases)


def split_assets_by_market(assets: list[str]) -> dict[str, list[str]]:
    """Separa os ativos em categorias exclusivas, sem duplicar criptomoedas."""
    grouped = {"open": [], "otc": [], "crypto": []}
    for asset in sorted(set(str(a).strip() for a in assets if str(a).strip())):
        if "OTC" in asset.upper():
            grouped["otc"].append(asset)
        elif is_crypto_asset(asset):
            grouped["crypto"].append(asset)
        else:
            grouped["open"].append(asset)
    return grouped


async def connect_broker(broker: str, email: str, password: str, account_type: str, simulate: bool = False) -> BrokerSession:
    session = BrokerSession(broker=broker, email=email, account_type=account_type)
    if simulate:
        session.assets = list(DEFAULT_ASSETS)
        session.asset_modes = {asset: ["binary"] for asset in session.assets}
        session.market_assets = split_assets_by_market(session.assets)
        session.connected = True
        session.message = "Modo simulado escolhido pelo usuário (mercado aberto + OTC sintéticos)"
        return session
    parent, child = _CTX.Pipe()
    proc = _CTX.Process(target=worker_main, args=(child, broker, email, password, account_type), daemon=True)
    proc.start()
    session.proc, session.conn = proc, parent
    try:
        res = await _recv(parent, 90.0)
    except TimeoutError:
        _kill(session)
        res = {"ok": False, "error": "Timeout na conexão com a corretora"}
    if res.get("ok"):
        session.connected = True
        session.simulated = False
        session.balance = res["balance"]
        session.currency = res["currency"]
        # Usa somente ativos confirmados pela API da corretora; sem fallback misto.
        supplied_groups = res.get("assets_by_market") or {}
        if supplied_groups:
            grouped = split_assets_by_market(
                list(supplied_groups.get("open") or []) +
                list(supplied_groups.get("otc") or []) +
                list(supplied_groups.get("crypto") or [])
            )
        else:
            grouped = split_assets_by_market(list(res.get("assets") or []))

        # A lista é a união dos ativos; asset_modes preserva a modalidade de cada um.
        session.market_assets = grouped
        session.assets = list(dict.fromkeys(
            session.market_assets["open"] + session.market_assets["otc"] +
            session.market_assets["crypto"]
        ))
        supplied_modes = res.get("asset_modes") or {}
        session.asset_modes = {
            str(asset): sorted(set(str(mode).lower() for mode in modes if str(mode).lower() in {"binary", "turbo"}))
            for asset, modes in supplied_modes.items()
            if isinstance(modes, (list, tuple))
        }
        # Não inventa modalidade quando o catálogo não a confirmou.
        # Um ativo só entra no scanner se Binary e/ou Turbo vier explicitamente
        # no retorno da IQ Option; isso evita classificar tudo como Binary.
        session.assets = [
            asset for asset in session.assets
            if session.asset_modes.get(asset)
        ]
        session.market_assets = split_assets_by_market(session.assets)
        binary_count = sum("binary" in modes for modes in session.asset_modes.values())
        turbo_count = sum("turbo" in modes for modes in session.asset_modes.values())
        logger.info(
            "Ativos confirmados de %s: total=%d, binary=%d, turbo=%d, mercado_aberto=%d, otc=%d, cripto=%d",
            _broker_name(broker), len(session.assets), binary_count, turbo_count,
            len(session.market_assets["open"]), len(session.market_assets["otc"]),
            len(session.market_assets["crypto"])
        )
        if not session.assets:
            session.message = (
                f"Conectado à {_broker_name(broker)}, mas a API não confirmou ativos. "
                "Scanner bloqueado para evitar usar uma lista fictícia."
            )
        else:
            session.message = f"Conectado à {_broker_name(broker)} ({account_type.upper()})"
        return session
    _kill(session)
    msg = str(res.get("error", ""))
    if "invalid_credentials" in msg or "wrong credentials" in msg:
        raise PermissionError("Login ou senha da corretora incorretos")
    if "2fa" in msg.lower() or "two_factor" in msg or "verify" in msg.lower():
        raise PermissionError("Sua conta usa verificação em 2 etapas — desative-a na corretora para conectar")
    logger.warning("Falha conectando %s: %s", broker, msg[:300])
    raise ConnectionError(f"Não foi possível conectar à {_broker_name(broker)}: {msg[:160] or 'erro desconhecido'}")
def disconnect_broker(session: BrokerSession) -> None:
    if session.conn is not None:
        try:
            session.conn.send({"op": "close"})
        except Exception:  # noqa: BLE001
            pass
    _kill(session)
    session.connected = False
# ------------------ Mercado simulado ------------------
_SIM_STATE: dict[str, dict] = {}
def _new_candle(rng: random.Random, ts: int, price: float, tf: int, phase: float) -> dict:
    drift = np.sin(ts / (tf * 40) + phase) * 0.0006
    vol = 0.0012 + rng.random() * 0.0008
    close_p = price + rng.gauss(drift, vol)
    return {
        "ts": ts, "open": price,
        "high": max(price, close_p) + abs(rng.gauss(0, vol / 2)),
        "low": min(price, close_p) - abs(rng.gauss(0, vol / 2)),
        "close": close_p, "volume": rng.randint(100, 5000),
    }
def _simulate_candles(asset: str, timeframe: str, count: int) -> list[dict]:
    tf = TIMEFRAME_SECONDS.get(timeframe, 60)
    key = f"{asset}:{timeframe}"
    now_bucket = int(time.time()) // tf * tf
    st = _SIM_STATE.get(key)
    if st is None:
        rng = random.Random(f"{asset}{timeframe}")
        price = 0.8 + rng.random() * 1.2
        phase = rng.random() * 6.28
        candles = []
        for i in range(count, 0, -1):
            c = _new_candle(rng, now_bucket - i * tf, price, tf, phase)
            candles.append(c)
            price = c["close"]
        candles.append(_new_candle(rng, now_bucket, price, tf, phase))
        st = _SIM_STATE[key] = {"rng": rng, "phase": phase, "candles": candles}
    rng, candles = st["rng"], st["candles"]
    while candles[-1]["ts"] < now_bucket:
        candles.append(_new_candle(rng, candles[-1]["ts"] + tf, candles[-1]["close"], tf, st["phase"]))
    cur = candles[-1]
    cur["close"] += rng.gauss(0, 0.0003)
    cur["high"] = max(cur["high"], cur["close"])
    cur["low"] = min(cur["low"], cur["close"])
    del candles[:-max(count, 150)]
    return [dict(c) for c in candles[-count:]]
# ------------------ API usada pelo servidor ------------------
async def get_candles_many(
    session: BrokerSession,
    assets: list[str],
    timeframe: str,
    count: int = 120,
    on_asset: Optional[Callable[[str, list[dict]], Awaitable[None]]] = None,
) -> dict:
    """Busca candles em comandos unitários para liberar o canal entre ativos.

    Um lote grande mantinha o Pipe ocupado durante toda a varredura. Ao enviar
    um ativo por comando, o lock é liberado entre consultas e uma ordem BUY
    aguardando o canal pode ser processada antes do próximo ativo.
    """
    if str(timeframe).upper() != "M1":
        raise ValueError("Purple Signal opera exclusivamente em M1 (expiração de 1 minuto).")
    timeframe = "M1"

    result: dict[str, list[dict]] = {}
    diagnostics = {
        "requested": len(assets), "ok": 0, "empty": 0,
        "error": 0, "not_active": 0, "details": [],
    }
    started = time.monotonic()

    for asset in assets:
        if session.simulated:
            candles = _simulate_candles(asset, timeframe, count)
            result[asset] = candles
            diagnostics["ok"] += 1
            if on_asset is not None:
                await on_asset(asset, candles)
            continue

        async def receive_partial(message: dict) -> None:
            returned_asset = str(message.get("asset") or asset)
            candles = message.get("candles") or []
            status = str(message.get("candle_status") or ("ok" if candles else "empty"))
            if status not in {"ok", "empty", "error", "not_active"}:
                status = "error"
            result[returned_asset] = candles
            diagnostics[status] += 1
            if status != "ok":
                detail = {
                    "asset": returned_asset, "status": status,
                    "count": int(message.get("candle_count") or len(candles)),
                    "error": str(message.get("candle_error") or "")[:400],
                }
                diagnostics["details"].append(detail)
                logger.warning(
                    "Diagnóstico de candles broker=%s ativo=%s status=%s quantidade=%d motivo=%s",
                    session.broker, returned_asset, status, detail["count"], detail["error"] or "-"
                )
            else:
                logger.debug(
                    "Candles recebidos broker=%s ativo=%s quantidade=%d",
                    session.broker, returned_asset, len(candles)
                )
            if on_asset is not None:
                await on_asset(returned_asset, candles)

        response = await _call(
            session,
            {"op": "candles_many", "assets": [asset],
             "tf": TIMEFRAME_SECONDS[timeframe], "count": count},
            timeout=30.0,
            on_partial=receive_partial,
        )
        # Cede o loop ao servidor entre ativos. Isso permite que uma ordem
        # recém-aprovada entre na fila do lock antes da próxima consulta de candle.
        # O lock asyncio preserva a ordem de espera: a varredura não deve
        # reconquistar o canal repetidamente antes de uma ordem já enfileirada.
        await asyncio.sleep(0)
        if not response.get("ok"):
            reason = str(response.get("error") or "Falha ao consultar candles.")
            diagnostics["error"] += 1
            diagnostics["details"].append({
                "asset": asset, "status": "error", "count": 0, "error": reason[:400],
            })
            logger.warning(
                "Consulta unitária de candles falhou broker=%s ativo=%s motivo=%s",
                session.broker, asset, reason[:300],
            )
            continue

        # Compatibilidade com workers que retornam dados somente na resposta final.
        for returned_asset, candles in (response.get("data") or {}).items():
            if returned_asset not in result:
                result[returned_asset] = candles or []
                diagnostics["ok" if candles else "empty"] += 1
                if on_asset is not None:
                    await on_asset(returned_asset, candles or [])

    diagnostics["received"] = sum(1 for asset in assets if asset in result)
    diagnostics["duration_seconds"] = round(time.monotonic() - started, 2)
    session.last_candle_diagnostics = diagnostics
    logger.info(
        "Resumo candles broker=%s tf=%s solicitados=%d recebidos=%d com_candles=%d "
        "vazios=%d erros=%d nao_confirmados=%d duracao=%.2fs; canal liberado entre ativos",
        session.broker, timeframe, diagnostics["requested"], diagnostics["received"],
        diagnostics["ok"], diagnostics["empty"], diagnostics["error"],
        diagnostics["not_active"], diagnostics["duration_seconds"]
    )
    return result


async def refresh_market_assets(session: BrokerSession) -> dict:
    """Consulta novamente os ativos disponíveis na corretora sem reiniciar a sessão."""
    if not session.connected:
        raise ConnectionError("Corretora desconectada. Conecte antes de atualizar o mercado.")
    if session.simulated:
        grouped = split_assets_by_market(session.assets)
    else:
        response = await _call(session, {"op": "refresh_assets"}, timeout=45.0)
        if not response.get("ok"):
            raise RuntimeError(str(response.get("error") or "A corretora não confirmou a lista de ativos."))
        grouped = split_assets_by_market(list(response.get("assets") or []))
        supplied_modes = response.get("asset_modes") or {}
        session.asset_modes = {
            str(asset): sorted(set(str(mode).lower() for mode in modes if str(mode).lower() in {"binary", "turbo"}))
            for asset, modes in supplied_modes.items()
            if isinstance(modes, (list, tuple))
        }
        # Atualização usa exatamente as modalidades devolvidas pela API.
        # Não aplica fallback Binary em ativos sem confirmação do catálogo.
        refreshed_assets = list(dict.fromkeys(
            grouped["open"] + grouped["otc"] + grouped["crypto"]
        ))
        session.assets = [
            asset for asset in refreshed_assets
            if session.asset_modes.get(asset)
        ]
        session.market_assets = split_assets_by_market(session.assets)
        binary_count = sum("binary" in modes for modes in session.asset_modes.values())
        turbo_count = sum("turbo" in modes for modes in session.asset_modes.values())
        logger.info(
            "Mercado atualizado broker=%s total=%d binary=%d turbo=%d",
            session.broker, len(session.assets), binary_count, turbo_count,
        )
        grouped = session.market_assets
    if session.simulated:
        session.assets = list(dict.fromkeys(
            grouped["open"] + grouped["otc"] + grouped["crypto"]
        ))
        session.market_assets = grouped
    return {
        "total": len(session.assets),
        "open": len(session.market_assets["open"]),
        "otc": len(session.market_assets["otc"]),
        "crypto": len(session.market_assets["crypto"]),
        "assets": list(session.assets),
        "asset_modes": {key: list(value) for key, value in session.asset_modes.items()},
        "assets_by_market": {key: list(value) for key, value in session.market_assets.items()},
        "simulated": session.simulated,
    }


async def get_candles(session: BrokerSession, asset: str, timeframe: str, count: int = 120) -> list[dict]:
    return (await get_candles_many(session, [asset], timeframe, count)).get(asset, [])
async def place_trade(
    session: BrokerSession, asset: str, direction: str, amount: float,
    timeframe: str, option_type: str = "binary",
) -> str:
    """Valida e envia somente Binary/Turbo sem repetir em caso ambíguo."""
    if not session.connected:
        raise ConnectionError("Sessão da corretora não está conectada. Reconecte antes de enviar.")
    if asset not in session.assets:
        raise ValueError(f"Ativo {asset} não foi confirmado na lista atual da corretora.")
    option_type = str(option_type or "binary").strip().lower()
    if option_type not in {"binary", "turbo"}:
        raise ValueError(f"Modalidade não suportada: {option_type!r}.")
    if option_type not in session.asset_modes.get(asset, ["binary"]):
        raise ValueError(f"Ativo {asset} não está confirmado na modalidade {option_type.upper()}.")
    if option_type == "turbo" and session.broker != "iqoption":
        raise ValueError(f"A modalidade {option_type.upper()} está habilitada somente para IQ Option.")
    action = str(direction or "").strip().upper()
    action_map = {"CALL": "call", "PUT": "put", "UP": "call", "DOWN": "put"}
    if action not in action_map:
        raise ValueError(f"Direção inválida para a corretora: {direction!r}. Esperado CALL ou PUT.")
    try:
        amount = float(amount)
    except (TypeError, ValueError) as exc:
        raise ValueError("Valor da ordem inválido.") from exc
    if not np.isfinite(amount) or amount < 1 or amount > 10000:
        raise ValueError(f"Valor da ordem fora do limite aceito: {amount!r}.")
    if timeframe not in TIMEFRAME_SECONDS:
        raise ValueError(f"Expiração/timeframe não suportado: {timeframe!r}.")
    if option_type == "turbo" and timeframe != "M1":
        raise ValueError("Turbo exige expiração M1 nesta integração.")
    if (
        option_type == "binary" and timeframe == "M1"
        and str(session.broker).lower() == "iqoption" and not session.simulated
    ):
        raise ValueError("Na IQ Option, a expiração M1 deve ser enviada como Turbo; Binary exige M5 ou M15.")
    # Polarium aceita Binary M1; o modo simulado não herda a restrição da IQ Option.
    if session.simulated:
        if option_type != "binary":
            raise ValueError(f"A modalidade {option_type.upper()} não está disponível no modo simulado.")
        # No modo simulado o saldo local é a fonte de verdade.
        if amount > float(session.balance or 0):
            raise ValueError("Saldo simulado insuficiente.")
        session.balance = round(session.balance - amount, 2)
        return f"SIM-{uuid.uuid4().hex[:10]}"

    # Em conta real/demo conectada, não bloqueie a ordem usando session.balance:
    # esse valor é apenas um snapshot da conexão e pode estar desatualizado.
    # A própria corretora valida o saldo no client.buy() e devolve a recusa real.
    logger.info(
        "Saldo local (informativo) antes do envio: %.2f %s; validação final será da corretora.",
        float(session.balance or 0), session.currency,
    )

    minutes = TIMEFRAME_SECONDS[timeframe] // 60
    logger.info(
        "Enviando ordem à corretora broker=%s conta=%s ativo=%s direcao=%s valor=%.2f expiração=%sm",
        session.broker, session.account_type, asset, action_map[action], amount, minutes,
    )
    try:
        res = await _call(session, {
            "op": "buy", "asset": asset, "action": action_map[action],
            "amount": amount, "minutes": minutes, "option_type": option_type,
        }, timeout=30.0)
    except TimeoutError as exc:
        # Nunca tratar timeout de envio como rejeição: a corretora pode ter aceitado.
        raise OrderSubmissionUnknown(
            "ENVIO_INDETERMINADO: a ordem foi transmitida, mas a corretora não confirmou a resposta. "
            "Confira o histórico da corretora antes de qualquer nova tentativa."
        ) from exc
    if not res.get("ok"):
        reason = str(res.get("error") or "A corretora recusou a ordem sem informar o motivo.")
        if res.get("unknown"):
            raise OrderSubmissionUnknown(
                f"ENVIO_INDETERMINADO: {reason} Confira o histórico da corretora antes de tentar novamente."
            )
        raise ValueError(f"RECUSA_DA_CORRETORA: {reason}")
    order_id = res.get("order_id")
    if order_id in (None, "", False):
        raise OrderSubmissionUnknown(
            "ENVIO_INDETERMINADO: a corretora respondeu sem identificador da ordem; "
            "confira o histórico antes de tentar novamente."
        )
    logger.info("Ordem confirmada pela corretora broker=%s ativo=%s order_id=%s", session.broker, asset, order_id)
    return str(order_id)
async def check_trade(
    session: BrokerSession, order_id: str, option_type: str = "binary",
    expected_amount: float = 0.0,
) -> dict:
    if session.simulated or str(order_id).startswith("SIM-"):
        return {"ok": True, "done": False}
    try:
        res = await _call(session, {
            "op": "check", "order_id": int(order_id),
            "option_type": str(option_type or "binary").lower(),
            "expected_amount": float(expected_amount or 0),
        }, timeout=15.0)
    except Exception as exc:  # preserva a causa para a rotina de reconciliação
        logger.exception(
            "Falha ao consultar liquidação broker=%s order_id=%s",
            session.broker, order_id,
        )
        return {
            "ok": False, "done": False,
            "error": f"{type(exc).__name__}: {exc}"[:300],
            "error_type": type(exc).__name__,
        }
    if not isinstance(res, dict):
        return {"ok": False, "done": False, "error": "Resposta inválida da corretora."}
    if not res.get("ok"):
        return {
            **res, "done": False,
            "error": str(res.get("error") or "Falha sem detalhe na consulta da corretora.")[:300],
        }
    return res
async def refresh_balance(session: BrokerSession) -> None:
    if session.simulated:
        return
    res = await _call(session, {"op": "balance"}, timeout=10.0)
    if res.get("ok"):
        session.balance = res["balance"]
