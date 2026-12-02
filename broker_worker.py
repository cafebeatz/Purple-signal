"""Processo isolado por sessão de corretora (a lib iqoptionapi usa busy-wait e estado global)."""
from __future__ import annotations

import logging
import time
import traceback

# Os registros aparecem nos logs do serviço (por exemplo, no Render).
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [broker_worker] %(message)s",
    force=True,
)
logger = logging.getLogger("broker_worker")


def _log_stage(message: str, started: float | None = None) -> None:
    if started is None:
        logger.info("%s", message)
    else:
        logger.info("%s (%.2fs)", message, time.monotonic() - started)


HOSTS = {
    "iqoption": {"ws": "wss://iqoption.com/echo/websocket", "https": "https://iqoption.com/api",
                 "auth": "auth.iqoption.com", "event": "event.iqoption.com"},
    "polarium": {"ws": "wss://ws.trade.polariumbroker.com/echo/websocket", "https": "https://trade.polariumbroker.com/api",
                 "auth": "auth.trade.polariumbroker.com", "event": "event.trade.polariumbroker.com"},
}


def _patch_hosts(broker: str) -> None:
    if broker == "iqoption":
        return
    import iqoptionapi.api as api_mod
    import iqoptionapi.stable_api as stable_mod
    h = HOSTS[broker]
    base = api_mod.IQOptionAPI

    class PatchedAPI(base):
        def __init__(self, host, username, password, proxies=None):
            super().__init__(host, username, password, proxies)
            self.wss_url = h["ws"]
            self.https_url = h["https"]

        def send_http_request_v2(self, url, method, data=None, params=None, headers=None):
            url = url.replace("auth.iqoption.com", h["auth"]).replace("event.iqoption.com", h["event"])
            return super().send_http_request_v2(url, method, data=data, params=params, headers=headers)

    stable_mod.IQOptionAPI = PatchedAPI


def _open_assets(client, broker: str = "iqoption") -> tuple[list[str], dict[str, list[str]]]:
    """Descobre ativos confirmados em Binary e Digital, conforme a versão estável."""
    modes: dict[str, set[str]] = {}
    rejected = 0
    data = client.get_all_init_v2() or {}
    # A IQ Option separa os ativos por modalidade dentro do payload init_v2.
    # Não inferimos Turbo a partir de Binary: lemos cada catálogo próprio.
    def collect_catalog(mode_name: str) -> int:
        nonlocal rejected
        section = data.get(mode_name) or {}
        actives = section.get("actives") or {}
        if isinstance(actives, list):
            iterable = enumerate(actives)
        elif isinstance(actives, dict):
            iterable = actives.items()
        else:
            logger.warning("Catálogo %s em formato inesperado: %s", mode_name, type(actives).__name__)
            return 0

        added = 0
        for _, active in iterable:
            if not isinstance(active, dict):
                rejected += 1
                continue
            # Algumas versões omitem enabled; nesse caso, a presença no catálogo
            # ativo é válida, mas suspended/disabled explícitos são respeitados.
            if active.get("enabled") is False or active.get("is_enabled") is False:
                continue
            if active.get("is_suspended") is True or active.get("suspended") is True:
                continue
            raw_name = str(active.get("name") or active.get("underlying") or "").strip()
            candidate = raw_name.split(".", 1)[-1].strip()
            if not candidate:
                rejected += 1
                continue
            modes.setdefault(candidate, set()).add(mode_name)
            added += 1
        return added

    binary_count = collect_catalog("binary")
    turbo_count = collect_catalog("turbo")

    digital_count = 0
    digital_open_now = 0
    if broker == "iqoption":
        try:
            payload = client.get_digital_underlying_list_data()
            if not isinstance(payload, dict):
                logger.warning("IQ Option não retornou a lista Digital (payload vazio ou inválido).")
                payload = {}
            underlying_items = payload.get("underlying") or []
            if not isinstance(underlying_items, (list, tuple)):
                logger.warning("Formato inesperado na lista Digital: underlying não é uma lista.")
                underlying_items = []

            now = time.time()
            for item in underlying_items:
                if not isinstance(item, dict):
                    rejected += 1
                    continue

                # A API pode fornecer o ticker em underlying ou name, conforme a versão.
                candidate = str(item.get("underlying") or item.get("name") or "").strip()
                if not candidate:
                    rejected += 1
                    continue
                if item.get("is_enabled") is False or item.get("enabled") is False:
                    continue
                if item.get("is_suspended") is True:
                    continue

                # A lista Digital confirma a modalidade. A agenda só indica se
                # está aberta agora; não deve apagar o ativo da descoberta.
                schedule = item.get("schedule") or []
                if isinstance(schedule, dict):
                    schedule = list(schedule.values())
                is_open_now = False
                for window in schedule if isinstance(schedule, (list, tuple)) else []:
                    if not isinstance(window, dict):
                        continue
                    try:
                        opened = float(window.get("open") or 0)
                        closed = float(window.get("close") or 0)
                        # Algumas respostas/versões podem entregar milissegundos.
                        if opened > 10_000_000_000:
                            opened /= 1000.0
                        if closed > 10_000_000_000:
                            closed /= 1000.0
                        if opened <= now < closed:
                            is_open_now = True
                            break
                    except (TypeError, ValueError, AttributeError):
                        continue

                modes.setdefault(candidate, set()).add("digital")
                digital_count += 1
                if is_open_now:
                    digital_open_now += 1
        except Exception:
            logger.exception("Falha ao consultar a lista de ativos Digital da IQ Option.")

    asset_modes = {name: sorted(values) for name, values in sorted(modes.items())}
    result = sorted(asset_modes)
    open_count = sum("OTC" not in name.upper() for name in result)
    otc_count = len(result) - open_count
    logger.info(
        "Ativos confirmados: total=%d, binary=%d, turbo=%d, digital_listados=%d, "
        "digital_abertos_agora=%d, mercado_aberto=%d, otc=%d, entradas_rejeitadas=%d",
        len(result), binary_count, turbo_count, digital_count, digital_open_now,
        open_count, otc_count, rejected,
    )
    return result, asset_modes

def _asset_groups(assets: list[str]) -> dict[str, list[str]]:
    """Categorias exclusivas: OTC, cripto e demais ativos de mercado aberto."""
    crypto_bases = (
        "BTC", "ETH", "LTC", "XRP", "BCH", "ETC", "DASH", "EOS",
        "ADA", "SOL", "DOGE", "DOT", "LINK", "TRX", "XLM", "NEO",
        "ZEC", "BNB",
    )
    groups = {"open": [], "otc": [], "crypto": []}
    for asset in sorted(set(str(a).strip() for a in assets if str(a).strip())):
        if "OTC" in asset.upper():
            groups["otc"].append(asset)
        else:
            normalized = asset.upper().replace("_", "").replace("/", "").replace("-", "")
            if normalized.startswith(crypto_bases):
                groups["crypto"].append(asset)
            else:
                groups["open"].append(asset)
    return groups


def _candles(client, asset: str, tf: int, count: int):
    raw = client.get_candles(asset, tf, count, time.time())
    if not raw:
        return None
    candles = [{"ts": int(c["from"]), "open": float(c["open"]), "high": float(c["max"]),
                "low": float(c["min"]), "close": float(c["close"]), "volume": float(c.get("volume") or 0)}
               for c in raw]
    # A API pode devolver a série fora de ordem; o servidor precisa identificar
    # corretamente a vela mais recente (inclusive a que ainda está em formação).
    by_timestamp = {c["ts"]: c for c in candles if c["ts"] > 0}
    return [by_timestamp[ts] for ts in sorted(by_timestamp)]


def worker_main(conn, broker: str, email: str, password: str, account_type: str) -> None:
    stage = "inicialização"
    try:
        _log_stage(f"Worker iniciado; corretora={broker}; conta={account_type}")

        stage = "preparação dos hosts"
        started = time.monotonic()
        _patch_hosts(broker)
        _log_stage("Preparação dos hosts concluída", started)

        stage = "importação da biblioteca IQ Option"
        started = time.monotonic()
        from iqoptionapi.stable_api import IQ_Option
        _log_stage("Biblioteca IQ Option importada", started)

        stage = "criação do cliente"
        started = time.monotonic()
        client = IQ_Option(email, password)
        _log_stage("Cliente IQ Option criado", started)

        stage = "login / client.connect()"
        started = time.monotonic()
        logger.info("Iniciando client.connect()")
        ok, reason = client.connect()
        _log_stage(f"client.connect() terminou; ok={ok}", started)
        if not ok:
            logger.error("Login recusado/falhou: %s", reason)
            conn.send({"ok": False, "error": str(reason)})
            return

        stage = "seleção da conta"
        started = time.monotonic()
        balance_mode = "PRACTICE" if account_type == "demo" else "REAL"
        logger.info("Iniciando change_balance(%s)", balance_mode)
        client.change_balance(balance_mode)
        _log_stage("Troca de conta concluída", started)

        stage = "consulta do saldo"
        started = time.monotonic()
        balance = float(client.get_balance())
        _log_stage("Consulta do saldo concluída", started)

        stage = "consulta da moeda"
        started = time.monotonic()
        currency = str(client.get_currency() or "USD")
        _log_stage("Consulta da moeda concluída", started)

        info = {"balance": balance, "currency": currency}

        stage = "carregamento dos ativos"
        started = time.monotonic()
        active_asset_names = []
        active_asset_modes = {}
        try:
            logger.info("Iniciando carregamento dos catálogos Binary + Turbo + Digital")
            info["assets"], active_asset_modes = _open_assets(client, broker)
            active_asset_names = list(info["assets"])
            info["asset_modes"] = active_asset_modes
            info["assets_by_market"] = _asset_groups(info["assets"])
            _log_stage(
                "Carregamento dos ativos concluído; "
                f"total={len(info['assets'])}, "
                f"mercado_aberto={len(info['assets_by_market']['open'])}, "
                f"otc={len(info['assets_by_market']['otc'])}",
                started
            )
        except Exception as exc:
            logger.exception("Falha ao carregar ativos; conexão não será confirmada")
            raise RuntimeError(f"Falha ao carregar a lista de ativos: {exc}") from exc

        if not info["assets"]:
            raise RuntimeError(
                "Login realizado, mas a IQ Option não retornou ativos Binary ou Digital. "
                "A sessão não será marcada como conectada sem uma lista válida."
            )

        stage = "envio da confirmação ao servidor"
        started = time.monotonic()
        conn.send({"ok": True, **info})
        _log_stage("Confirmação de conexão enviada ao servidor", started)
        logger.info("Inicialização da sessão concluída")

    except Exception as e:  # noqa: BLE001
        logger.exception("Erro na etapa '%s': %s", stage, e)
        try:
            conn.send({"ok": False, "error": f"Falha na etapa '{stage}': {e}",
                       "trace": traceback.format_exc()[-1000:]})
        except Exception:
            logger.exception("Não foi possível enviar o erro ao processo principal")
        return

    while True:
        try:
            cmd = conn.recv()
        except EOFError:
            logger.info("Canal com o processo principal encerrado")
            break
        op = cmd.get("op")
        try:
            if op == "close":
                logger.info("Comando de encerramento recebido")
                break
            if op == "refresh_assets":
                refreshed_assets, refreshed_modes = _open_assets(client, broker)
                if refreshed_assets:
                    active_asset_names = list(dict.fromkeys(refreshed_assets))
                    active_asset_modes = refreshed_modes
                    assets_by_market = _asset_groups(active_asset_names)
                    conn.send({"ok": True, "assets": active_asset_names, "asset_modes": active_asset_modes, "assets_by_market": assets_by_market})
                    logger.info("Lista atualizada: total=%d, mercado_aberto=%d, OTC=%d, cripto=%d",
                                len(active_asset_names), len(assets_by_market["open"]),
                                len(assets_by_market["otc"]), len(assets_by_market["crypto"]))
                else:
                    conn.send({"ok": False, "error": "A corretora não retornou ativos ativos nesta atualização."})
                continue
            if op == "candles_many":
                out = {}
                totals = {"ok": 0, "empty": 0, "error": 0, "not_active": 0}
                started_batch = time.monotonic()
                requested_assets = list(cmd.get("assets") or [])
                for asset in requested_assets:
                    candles = []
                    status = "ok"
                    error_detail = None
                    if asset not in active_asset_names:
                        status = "not_active"
                        error_detail = "Ativo não consta na lista ativa confirmada no início da sessão."
                    else:
                        try:
                            candles = _candles(client, asset, cmd["tf"], cmd["count"]) or []
                            if not candles:
                                status = "empty"
                                error_detail = "A API da corretora retornou zero candles para este ativo."
                            else:
                                out[asset] = candles
                        except Exception as exc:
                            status = "error"
                            error_detail = f"{type(exc).__name__}: {exc}"[:400]
                            logger.exception("Falha real ao buscar candles do ativo %s", asset)
                    totals[status] += 1
                    logger.info(
                        "Candles ativo=%s status=%s quantidade=%d solicitado=%d detalhe=%s",
                        asset, status, len(candles), int(cmd.get("count") or 0),
                        error_detail or "-"
                    )
                    # Resposta parcial mantém o fluxo de atualização por ativo.
                    # O status permite diferenciar lista vazia de exceção e ativo inválido.
                    conn.send({
                        "ok": True, "partial": True, "asset": asset,
                        "candles": candles, "candle_status": status,
                        "candle_error": error_detail, "candle_count": len(candles),
                    })
                logger.info(
                    "Resumo candles_many tf=%ss solicitados=%d com_candles=%d vazios=%d "
                    "erros=%d nao_confirmados=%d duracao=%.2fs",
                    cmd.get("tf"), len(requested_assets), totals["ok"], totals["empty"],
                    totals["error"], totals["not_active"], time.monotonic() - started_batch
                )
                conn.send({"ok": True, "done": True, "data": out, "candle_totals": totals})
            elif op == "balance":
                conn.send({"ok": True, "balance": float(client.get_balance())})
            elif op == "buy":
                started = time.monotonic()
                asset = str(cmd.get("asset") or "")
                action = str(cmd.get("action") or "").strip().lower()
                amount = float(cmd.get("amount") or 0)
                minutes = int(cmd.get("minutes") or 0)
                option_type = str(cmd.get("option_type") or "binary").strip().lower()
                logger.info(
                    "BUY recebido broker=%s conta=%s modalidade=%s ativo=%s direcao=%s valor=%.2f expiração=%s ativo_confirmado=%s",
                    broker, account_type, option_type, asset, action, amount, minutes,
                    option_type in active_asset_modes.get(asset, []),
                )
                if asset not in active_asset_names:
                    conn.send({"ok": False, "error": f"Ativo '{asset}' não está na lista ativa recebida da corretora."})
                    continue
                if option_type not in {"binary", "turbo", "digital"}:
                    conn.send({"ok": False, "error": f"Modalidade inválida: '{option_type}'. Use binary/turbo/digital."})
                    continue
                if option_type not in active_asset_modes.get(asset, []):
                    conn.send({"ok": False, "error": f"Ativo '{asset}' não está confirmado na modalidade {option_type.upper()}."})
                    continue
                if option_type in {"digital", "turbo"} and broker != "iqoption":
                    conn.send({"ok": False, "error": f"A modalidade {option_type.upper()} está habilitada somente para IQ Option."})
                    continue
                if action not in {"call", "put"}:
                    conn.send({"ok": False, "error": f"Direção inválida para IQ Option API: '{action}'. Use call/put."})
                    continue
                if amount < 1 or amount > 10000:
                    conn.send({"ok": False, "error": f"Valor da ordem fora do limite: {amount}."})
                    continue
                if minutes not in {1, 5, 15}:
                    conn.send({"ok": False, "error": f"Expiração não suportada pela integração: {minutes} minuto(s)."})
                    continue
                if option_type == "turbo" and minutes != 1:
                    conn.send({"ok": False, "error": "Turbo exige expiração de 1 minuto nesta integração."})
                    continue
                if option_type == "binary" and minutes == 1:
                    conn.send({"ok": False, "error": "A API roteia expiração de 1 minuto como Turbo; Binary exige M5 ou M15."})
                    continue
                try:
                    if option_type == "digital":
                        ok, order_id = client.buy_digital_spot(asset, amount, action, minutes)
                    else:
                        ok, order_id = client.buy(amount, asset, action, minutes)
                    elapsed = time.monotonic() - started
                    if ok and order_id not in (None, "", False):
                        logger.info("BUY aceito pela corretora ativo=%s order_id=%s tempo=%.2fs", asset, order_id, elapsed)
                        conn.send({"ok": True, "order_id": order_id})
                    else:
                        reason = str(order_id or "A API retornou recusa sem motivo.")
                        logger.error("BUY recusado pela corretora ativo=%s motivo=%s tempo=%.2fs", asset, reason[:300], elapsed)
                        conn.send({"ok": False, "error": reason})
                except Exception as buy_exc:
                    # Exceção durante client.buy não prova recusa: a corretora
                    # pode ter recebido a ordem antes da falha de resposta.
                    logger.exception("Resultado incerto dentro de client.buy ativo=%s direcao=%s", asset, action)
                    conn.send({
                        "ok": False,
                        "unknown": True,
                        "error": f"{type(buy_exc).__name__}: {buy_exc}",
                        "trace": traceback.format_exc()[-1200:],
                    })
            elif op == "check":
                option_type = str(cmd.get("option_type") or "binary").strip().lower()
                if option_type == "digital":
                    order_state = client.get_async_order(int(cmd["order_id"])) or {}
                    event = order_state.get("position-changed") or {}
                    message = event.get("msg") or {}
                    if str(message.get("status") or "").lower() != "closed":
                        conn.send({"ok": True, "done": False})
                    else:
                        close_reason = str(message.get("close_reason") or "").lower()
                        if close_reason == "expired":
                            profit = float(message.get("close_profit") or 0) - float(message.get("invest") or 0)
                        else:
                            profit = float(message.get("pnl_realized") or 0)
                        win = "win" if profit > 0 else ("loose" if profit < 0 else "equal")
                        conn.send({"ok": True, "done": True, "win": win, "profit": round(profit, 2)})
                else:
                    closed = client.api.socket_option_closed.get(cmd["order_id"])
                    if not closed:
                        conn.send({"ok": True, "done": False})
                    else:
                        m = closed["msg"]
                        win = m.get("win")
                        profit = 0.0 if win == "equal" else (
                            -float(m.get("sum", 0)) if win == "loose" else float(m.get("win_amount", 0)) - float(m.get("sum", 0)))
                        conn.send({"ok": True, "done": True, "win": win, "profit": round(profit, 2)})
            else:
                conn.send({"ok": False, "error": f"op desconhecida {op}"})
        except Exception as e:  # noqa: BLE001
            logger.exception("Erro ao processar comando '%s': %s", op, e)
            conn.send({"ok": False, "error": f"{e}", "trace": traceback.format_exc()[-500:]})

    try:
        client.close_connect()
        logger.info("Conexão com a corretora encerrada")
    except Exception:
        logger.exception("Erro ao encerrar conexão com a corretora")
