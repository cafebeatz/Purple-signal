"""Processo isolado por sessão de corretora (a lib iqoptionapi usa busy-wait e estado global)."""
from __future__ import annotations

import logging
import math
import time
import traceback

# Os registros aparecem nos logs do serviço (por exemplo, no Render).
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [broker_worker] %(message)s",
    force=True,
)
logger = logging.getLogger("broker_worker")

# O catálogo Binary e o Turbo podem expor IDs diferentes para o mesmo símbolo.
# Guardamos o ID por modalidade para que client.buy use o contrato correto.
_ACTIVE_IDS_BY_MODE: dict[str, dict[str, int]] = {}


def _closed_trade_values(message: dict, outcome: str, expected_stake: float = 0.0) -> dict:
    """Converte o payload de fechamento em valores monetários sem confundir payout % com dinheiro.

    Na mensagem socket-option-closed da IQ Option, 'profit'/'profit_percent'
    podem representar percentual; 'win_amount' representa retorno bruto e
    'sum' representa a entrada. O campo 'amount' pode vir escalado em micros.
    """
    def number(*keys):
        for key in keys:
            value = message.get(key)
            if value not in (None, ""):
                try:
                    parsed = float(value)
                    if math.isfinite(parsed):
                        return parsed
                except (TypeError, ValueError):
                    continue
        return None

    stake = number("sum", "enrolled_amount", "amount")
    if stake is not None and "sum" not in message and "enrolled_amount" not in message:
        # Alguns payloads enviam amount em micros (ex.: 1_000_000 = 1.00).
        if abs(stake) >= 100_000:
            stake /= 1_000_000
    if stake is None or stake <= 0:
        stake = float(expected_stake or 0)
    stake = round(abs(stake), 2)

    if outcome == "LOSS":
        net_profit = -stake
        gross_return = 0.0
    elif outcome == "EMPATE":
        net_profit = 0.0
        gross_return = stake
    else:
        # win_amount é retorno bruto (entrada + lucro), não lucro líquido.
        gross = number("win_amount", "winAmount", "return_amount", "total_return")
        if gross is None:
            # profit_amount, quando fornecido sem win_amount, é o valor bruto
            # de liquidação em payloads compatíveis com check_win_v3.
            gross = number("profit_amount")
        if gross is not None:
            gross_return = round(max(0.0, gross), 2)
            net_profit = round(gross_return - stake, 2)
        else:
            # 'profit' no socket pode ser payout percentual (88 = 88%).
            payout_percent = number("profit_percent", "payout_percent", "profit")
            if payout_percent is None or stake <= 0:
                raise ValueError("Payload de WIN sem retorno bruto ou percentual de payout.")
            net_profit = round(stake * payout_percent / 100.0, 2)
            gross_return = round(stake + net_profit, 2)

    payout_percent = round((net_profit / stake) * 100.0, 2) if stake > 0 and outcome == "WIN" else 0.0
    return {
        "amount": stake,
        "gross_return": gross_return,
        "profit": round(net_profit, 2),
        "payout_percent": payout_percent,
    }



def _closed_option_from_history(client, order_id: int, timeout: float = 4.0) -> dict | None:
    """Busca fechamento no histórico Binary/Turbo com espera limitada."""
    api = client.api
    try:
        api.get_options_v2_data = None
        api.get_options_v2(50, "binary,turbo")
    except Exception as exc:
        logger.warning("Consulta ao histórico de opções falhou order_id=%s: %s", order_id, exc)
        return None

    deadline = time.monotonic() + max(0.5, float(timeout))
    payload = None
    while time.monotonic() < deadline:
        payload = getattr(api, "get_options_v2_data", None)
        if payload is not None:
            break
        time.sleep(0.1)
    if not isinstance(payload, dict):
        return None

    target = str(order_id)
    queue = [payload]
    seen = set()
    while queue:
        current = queue.pop(0)
        if not isinstance(current, dict) or id(current) in seen:
            continue
        seen.add(id(current))
        closed_items = current.get("closed_options")
        if isinstance(closed_items, list):
            for item in closed_items:
                if not isinstance(item, dict):
                    continue
                raw_id = item.get("id", item.get("order_id"))
                candidates = raw_id if isinstance(raw_id, (list, tuple, set)) else [raw_id]
                if any(str(candidate) == target for candidate in candidates if candidate is not None):
                    return item
        for key in ("msg", "result", "data", "message", "body"):
            child = current.get(key)
            if isinstance(child, dict):
                queue.append(child)
    return None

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
    """Descobre ativos confirmados nos catálogos Binary e Turbo da IQ Option."""
    import iqoptionapi.constants as OP_code

    def catalog_root(payload):
        """Aceita os formatos v2 e legado, inclusive respostas envelopadas."""
        if not isinstance(payload, dict):
            return {}
        queue = [(payload, 0)]
        seen = set()
        while queue:
            current, depth = queue.pop(0)
            if not isinstance(current, dict) or id(current) in seen:
                continue
            seen.add(id(current))
            if any(key in current for key in ("binary", "turbo")):
                return current
            if depth < 4:
                for key in ("result", "msg", "data", "body", "message"):
                    child = current.get(key)
                    if isinstance(child, dict):
                        queue.append((child, depth + 1))
        return {}

    # A resposta v2 varia entre versões da biblioteca: algumas entregam
    # binary/turbo na raiz e outras dentro de result (ou msg/result).
    v2_payload = client.get_all_init_v2()
    data = catalog_root(v2_payload)
    logger.info(
        "Resposta init_v2 recebida: tipo=%s chaves=%s catálogos=%s",
        type(v2_payload).__name__,
        list(v2_payload.keys())[:20] if isinstance(v2_payload, dict) else [],
        [key for key in ("binary", "turbo") if key in data],
    )

    modes: dict[str, set[str]] = {}
    active_ids_by_mode: dict[str, dict[str, int]] = {}
    rejected = 0

    def collect_catalog(source, mode_name: str) -> int:
        nonlocal rejected
        section = source.get(mode_name) if isinstance(source, dict) else None
        if not isinstance(section, dict):
            logger.warning("Catálogo %s ausente ou inválido; tipo=%s", mode_name, type(section).__name__)
            return 0

        # A API normalmente usa {binary: {actives: {id: {...}}}}, mas
        # algumas respostas/versões entregam os registros diretamente no
        # objeto binary/turbo. Não tratar esse segundo formato como vazio.
        actives = section.get("actives")
        if isinstance(actives, dict):
            iterable = list(actives.items())
            source_shape = "actives-dict"
        elif isinstance(actives, list):
            iterable = list(enumerate(actives))
            source_shape = "actives-list"
        else:
            metadata_keys = {
                "actives", "name", "enabled", "is_suspended", "suspended",
                "title", "description", "id", "type", "name_locale",
            }
            direct_records = [
                (key, value) for key, value in section.items()
                if key not in metadata_keys and isinstance(value, dict)
                and ("name" in value or "id" in value)
            ]
            iterable = direct_records
            source_shape = "direct-records"
        logger.info(
            "Estrutura catálogo %s: chaves=%s actives_tipo=%s registros=%d formato=%s",
            mode_name, list(section.keys())[:25],
            type(actives).__name__, len(iterable), source_shape,
        )

        added = 0
        for active_key, active in iterable:
            if not isinstance(active, dict):
                rejected += 1
                continue
            if active.get("enabled") is False or active.get("is_enabled") is False:
                continue
            if active.get("is_suspended") is True or active.get("suspended") is True:
                continue

            raw_name = str(active.get("name") or active.get("underlying") or "").strip()
            candidate = raw_name.split(".", 1)[-1].strip()
            if not candidate:
                rejected += 1
                continue

            raw_id = active.get("id")
            if raw_id in (None, ""):
                raw_id = active_key
            try:
                active_id = int(raw_id)
            except (TypeError, ValueError):
                logger.warning(
                    "Ativo ignorado: ID inválido no catálogo %s nome=%s id=%r",
                    mode_name, candidate, raw_id,
                )
                rejected += 1
                continue

            # Mantém o ID específico do catálogo (Binary ou Turbo).
            # O ID global da biblioteca é atualizado por último e não distingue
            # modalidades quando o mesmo ativo aparece nos dois catálogos.
            active_ids_by_mode.setdefault(candidate, {})[mode_name] = active_id
            OP_code.ACTIVES[candidate] = active_id
            modes.setdefault(candidate, set()).add(mode_name)
            added += 1
        logger.info("Catálogo %s processado: %d ativos válidos", mode_name, added)
        return added

    binary_count = collect_catalog(data, "binary")
    turbo_count = collect_catalog(data, "turbo")

    # Compatibilidade: se o init_v2 vier sem um dos catálogos, consulta o
    # init legado, cujo formato documentado é result[binary/turbo].
    if not binary_count or not turbo_count:
        try:
            legacy_payload = client.get_all_init()
            legacy_data = catalog_root(legacy_payload)
            if legacy_data:
                if not binary_count:
                    binary_count = collect_catalog(legacy_data, "binary")
                if not turbo_count:
                    turbo_count = collect_catalog(legacy_data, "turbo")
        except Exception:
            logger.exception("Fallback get_all_init() também falhou ao carregar Binary/Turbo")

    asset_modes = {name: sorted(values) for name, values in sorted(modes.items())}
    global _ACTIVE_IDS_BY_MODE
    _ACTIVE_IDS_BY_MODE = {
        name: dict(mode_ids) for name, mode_ids in active_ids_by_mode.items()
    }
    result = sorted(asset_modes)
    open_count = sum("OTC" not in name.upper() for name in result)
    otc_count = len(result) - open_count
    logger.info(
        "Ativos confirmados: total=%d, binary=%d, turbo=%d, mercado_aberto=%d, otc=%d, entradas_rejeitadas=%d",
        len(result), binary_count, turbo_count, open_count, otc_count, rejected,
    )
    if not result:
        logger.error(
            "Nenhum ativo encontrado. init_v2_type=%s init_v2_keys=%s catalog_keys=%s",
            type(v2_payload).__name__,
            list(v2_payload.keys())[:30] if isinstance(v2_payload, dict) else [],
            list(data.keys())[:30] if isinstance(data, dict) else [],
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


def _asset_match_key(asset: object) -> str:
    """Chave estável para associar nomes de ativos entre processos."""
    return "".join(char for char in str(asset or "").strip().upper() if char.isalnum())


def _candles(client, asset: str, tf: int, count: int):
    """Consulta candles com uma repetição curta para resposta vazia transitória."""
    raw = None
    for attempt in range(2):
        raw = client.get_candles(asset, tf, count, time.time())
        if raw:
            break
        if attempt == 0:
            logger.warning(
                "Candles vazios na primeira consulta; repetindo uma vez ativo=%s tf=%ss",
                asset, tf,
            )
            time.sleep(0.35)
    if not raw:
        logger.warning(
            "Candles continuam vazios após repetição ativo=%s tf=%ss solicitado=%d",
            asset, tf, count,
        )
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
            logger.info("Iniciando carregamento dos catálogos Binary + Turbo")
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
                "Login realizado, mas a IQ Option não retornou ativos Binary ou Turbo. "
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
                active_assets_by_key = {
                    _asset_match_key(name): name for name in active_asset_names
                }
                for requested_asset in requested_assets:
                    requested_asset = str(requested_asset or "").strip()
                    candles = []
                    status = "ok"
                    error_detail = None
                    broker_asset = active_assets_by_key.get(_asset_match_key(requested_asset))
                    if not broker_asset:
                        status = "not_active"
                        error_detail = "Ativo não consta na lista ativa confirmada no início da sessão."
                    else:
                        try:
                            # Consulta com o símbolo oficial da corretora, mas mantém
                            # o nome solicitado como chave de retorno para o scanner.
                            candles = _candles(client, broker_asset, cmd["tf"], cmd["count"]) or []
                            if not candles:
                                status = "empty"
                                error_detail = "A API da corretora retornou zero candles para este ativo."
                            else:
                                out[requested_asset] = candles
                        except Exception as exc:
                            status = "error"
                            error_detail = f"{type(exc).__name__}: {exc}"[:400]
                            logger.exception("Falha real ao buscar candles do ativo %s", broker_asset)
                    totals[status] += 1
                    logger.info(
                        "Candles ativo=%s simbolo_broker=%s status=%s quantidade=%d solicitado=%d detalhe=%s",
                        requested_asset, broker_asset or "-", status, len(candles),
                        int(cmd.get("count") or 0), error_detail or "-"
                    )
                    # A resposta parcial usa a chave solicitada pelo scanner.
                    conn.send({
                        "ok": True, "partial": True, "asset": requested_asset,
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
                if option_type not in {"binary", "turbo"}:
                    conn.send({"ok": False, "error": f"Modalidade inválida: '{option_type}'. Use binary/turbo."})
                    continue
                if option_type not in active_asset_modes.get(asset, []):
                    conn.send({"ok": False, "error": f"Ativo '{asset}' não está confirmado na modalidade {option_type.upper()}."})
                    continue
                if option_type == "turbo" and broker != "iqoption":
                    conn.send({"ok": False, "error": f"A modalidade {option_type.upper()} está habilitada somente para IQ Option."})
                    continue
                if action not in {"call", "put"}:
                    conn.send({"ok": False, "error": f"Direção inválida para a API da corretora: '{action}'. Use call/put."})
                    continue
                if not math.isfinite(amount) or amount < 1 or amount > 10000:
                    conn.send({"ok": False, "error": f"Valor da ordem fora do limite: {amount}."})
                    continue
                if minutes not in {1, 5, 15}:
                    conn.send({"ok": False, "error": f"Expiração não suportada pela integração: {minutes} minuto(s)."})
                    continue
                if option_type == "turbo" and minutes != 1:
                    conn.send({"ok": False, "error": "Turbo exige expiração de 1 minuto nesta integração."})
                    continue
                if option_type == "binary" and minutes == 1 and broker == "iqoption":
                    conn.send({"ok": False, "error": "Na IQ Option, M1 deve ser enviado como Turbo; Binary exige M5 ou M15."})
                    continue
                try:
                    # IQOptionAPI mantém ACTIVES como mapa global sem modalidade.
                    # Restaura o ID do catálogo correspondente imediatamente
                    # antes do buy para não enviar Binary usando o ID Turbo (ou vice-versa).
                    if broker == "iqoption":
                        import iqoptionapi.constants as OP_code
                        mode_active_id = (_ACTIVE_IDS_BY_MODE.get(asset) or {}).get(option_type)
                        if mode_active_id is None:
                            conn.send({
                                "ok": False,
                                "error": f"ID do ativo {asset} não confirmado no catálogo {option_type.upper()}.",
                            })
                            continue
                        OP_code.ACTIVES[asset] = int(mode_active_id)
                    logger.info(
                        "BUY encaminhando para client.buy broker=%s modalidade=%s ativo=%s active_id=%s",
                        broker, option_type, asset,
                        (_ACTIVE_IDS_BY_MODE.get(asset) or {}).get(option_type, "n/a"),
                    )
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
                order_id = int(cmd["order_id"])
                closed = (
                    client.api.socket_option_closed.get(order_id)
                    or client.api.socket_option_closed.get(str(order_id))
                )
                history_fallback = False
                if closed:
                    m = closed.get("msg", closed) if isinstance(closed, dict) else {}
                    if not isinstance(m, dict):
                        m = {}
                else:
                    # O evento de socket pode ter sido perdido após o fechamento.
                    # Consulta o histórico da corretora antes de declarar ausência.
                    m = _closed_option_from_history(client, order_id)
                    history_fallback = m is not None
                    if m is None:
                        conn.send({
                            "ok": True, "done": False, "history_checked": True,
                            "history_fallback": True,
                        })
                        continue

                    # Polarium e IQ Option podem devolver estados diferentes.
                    # Só encerramos a operação quando o estado recebido é conhecido.
                    raw_outcome = next((
                        m.get(key) for key in (
                            "win", "result", "outcome", "status", "profit_status"
                        ) if m.get(key) not in (None, "")
                    ), None)
                    # Algumas versões da API enviam win como booleano,
                    # outras enviam texto ("win"/"loose") ou número.
                    if isinstance(raw_outcome, bool):
                        normalized_outcome = "WIN" if raw_outcome else "LOSS"
                    else:
                        outcome_text = str(raw_outcome).strip().lower()
                        outcome_aliases = {
                            "win": "WIN", "won": "WIN", "winner": "WIN",
                            "success": "WIN", "profitable": "WIN", "true": "WIN", "1": "WIN",
                            "loose": "LOSS", "loss": "LOSS", "lost": "LOSS",
                            "lose": "LOSS", "defeat": "LOSS", "false": "LOSS", "-1": "LOSS",
                            "equal": "EMPATE", "draw": "EMPATE", "tie": "EMPATE",
                            "refund": "EMPATE", "refunded": "EMPATE",
                            "empate": "EMPATE", "0": "EMPATE",
                        }
                        normalized_outcome = outcome_aliases.get(outcome_text)
                    if normalized_outcome is None:
                        logger.warning(
                            "Liquidação ainda não reconhecida order_id=%s broker=%s outcome=%r campos=%s",
                            cmd.get("order_id"), broker, raw_outcome, list(m.keys())[:25],
                        )
                        conn.send({
                            "ok": True, "done": False, "result_unknown": True,
                            "raw_win": raw_outcome,
                        })
                        continue

                    try:
                        values = _closed_trade_values(
                            m, normalized_outcome, float(cmd.get("expected_amount") or 0)
                        )
                    except (TypeError, ValueError) as exc:
                        logger.warning(
                            "Liquidação sem valores monetários confiáveis order_id=%s broker=%s: %s campos=%s",
                            cmd.get("order_id"), broker, exc, list(m.keys())[:30],
                        )
                        conn.send({
                            "ok": True, "done": False, "result_unknown": True,
                            "raw_win": raw_outcome, "money_fields_missing": True,
                        })
                        continue

                    conn.send({
                        "ok": True, "done": True,
                        "result": normalized_outcome,
                        "win": raw_outcome,
                        "settlement_source": "BROKER_HISTORY" if history_fallback else "BROKER_SOCKET",
                        **values,
                    })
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
