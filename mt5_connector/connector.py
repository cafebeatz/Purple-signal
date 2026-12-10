"""Purple Signal local bridge: real ActivTrades MT5 Demo data and order execution."""
from __future__ import annotations

import os
import sys
import time
import logging
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from datetime import datetime, timezone
from pathlib import Path

import MetaTrader5 as mt5
import requests
from dotenv import load_dotenv
import execution

# When frozen with PyInstaller, keep configuration beside the .exe (not in _MEIPASS).
ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"


def configure_first_run() -> None:
    if ENV_FILE.exists():
        return
    import getpass
    print("\n=== Configuração inicial do Purple Signal MT5 ===")
    print("O token deve ser o MESMO configurado em MT5_BRIDGE_TOKEN no Render.")
    token = input("MT5_BRIDGE_TOKEN: ").strip()
    if not token:
        print("Token obrigatório. Crie o arquivo .env ao lado do executável e tente novamente.")
        raise SystemExit(1)
    values = {
        "PURPLE_API_URL": "https://purple-signal-qv56.onrender.com",
        "MT5_BRIDGE_TOKEN": token,
        "MT5_LOGIN": "6297698",
        "MT5_SERVER": "ActivTradesMarkets-Server",
        "MT5_TERMINAL_PATH": "",
        "MT5_SYMBOL_BATCH": "10",
        "MT5_POLL_SECONDS": "10",
        "LOG_LEVEL": "INFO",
    }
    import json
    ENV_FILE.write_text("".join(f"{key}={json.dumps(value)}\n" for key, value in values.items()), encoding="utf-8")
    print(f"Configuração salva em: {ENV_FILE}")


configure_first_run()
load_dotenv(ENV_FILE)

API_URL = os.getenv("PURPLE_API_URL", "").rstrip("/")
BRIDGE_TOKEN = os.getenv("MT5_BRIDGE_TOKEN", "").strip()
LOGIN = int(os.getenv("MT5_LOGIN", "0") or 0)
PASSWORD = ""
PAIRING_CODE = secrets.token_urlsafe(24)
LOGIN_EVENT = threading.Event()
LOGIN_LOCK = threading.Lock()
LOCAL_ORIGINS = {"https://purple-signal-qv56.onrender.com", "https://robo-u8kz.onrender.com"}
SERVER = os.getenv("MT5_SERVER", "ActivTradesMarkets-Server").strip()
TERMINAL_PATH = os.getenv("MT5_TERMINAL_PATH", "").strip()
BATCH_SIZE = max(1, min(30, int(os.getenv("MT5_SYMBOL_BATCH", "10"))))
POLL_SECONDS = max(5, int(os.getenv("MT5_POLL_SECONDS", "10")))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("purple_mt5_bridge")
http = requests.Session()
http.headers.update({"X-MT5-Bridge-Token": BRIDGE_TOKEN, "Content-Type": "application/json"})


def fail(message: str) -> None:
    log.error(message)
    raise SystemExit(1)


def api_get(path: str) -> dict:
    response = http.get(f"{API_URL}{path}", timeout=20)
    if not response.ok:
        raise RuntimeError(f"API {path} respondeu HTTP {response.status_code}: {response.text[:300]}")
    return response.json()


def api_post(path: str, payload: dict) -> dict:
    response = http.post(f"{API_URL}{path}", json=payload, timeout=20)
    if not response.ok:
        raise RuntimeError(f"API {path} respondeu HTTP {response.status_code}: {response.text[:300]}")
    return response.json()


def connect_terminal() -> None:
    if not API_URL.startswith("https://"):
        fail("PURPLE_API_URL deve começar com https://")
    if not BRIDGE_TOKEN:
        fail("Configure MT5_BRIDGE_TOKEN no arquivo .env local e no Render.")
    initialized = mt5.initialize(path=TERMINAL_PATH) if TERMINAL_PATH else mt5.initialize()
    if not initialized:
        fail(f"Não foi possível iniciar o terminal MT5: {mt5.last_error()}")
    log.info("Terminal MT5 iniciado. Aguardando login seguro pelo painel Purple Signal.")


def start_local_login_server() -> None:
    class Handler(BaseHTTPRequestHandler):
        def _headers(self, status=200):
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", self.headers.get("Origin", ""))
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
        def do_OPTIONS(self):
            if self.headers.get("Origin") not in LOCAL_ORIGINS:
                self.send_error(403); return
            self._headers(204)
        def do_GET(self):
            if self.headers.get("Origin") not in LOCAL_ORIGINS or self.path != "/status":
                self.send_error(403); return
            account = mt5.account_info() if LOGIN_EVENT.is_set() else None
            body = {"ok": True, "connected": bool(account), "login": int(account.login) if account else LOGIN,
                    "server": str(account.server) if account else SERVER, "account_mode": "demo" if account else None}
            self._headers(); self.wfile.write(json.dumps(body).encode("utf-8"))
        def do_POST(self):
            global PASSWORD
            if self.headers.get("Origin") not in LOCAL_ORIGINS or self.path != "/login":
                self.send_error(403); return
            try:
                length = min(int(self.headers.get("Content-Length", "0")), 8192)
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                if not secrets.compare_digest(str(data.get("pairing_code", "")), PAIRING_CODE):
                    self._headers(401); self.wfile.write(b'{"detail":"Codigo local invalido."}'); return
                login = int(data.get("login") or 0)
                password = str(data.get("password") or "")
                server = str(data.get("server") or "").strip()
                if login != 6297698 or server != "ActivTradesMarkets-Server" or not password:
                    raise ValueError("Use o login Demo ActivTrades autorizado e o servidor correto.")
                with LOGIN_LOCK:
                    if not mt5.login(login, password=password, server=server):
                        raise ValueError(f"Login recusado pelo MT5: {mt5.last_error()}")
                    account = mt5.account_info()
                    if account is None or int(account.login) != login or str(account.server) != server:
                        raise ValueError("O MT5 não confirmou o login e servidor informados.")
                    if int(account.trade_mode) != int(mt5.ACCOUNT_TRADE_MODE_DEMO):
                        mt5.shutdown(); LOGIN_EVENT.clear()
                        raise ValueError("Conta Real bloqueada. Conecte somente a conta Demo.")
                    if int(account.margin_mode) != int(mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING):
                        raise ValueError("A conta precisa estar em modo Netting.")
                    PASSWORD = password
                    LOGIN_EVENT.set()
                result = {"ok": True, "connected": True, "login": login, "server": server, "account_mode": "demo"}
                self._headers(); self.wfile.write(json.dumps(result).encode("utf-8"))
            except Exception as exc:
                self._headers(400); self.wfile.write(json.dumps({"detail": str(exc)}).encode("utf-8"))
        def log_message(self, fmt, *args):
            log.info("Local login: " + fmt, *args)
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("\n=== Login MT5 pelo painel Purple Signal ===")
    print("Abra o Purple Signal e informe este codigo local no formulario MT5:")
    print(PAIRING_CODE)
    print("A senha sera usada somente localmente e nao sera gravada no .env nem enviada ao Render.")


def get_visible_symbols() -> list[str]:
    items = mt5.symbols_get()
    if items is None:
        raise RuntimeError(f"Não foi possível listar símbolos: {mt5.last_error()}")
    # Usa exclusivamente os símbolos já selecionados no Market Watch do MT5.
    # Assim o operador controla quais mercados serão enviados ao Purple Signal.
    return sorted({item.name for item in items if item.visible and item.trade_mode != mt5.SYMBOL_TRADE_MODE_DISABLED})


def account_snapshot(symbols: list[str]) -> dict:
    account = mt5.account_info()
    terminal = mt5.terminal_info()
    if account is None or terminal is None or not terminal.connected:
        raise RuntimeError("Terminal MT5 desconectado ou sem dados de conta.")
    positions = mt5.positions_get()
    safe_positions = []
    for p in positions or []:
        safe_positions.append({
            "ticket": int(p.ticket),
            "symbol": str(p.symbol),
            "type": int(p.type),
            "volume": float(p.volume),
            "price_open": float(p.price_open),
            "price_current": float(p.price_current),
            "sl": float(p.sl),
            "tp": float(p.tp),
            "profit": float(p.profit),
            "time": int(p.time),
            "magic": int(p.magic),
            "comment": str(p.comment)[:120],
        })
    version = mt5.version()
    return {
        "connected": True,
        "login": int(account.login),
        "server": str(account.server),
        "account_mode": "demo",
        "currency": str(account.currency),
        "balance": float(account.balance),
        "equity": float(account.equity),
        "margin": float(account.margin),
        "symbols": symbols[:500],
        "positions": safe_positions[:100],
        "terminal_version": ".".join(map(str, version)) if version else "",
        "reported_at": datetime.now(timezone.utc).isoformat(),
    }


def publish_symbol(symbol: str) -> None:
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 1, 120)
    if rates is None or len(rates) < 25:
        log.warning("Sem histórico M1 suficiente para %s: %s", symbol, mt5.last_error())
        return
    candles = []
    for row in rates:
        candles.append({
            "time": int(row["time"]),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "tick_volume": int(row["tick_volume"]),
            "spread": int(row["spread"]),
            "real_volume": int(row["real_volume"]),
        })
    info = mt5.symbol_info(symbol)
    tick_size = float(getattr(info, "trade_tick_size", 0.0) or getattr(info, "point", 0.0) or 0.0) if info else 0.0
    api_post("/api/mt5/bridge/candles", {
        "symbol": symbol,
        "timeframe": "M1",
        "candles": candles,
        "tick_size": tick_size,
        "reported_at": datetime.now(timezone.utc).isoformat(),
    })
    log.info("Candles M1 enviados: %s (%d)", symbol, len(candles))


def main() -> None:
    connect_terminal()
    start_local_login_server()
    print("Aguardando login pelo painel (127.0.0.1:8765)...")
    while not LOGIN_EVENT.wait(timeout=1):
        if not mt5.terminal_info():
            fail("Terminal MT5 indisponivel. Abra o MetaTrader 5 e tente novamente.")
    cursor = 0
    last_heartbeat = 0.0
    last_command_poll = 0.0
    last_position_check = 0.0
    last_market_poll = 0.0
    symbols = []
    try:
        while True:
            terminal = mt5.terminal_info()
            if not terminal or not terminal.connected:
                raise RuntimeError("Terminal MT5 perdeu a conexão. Reconecte no MetaTrader.")
            now = time.monotonic()
            if now - last_heartbeat >= 25:
                symbols = get_visible_symbols()
                api_post("/api/mt5/bridge/heartbeat", account_snapshot(symbols))
                last_heartbeat = now
                log.info("Heartbeat enviado; %d ativos no Market Watch.", len(symbols))
            if now - last_market_poll >= POLL_SECONDS:
                symbols = get_visible_symbols()
                if not symbols:
                    log.warning("Market Watch vazio: adicione os ativos desejados no MT5.")
                else:
                    batch = symbols[cursor:cursor + BATCH_SIZE]
                    if not batch:
                        cursor = 0
                        batch = symbols[:BATCH_SIZE]
                    for symbol in batch:
                        try:
                            publish_symbol(symbol)
                        except Exception as exc:
                            log.warning("Falha ao publicar %s: %s", symbol, exc)
                    cursor = (cursor + len(batch)) % max(1, len(symbols))
                last_market_poll = now
            if now - last_command_poll >= 2:
                execution.poll_order_command(mt5, api_get, api_post, get_visible_symbols, LOGIN, SERVER, ROOT)
                last_command_poll = now
            if now - last_position_check >= 1:
                execution.manage_open_positions(mt5, ROOT)
                last_position_check = now
            time.sleep(1)
    except KeyboardInterrupt:
        log.info("Encerrando ponte MT5...")
    finally:
        mt5.shutdown()
        http.close()


if __name__ == "__main__":
    main()
