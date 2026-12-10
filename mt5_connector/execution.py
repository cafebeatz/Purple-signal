"""Demo-only MT5 execution and partial TP1 management."""
from __future__ import annotations
import json
import math
import time
from pathlib import Path
from datetime import datetime, timezone

MAGIC = 6121026
DEVIATION = 20


def _state_file(root: Path) -> Path:
    return Path(root) / "mt5_managed_positions.json"


def _load(root: Path) -> dict:
    try:
        value = json.loads(_state_file(root).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _save(root: Path, data: dict) -> None:
    _state_file(root).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _validate(mt5, login: int, server: str) -> None:
    account, terminal = mt5.account_info(), mt5.terminal_info()
    if account is None or terminal is None or not terminal.connected:
        raise RuntimeError("Terminal MT5 sem conexão.")
    if int(account.login) != int(login) or str(account.server) != str(server):
        raise RuntimeError("Conta não corresponde ao login e servidor configurados.")
    if int(account.login) != 6297698 or str(account.server) != "ActivTradesMarkets-Server":
        raise RuntimeError("Bloqueio: conta diferente da ActivTrades Demo autorizada.")
    if int(account.trade_mode) != int(mt5.ACCOUNT_TRADE_MODE_DEMO):
        raise RuntimeError("Bloqueio absoluto: somente conta DEMO.")
    if int(account.margin_mode) != int(mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING):
        raise RuntimeError("A conta precisa estar em modo NETTING.")
    if not bool(getattr(account, "trade_allowed", False)) or not bool(getattr(terminal, "trade_allowed", False)):
        raise RuntimeError("Negociação algorítmica desabilitada no terminal/conta.")


def _report(api_post, command_id: str, status: str, **fields) -> None:
    api_post("/api/mt5/bridge/commands/result", {"command_id":command_id,"status":status,**fields})



def _check_filling_mode(mt5, request: dict):
    last = None
    for mode in (mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_RETURN):
        request["type_filling"] = mode
        last = mt5.order_check(request)
        if last is not None and int(getattr(last, "retcode", -1)) == 0:
            return last
    raise RuntimeError("MT5 rejeitou os modos de execução disponíveis: " + str(getattr(last, "comment", mt5.last_error())))


def poll_order_command(mt5, api_get, api_post, visible_symbols, login: int, server: str, root: Path) -> None:
    try:
        response=api_get("/api/mt5/bridge/commands/next")
        command=response.get("command")
        if not command:
            return
        command_id=str(command.get("command_id") or "")
        try:
            _validate(mt5,login,server)
            if int(command.get("account_login") or 0)!=login or command.get("server")!=server:
                raise RuntimeError("Comando não autorizado para esta conta.")
            symbol=str(command.get("symbol") or "")
            direction=str(command.get("direction") or "").upper()
            if direction not in ("CALL","PUT"):
                raise RuntimeError("Direção inválida.")
            if symbol not in visible_symbols():
                raise RuntimeError("Ativo não está habilitado no Market Watch.")
            if mt5.positions_get(symbol=symbol):
                raise RuntimeError("Já existe posição aberta neste ativo (Netting); nova entrada bloqueada.")
            info,tick=mt5.symbol_info(symbol),mt5.symbol_info_tick(symbol)
            if info is None or tick is None or not mt5.symbol_select(symbol,True):
                raise RuntimeError("Ativo sem cotação negociável.")
            if int(info.trade_mode)==int(mt5.SYMBOL_TRADE_MODE_DISABLED):
                raise RuntimeError("Ativo com negociação desabilitada.")
            volume=float(command.get("volume") or 0)
            if abs(volume-0.05)>1e-8:
                raise RuntimeError("Volume desta configuração é fixo em 0,05 lote.")
            step=float(info.volume_step or 0.01); minimum=float(info.volume_min or step); maximum=float(info.volume_max or 100)
            if volume<minimum or volume>maximum or abs(round(volume/step)*step-volume)>1e-8:
                raise RuntimeError(f"Volume 0,05 incompatível com min/step do símbolo ({minimum}/{step}).")
            is_buy=direction=="CALL"; price=float(tick.ask if is_buy else tick.bid); digits=int(info.digits)
            sl=round(float(command["stop_loss"]),digits); tp1=round(float(command["take_profit_1"]),digits); tp2=round(float(command["take_profit_2"]),digits)
            if not all(math.isfinite(v) and v>0 for v in (price,sl,tp1,tp2)):
                raise RuntimeError("Preço ou níveis inválidos.")
            if is_buy and not sl<price<tp1<tp2:
                raise RuntimeError("Plano CALL ficou inválido frente à cotação atual.")
            if not is_buy and not sl>price>tp1>tp2:
                raise RuntimeError("Plano PUT ficou inválido frente à cotação atual.")
            stop_distance=float(getattr(info,"trade_stops_level",0) or 0)*float(info.point or 0)
            if stop_distance and (abs(price-sl)<stop_distance or abs(price-tp2)<stop_distance):
                raise RuntimeError("Stop/TP abaixo da distância mínima da corretora.")
            request={"action":mt5.TRADE_ACTION_DEAL,"symbol":symbol,"volume":volume,
                "type":mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL,"price":price,
                "sl":sl,"tp":tp2,"deviation":DEVIATION,"magic":MAGIC,"comment":"PurpleSignal",
                "type_time":mt5.ORDER_TIME_GTC,"type_filling":mt5.ORDER_FILLING_IOC}
            _check_filling_mode(mt5, request)
            result=mt5.order_send(request)
            if result is None or int(result.retcode) not in (int(mt5.TRADE_RETCODE_DONE),int(mt5.TRADE_RETCODE_DONE_PARTIAL)):
                raise RuntimeError("Ordem recusada pela corretora: "+str(getattr(result,"comment",mt5.last_error())))
            positions=mt5.positions_get(symbol=symbol) or []
            position=next((p for p in positions if int(p.magic)==MAGIC),None)
            if position is None:
                raise RuntimeError("Ordem aceita, mas posição não foi localizada; confira o terminal.")
            managed=_load(root)
            managed[str(position.ticket)]={"ticket":int(position.ticket),"symbol":symbol,"direction":direction,
                "tp1":tp1,"tp2":tp2,"sl":sl,"tp1_done":False,"command_id":command_id,
                "volume_initial":float(position.volume),"created_at":datetime.now(timezone.utc).isoformat()}
            _save(root,managed)
            _report(api_post,command_id,"executed",order_ticket=int(getattr(result,"order",0) or 0),
                position_ticket=int(position.ticket),volume=float(position.volume),price=float(getattr(result,"price",price)),
                message="Ordem confirmada pela ActivTrades Demo.",
                details={"symbol":symbol,"direction":direction,"stop_loss":sl,"tp1":tp1,"tp2":tp2})
            print(f"ORDEM DEMO: {direction} {symbol} 0,05 lote; ticket {position.ticket}")
        except Exception as exc:
            print(f"Ordem {command_id} bloqueada: {exc}")
            if command_id:
                try: _report(api_post,command_id,"rejected",message=str(exc)[:450])
                except Exception as report_exc: print(f"Falha ao reportar rejeição: {report_exc}")
    except Exception as exc:
        # Falhas de rede não são convertidas em rejeição: o servidor pode não ter
        # entregado o comando, portanto o conector tenta novamente no próximo ciclo.
        print(f"Fila MT5 indisponível: {exc}")


def manage_open_positions(mt5, root: Path) -> None:
    managed=_load(root); changed=False
    positions={str(p.ticket):p for p in (mt5.positions_get() or []) if int(p.magic)==MAGIC}
    for ticket,data in list(managed.items()):
        position=positions.get(ticket)
        if position is None:
            managed.pop(ticket,None); changed=True; continue
        if data.get("tp1_done"): continue
        tick,info=mt5.symbol_info_tick(position.symbol),mt5.symbol_info(position.symbol)
        if tick is None or info is None: continue
        direction=data.get("direction"); price=float(tick.bid if direction=="CALL" else tick.ask)
        hit=price>=float(data["tp1"]) if direction=="CALL" else price<=float(data["tp1"])
        if not hit: continue
        step=float(info.volume_step or 0.01); minimum=float(info.volume_min or step)
        digits=max(0,len(f"{step:.8f}".rstrip("0").split(".")[-1]) if "." in f"{step:.8f}".rstrip("0") else 0)
        close_volume=round(math.floor((float(position.volume)*0.5)/step+1e-9)*step,digits)
        remainder=round(float(position.volume)-close_volume,digits)
        if close_volume<minimum or remainder<minimum:
            # Mantém a posição inteira protegida pelo SL e TP2 quando não for
            # possível dividir em dois volumes aceitos pelo símbolo.
            data["tp1_done"]=True; data["partial_close_skipped"]=True; changed=True
            print(f"TP1 tocado em {position.symbol}, mas volume mínimo impede parcial.")
            continue
        request={"action":mt5.TRADE_ACTION_DEAL,"symbol":position.symbol,"position":int(position.ticket),
            "volume":close_volume,"type":mt5.ORDER_TYPE_SELL if direction=="CALL" else mt5.ORDER_TYPE_BUY,
            "price":float(tick.bid if direction=="CALL" else tick.ask),"deviation":DEVIATION,
            "magic":MAGIC,"comment":"PurpleSignal TP1","type_time":mt5.ORDER_TIME_GTC,
            "type_filling":mt5.ORDER_FILLING_IOC}
        try:
            _check_filling_mode(mt5, request)
        except Exception as exc:
            print(f"Pré-validação do TP1 recusada em {position.symbol}: {exc}"); continue
        result=mt5.order_send(request)
        if result is None or int(result.retcode) not in (int(mt5.TRADE_RETCODE_DONE),int(mt5.TRADE_RETCODE_DONE_PARTIAL)):
            print(f"Fechamento parcial TP1 falhou em {position.symbol}: {getattr(result,'comment',mt5.last_error())}"); continue
        data["tp1_done"]=True; data["tp1_closed_volume"]=close_volume
        data["tp1_close_price"]=float(getattr(result,"price",price)); data["remaining_volume"]=remainder
        changed=True
        print(f"TP1: {position.symbol} fechou {close_volume:.2f}; {remainder:.2f} segue para TP2/SL.")
    if changed: _save(root,managed)
