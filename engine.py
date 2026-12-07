"""Motor de partidas: corre en un hilo y expone su estado para la web."""
import copy
import datetime
import json
import threading
import time
import traceback
from pathlib import Path

import chess

from chaos import chaos_move, chaos_outcome
from llm_client import LLMClient, MockClient, StopRequested
from prompts import (
    FEED_THOUGHT_CHARS,
    build_system_prompt,
    build_user_prompt,
    parse_move,
    parse_reply_detailed,
)
from uci_engine import UCIClient

META_KEYS = (
    "provider",
    "name",
    "model",
    "base_url",
    "min_interval",
    "max_tokens",
    "reasoning_effort",
    "extra_params",
    "active_context",
    "mind_reading",
    "tell_mind_read",
    "chaos_aware",
    "uci_elo",
    "uci_time_ms",
    "uci_depth",
    "uci_nodes",
    "uci_weights",
)
CONFIG_KEYS = (
    "max_retries_per_move",
    "max_plies",
    "api_max_attempts",
    "request_timeout",
    "chaos",
    "chaos_total",
    "mock",
)
RESUMABLE = ("error", "interrupted", "stopped", "in_progress")
COLOR_OF = {"white": chess.WHITE, "black": chess.BLACK}


def _now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")


def save_game(path, game):
    path.write_text(json.dumps(game, ensure_ascii=False, indent=1), encoding="utf-8")


def board_state_info(board):
    """Foto técnica del tablero antes de jugar (tolera posiciones raras de modo caos)."""
    has_own_king = board.king(board.turn) is not None
    has_opp_king = board.king(not board.turn) is not None
    in_check = False
    legal_count = None
    if has_own_king and has_opp_king:
        try:
            in_check = board.is_check()
            legal_count = board.legal_moves.count()
        except Exception:
            legal_count = None
    return {
        "turn": "white" if board.turn == chess.WHITE else "black",
        "fullmove_number": board.fullmove_number,
        "halfmove_clock": board.halfmove_clock,
        "in_check": in_check,
        "legal_moves_count": legal_count,
        "castling_rights": board.castling_xfen(),
        "ep_square": chess.square_name(board.ep_square) if board.ep_square is not None else None,
        "white_king": chess.square_name(board.king(chess.WHITE)) if board.king(chess.WHITE) is not None else None,
        "black_king": chess.square_name(board.king(chess.BLACK)) if board.king(chess.BLACK) is not None else None,
    }


def _safe_move_flags(board, move, is_chaos):
    """Propiedades tácticas de la jugada antes de aplicarla al tablero."""
    flags = {
        "is_capture": False,
        "is_promotion": move.promotion is not None,
        "promotion": chess.piece_symbol(move.promotion).upper() if move.promotion else None,
        "is_castling": False,
        "is_en_passant": False,
    }
    if move == chess.Move.null() or move.from_square == move.to_square:
        return flags
    try:
        flags["is_capture"] = board.piece_at(move.to_square) is not None or (
            not is_chaos and board.is_en_passant(move)
        )
        if not is_chaos:
            flags["is_castling"] = board.is_castling(move)
            flags["is_en_passant"] = board.is_en_passant(move)
    except Exception:
        pass
    return flags


def count_chaos(game):
    counts = {"white": 0, "black": 0}
    for ply in game["plies"]:
        if ply.get("chaos"):
            counts[ply["color"]] += 1
    return counts


def count_attempts_by_reason(game):
    """Separa intentos fallidos por motivo: illegal, truncated, unreadable y total."""
    out = {
        k: {"white": 0, "black": 0}
        for k in ("illegal", "truncated", "unreadable", "total")
    }
    for ply in game["plies"]:
        side = ply["color"]
        for a in ply.get("attempts", []):
            reason = a.get("reason", "illegal")
            bucket = reason if reason in ("illegal", "truncated", "unreadable") else "unreadable"
            out[bucket][side] += 1
            out["total"][side] += 1
    forfeit = game["meta"].get("forfeit")
    if forfeit:
        side = forfeit["color"]
        for a in forfeit.get("attempts", []):
            reason = a.get("reason", "illegal")
            bucket = reason if reason in ("illegal", "truncated", "unreadable") else "unreadable"
            out[bucket][side] += 1
            out["total"][side] += 1
    return out


def count_illegal(game):
    return count_attempts_by_reason(game)["illegal"]


def compute_stats(game):
    """Estadísticas acumuladas por bando para análisis y bug hunting."""
    chaos_kinds = {"white": {}, "black": {}}
    tokens = {
        side: {"prompt": 0, "completion": 0, "total": 0, "reasoning": 0, "cached": 0}
        for side in ("white", "black")
    }
    api_calls = {"white": 0, "black": 0}
    api_retries = {"white": 0, "black": 0}
    elapsed_ms = {"white": 0, "black": 0}

    for ply in game["plies"]:
        side = ply["color"]
        for k in ply.get("chaos_kinds", []):
            chaos_kinds[side][k] = chaos_kinds[side].get(k, 0) + 1
        t = ply.get("tokens") or {}
        tokens[side]["prompt"] += t.get("prompt", 0)
        tokens[side]["completion"] += t.get("completion", 0)
        tokens[side]["total"] += t.get("total", t.get("prompt", 0) + t.get("completion", 0))
        tokens[side]["reasoning"] += t.get("reasoning", 0)
        tokens[side]["cached"] += t.get("cached", 0)
        attempts = ply.get("attempts", [])
        api_calls[side] += 1 + len(attempts)
        api_retries[side] += len(ply.get("api_retries", [])) + sum(
            len(a.get("api_retries", [])) for a in attempts
        )
        elapsed_ms[side] += ply.get("turn_elapsed_ms", 0)

    forfeit = game["meta"].get("forfeit")
    if forfeit:
        side = forfeit["color"]
        forfeit_ms = forfeit.get("turn_elapsed_ms")
        summed_ms = 0
        for a in forfeit.get("attempts", []):
            api_calls[side] += 1
            api_retries[side] += len(a.get("api_retries", []))
            summed_ms += a.get("total_elapsed_ms", a.get("elapsed_ms", 0))
            u = a.get("usage") or {}
            tokens[side]["prompt"] += u.get("prompt_tokens", 0)
            tokens[side]["completion"] += u.get("completion_tokens", 0)
            tokens[side]["total"] += u.get("total_tokens", 0)
            tokens[side]["reasoning"] += u.get("reasoning_tokens", 0)
            tokens[side]["cached"] += u.get("cached_tokens", 0)
        elapsed_ms[side] += forfeit_ms if forfeit_ms is not None else summed_ms

    by_reason = count_attempts_by_reason(game)
    return {
        "illegal_attempts": by_reason["illegal"],
        "truncated_attempts": by_reason["truncated"],
        "unreadable_attempts": by_reason["unreadable"],
        "invalid_attempts": by_reason["total"],
        "chaos_moves": count_chaos(game),
        "chaos_kinds": chaos_kinds,
        "tokens": tokens,
        "api_calls": api_calls,
        "api_retries": api_retries,
        "elapsed_ms": elapsed_ms,
    }


class GameRunner(threading.Thread):
    def __init__(self, cfg, keys, games_dir, mock=False, resume=None):
        """resume: None o (game_id, game_dict) de una partida guardada."""
        super().__init__(daemon=True)
        self.cfg = cfg
        self.keys = keys
        self.mock = mock
        self.games_dir = Path(games_dir)
        self.games_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.status = "starting"        # starting | running | finished
        self.thinking = None
        self.events = []
        self._event_n = 0
        self._run_started_mono = time.monotonic()
        self._prev_duration_s = 0.0

        players_meta = {side: self._meta_for(cfg["players"][side]) for side in ("white", "black")}
        game_cfg = {k: cfg.get(k) for k in CONFIG_KEYS}
        if resume is not None:
            self.game_id, self.game = resume
            meta = self.game["meta"]
            self.game.setdefault("events", [])
            self._event_n = len(self.game["events"])
            self._prev_duration_s = float(meta.get("duration_s") or 0.0)
            prev_snapshot = {
                "at_ply": len(self.game["plies"]),
                "timestamp": _now_iso(),
                "previous": {
                    "white": copy.deepcopy(meta.get("white")),
                    "black": copy.deepcopy(meta.get("black")),
                    "config": copy.deepcopy(meta.get("config")),
                    "chaos": meta.get("chaos"),
                    "chaos_total": meta.get("chaos_total"),
                    "termination": meta.get("termination"),
                    "error": meta.get("error"),
                    "duration_s": meta.get("duration_s"),
                },
                "next": {
                    "white": copy.deepcopy(players_meta["white"]),
                    "black": copy.deepcopy(players_meta["black"]),
                    "config": copy.deepcopy(game_cfg),
                },
            }
            meta.setdefault("resumes", []).append(prev_snapshot)
            meta.update(players_meta)
            meta["config"] = game_cfg
            meta["result"] = "*"
            meta["termination"] = "in_progress"
            for key in ("error", "error_traceback", "error_context", "forfeit", "stats", "finished"):
                meta.pop(key, None)
            self.game.pop("analysis", None)
        else:
            started = datetime.datetime.now()
            self.game_id = "game_" + started.strftime("%Y%m%d_%H%M%S")
            self.game = {
                "meta": {
                    **players_meta,
                    "config": game_cfg,
                    "started": started.isoformat(timespec="seconds"),
                    "start_fen": chess.STARTING_FEN,
                    "result": "*",
                    "termination": "in_progress",
                },
                "plies": [],
                "events": [],
            }
        self.path = self.games_dir / f"{self.game_id}.json"

    # ---------- utilidades ----------
    def _meta_for(self, p):
        info = {k: p.get(k) for k in META_KEYS if k in p}
        if self.mock:
            info["model"] = "mock (al azar)"
        return info

    def event(self, text):
        now = datetime.datetime.now()
        with self.lock:
            self._event_n += 1
            ev = {
                "i": self._event_n,
                "t": now.strftime("%H:%M:%S"),
                "ts": now.isoformat(timespec="seconds"),
                "text": text,
            }
            self.events.append(ev)
            self.events = self.events[-100:]
            self.game.setdefault("events", []).append(ev)
        print(text, flush=True)

    def snapshot(self, since=0, ev_since=0):
        """Estado actual para la web. Solo devuelve las jugadas nuevas desde 'since'."""
        with self.lock:
            thinking = None
            if self.thinking:
                thinking = dict(self.thinking)
                thinking["seconds"] = round(time.time() - thinking.pop("since"), 1)
            return {
                "game_id": self.game_id,
                "status": self.status,
                "stopping": self.stop_event.is_set(),
                "meta": copy.deepcopy(self.game["meta"]),
                "total_plies": len(self.game["plies"]),
                "plies": list(self.game["plies"][since:]),
                "thinking": thinking,
                "events": [e for e in self.events if e["i"] > ev_since],
            }

    # ---------- hilo ----------
    def run(self):
        meta = self.game["meta"]
        try:
            self._play()
        except Exception as exc:  # fallo inesperado del programa
            tb = traceback.format_exc()
            traceback.print_exc()
            with self.lock:
                meta["termination"] = "error"
                meta["error"] = f"Error inesperado del programa: {type(exc).__name__}: {exc}"
                meta["error_traceback"] = tb
        finally:
            with self.lock:
                self.thinking = None
                meta["finished"] = _now_iso()
                session_s = round(time.monotonic() - self._run_started_mono, 2)
                meta["duration_s"] = round(self._prev_duration_s + session_s, 2)
                meta["stats"] = compute_stats(self.game)
                self.status = "finished"
                save_game(self.path, self.game)
            print(f"Partida {self.game_id} terminada: {meta['result']} ({meta['termination']})", flush=True)

    def _play(self):
        cfg = self.cfg
        meta = self.game["meta"]
        plies = self.game["plies"]
        sides = {chess.WHITE: cfg["players"]["white"], chess.BLACK: cfg["players"]["black"]}
        retries = cfg["max_retries_per_move"]
        max_plies = cfg["max_plies"]
        chaos = bool(cfg.get("chaos"))
        chaos_total = chaos and bool(cfg.get("chaos_total"))
        meta["chaos"] = chaos
        meta["chaos_total"] = chaos_total

        clients = {}
        for color, p in sides.items():
            if self.mock:
                clients[color] = MockClient()
            elif p.get("provider") == "uci":
                clients[color] = UCIClient(
                    p,
                    stop_event=self.stop_event,
                    on_event=self.event,
                    chaos=chaos,
                )
            else:
                clients[color] = LLMClient(
                    p,
                    api_key=self.keys.get(p["provider"], ""),
                    max_api_attempts=cfg["api_max_attempts"],
                    request_timeout=cfg["request_timeout"],
                    stop_event=self.stop_event,
                    on_event=self.event,
                )

        # Reconstruye la posición (sirve tanto para una partida nueva como para reanudar)
        board = chess.Board(meta["start_fen"])
        san_history = []
        last_thought: dict[bool, str | None] = {chess.WHITE: None, chess.BLACK: None}
        # En caos total hay piezas que aparecen o desaparecen: no se puede repetir las
        # jugadas, así que al reanudar se restaura la posición desde el último FEN.
        use_last_fen = any(p.get("chaos_kinds") for p in plies)
        for ply in plies:
            if not use_last_fen:
                board.push(chess.Move.from_uci(ply["uci"]))   # sin validar: puede ser una jugada de caos
            san_history.append(ply["san"])
            last_thought[COLOR_OF[ply["color"]]] = ply.get("thoughts", "")
        if use_last_fen:
            board.set_fen(plies[-1]["fen"])

        with self.lock:
            self.status = "running"
            save_game(self.path, self.game)
        self.event(f"Partida reanudada desde la jugada {len(plies)}." if plies else "Partida iniciada.")

        current_ctx = None
        try:
            while True:
                if self.stop_event.is_set():
                    raise StopRequested()

                if chaos:
                    over = chaos_outcome(board)
                    if over is not None:
                        with self.lock:
                            meta["result"], meta["termination"] = over
                        break
                else:
                    outcome = board.outcome(claim_draw=True)
                    if outcome is not None:
                        with self.lock:
                            meta["termination"] = outcome.termination.name.lower()
                            meta["result"] = outcome.result()
                        break
                if len(plies) >= max_plies:
                    with self.lock:
                        meta["termination"] = "max_plies"
                        meta["result"] = "1/2-1/2"
                    break

                color = board.turn
                side = "white" if color == chess.WHITE else "black"
                me, opp = sides[color], sides[not color]
                client = clients[color]

                # En modo caos, un motor UCI solo juega ajedrez legal: si recibió jaque mate
                # o quedó ahogado (y no puede capturar al rey rival), la partida termina acá.
                if chaos and not self.mock and me.get("provider") == "uci":
                    opp_king = board.king(not color)
                    can_capture_king = opp_king is not None and bool(board.attackers(color, opp_king))
                    if not can_capture_king and not any(board.legal_moves):
                        with self.lock:
                            if board.is_check():
                                meta["result"] = "0-1" if color == chess.WHITE else "1-0"
                                meta["termination"] = "checkmate"
                                msg = f"{me['name']} ({side}) recibió jaque mate sin jugadas legales."
                            else:
                                meta["result"] = "1/2-1/2"
                                meta["termination"] = "stalemate"
                                msg = f"{me['name']} ({side}) quedó ahogado sin jugadas legales."
                        self.event(msg)
                        break

                being_read = bool(opp["mind_reading"] and me["tell_mind_read"])
                aware = chaos and bool(me.get("chaos_aware"))
                system = build_system_prompt(color, being_read, aware, chaos_total)
                opp_thought_fed = (
                    last_thought[not color][:FEED_THOUGHT_CHARS]
                    if (me["mind_reading"] and san_history and last_thought[not color])
                    else None
                )
                fen_before = board.fen()
                bstate = board_state_info(board)

                failed, attempts = [], []
                truncated_count, unreadable_count = 0, 0
                tokens = {"prompt": 0, "completion": 0, "total": 0, "reasoning": 0, "cached": 0}
                chosen, thoughts, chaos_note, chaos_kinds = None, "", None, []
                accepted_call, accepted_parse, accepted_user, accepted_move_text = None, None, "", None
                accepted_parse_error = None
                turn_start = time.monotonic()

                for attempt_no in range(retries + 1):
                    user = build_user_prompt(
                        board, san_history, color, me["active_context"],
                        me["mind_reading"], last_thought[not color], failed, aware, chaos_total,
                        truncated_count=truncated_count, unreadable_count=unreadable_count,
                    )
                    current_ctx = {
                        "ply_n": len(plies) + 1,
                        "side": side,
                        "player": me["name"],
                        "model": me["model"],
                        "attempt_no": attempt_no + 1,
                        "fen_before": fen_before,
                        "system_prompt": system,
                        "user_prompt": user,
                        "failed_attempts": list(failed),
                        "truncated_count": truncated_count,
                        "unreadable_count": unreadable_count,
                        "client": client,
                    }
                    with self.lock:
                        self.thinking = {"side": side, "name": me["name"],
                                         "attempt": attempt_no + 1, "since": time.time()}
                    call_info = client.ask_detailed(system, user, board=board)
                    raw = call_info["text"]
                    usage = call_info["usage"]
                    tokens["prompt"] += usage["prompt_tokens"]
                    tokens["completion"] += usage["completion_tokens"]
                    tokens["total"] += usage["total_tokens"]
                    tokens["reasoning"] += usage["reasoning_tokens"]
                    tokens["cached"] += usage["cached_tokens"]

                    attempt_thoughts, move_text, parse_info = parse_reply_detailed(raw)
                    if move_text is None:
                        is_trunc = call_info["finish_reason"] == "length"
                        reason = "truncated" if is_trunc else "unreadable"
                        label = "(cortada por límite de tokens)" if is_trunc else "(respuesta ilegible)"
                        attempts.append({
                            "attempt_no": attempt_no + 1,
                            "timestamp": _now_iso(),
                            "text": label,
                            "move_text": None,
                            "reason": reason,
                            "thoughts": attempt_thoughts,
                            "raw_reply": raw,
                            "reasoning": call_info["reasoning"],
                            "finish_reason": call_info["finish_reason"],
                            "response_model": call_info["response_model"],
                            "response_id": call_info["response_id"],
                            "elapsed_ms": call_info["elapsed_ms"],
                            "total_elapsed_ms": call_info["total_elapsed_ms"],
                            "usage": usage,
                            "parse_method": parse_info["parse_method"],
                            "json_error": parse_info["json_error"],
                            "api_retries": call_info["api_retries"],
                            "user_prompt": user,
                        })
                        if is_trunc:
                            truncated_count += 1
                        else:
                            unreadable_count += 1
                        continue
                    chosen, chaos_note, chaos_kinds = None, None, []
                    parse_error, chaos_error = None, None
                    try:
                        chosen = parse_move(board, move_text)
                    except ValueError as exc:
                        parse_error = str(exc)
                        if chaos:   # ilegal pero posible: se juega igual
                            try:
                                chosen, chaos_note, chaos_kinds = chaos_move(board, move_text, total=chaos_total)
                            except ValueError as cexc:
                                chaos_error = str(cexc)
                    if chosen is None:
                        attempts.append({
                            "attempt_no": attempt_no + 1,
                            "timestamp": _now_iso(),
                            "text": move_text,
                            "move_text": move_text,
                            "reason": "illegal",
                            "thoughts": attempt_thoughts,
                            "raw_reply": raw,
                            "reasoning": call_info["reasoning"],
                            "finish_reason": call_info["finish_reason"],
                            "response_model": call_info["response_model"],
                            "response_id": call_info["response_id"],
                            "elapsed_ms": call_info["elapsed_ms"],
                            "total_elapsed_ms": call_info["total_elapsed_ms"],
                            "usage": usage,
                            "parse_method": parse_info["parse_method"],
                            "json_error": parse_info["json_error"],
                            "parse_error": parse_error,
                            "chaos_error": chaos_error,
                            "api_retries": call_info["api_retries"],
                            "user_prompt": user,
                        })
                        if move_text not in failed:
                            failed.append(move_text)
                        continue
                    thoughts = attempt_thoughts
                    accepted_call = call_info
                    accepted_parse = parse_info
                    accepted_user = user
                    accepted_move_text = move_text
                    accepted_parse_error = parse_error
                    break

                current_ctx = None
                turn_elapsed_ms = round((time.monotonic() - turn_start) * 1000)
                n = len(plies) + 1
                if chosen is None:
                    with self.lock:
                        meta["termination"] = "forfeit"
                        meta["result"] = "0-1" if color == chess.WHITE else "1-0"
                        meta["forfeit"] = {
                            "color": side,
                            "fen_before": fen_before,
                            "board_state": bstate,
                            "system_prompt": system,
                            "turn_elapsed_ms": turn_elapsed_ms,
                            "attempts": attempts,
                        }
                    self.event(f"{me['name']} ({side}) pierde: {len(attempts)} respuestas inválidas seguidas.")
                    break

                move_flags = _safe_move_flags(board, chosen, bool(chaos_note))
                san = chaos_note if chaos_note else board.san(chosen)
                uci = chosen.uci()
                board.push(chosen)
                if board.king(board.turn) is not None and board.king(not board.turn) is not None:
                    try:
                        move_flags["gives_check"] = board.is_check()
                    except Exception:
                        move_flags["gives_check"] = False
                else:
                    move_flags["gives_check"] = False

                san_history.append(san)
                last_thought[color] = thoughts
                ply = {
                    "n": n,
                    "timestamp": _now_iso(),
                    "color": side,
                    "san": san,
                    "uci": uci,
                    "move_text": accepted_move_text,
                    "fen_before": fen_before,
                    "fen": board.fen(),
                    "board_state": bstate,
                    "move_flags": move_flags,
                    "thoughts": thoughts,
                    "reasoning": accepted_call["reasoning"],
                    "raw_reply": accepted_call["text"],
                    "parse_method": accepted_parse["parse_method"],
                    "json_error": accepted_parse["json_error"],
                    "parse_error": accepted_parse_error,
                    "finish_reason": accepted_call["finish_reason"],
                    "response_model": accepted_call["response_model"],
                    "response_id": accepted_call["response_id"],
                    "api_elapsed_ms": accepted_call["elapsed_ms"],
                    "waited_ms": accepted_call["waited_ms"],
                    "turn_elapsed_ms": turn_elapsed_ms,
                    "api_retries": accepted_call["api_retries"],
                    "usage": accepted_call["usage"],
                    "tokens": tokens,
                    "being_read": being_read,
                    "chaos_aware": aware,
                    "opponent_thought_fed": opp_thought_fed,
                    "system_prompt": system,
                    "user_prompt": accepted_user,
                    "attempts": attempts,
                }
                if chaos_note:
                    ply["chaos"] = True
                if chaos_kinds:
                    ply["chaos_kinds"] = chaos_kinds
                with self.lock:
                    plies.append(ply)
                    self.thinking = None
                    save_game(self.path, self.game)

                flag = f" [{len(attempts)} ilegal(es)]" if attempts else ""
                if chaos_note:
                    flag += " [CAOS: " + (", ".join(chaos_kinds) if chaos_kinds else "jugada ilegal jugada igual") + "]"
                print(f"{n:>3}. {me['name']} ({side}): {san}{flag}", flush=True)

        except StopRequested:
            with self.lock:
                meta["termination"] = "stopped"
            self.event("Partida detenida a mano.")
        except RuntimeError as exc:
            with self.lock:
                meta["termination"] = "error"
                meta["error"] = str(exc)
                if current_ctx is not None:
                    cli = current_ctx.pop("client", None)
                    current_ctx["api_retries"] = list(getattr(cli, "last_api_retries", []))
                    meta["error_context"] = current_ctx
            self.event(f"ERROR: {exc}")
        finally:
            for cli in clients.values():
                if hasattr(cli, "close"):
                    cli.close()