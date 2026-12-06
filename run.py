#!/usr/bin/env python3
"""Ajedrez LLM vs LLM.

Ejemplos:
    python run.py                                  # usa config.json
    python run.py --mock                           # prueba sin API (jugadores al azar)
    python run.py --swap                           # intercambia colores
    python run.py --set white.active_context=board --set black.mind_reading=true
"""
import argparse
import datetime
import json
import sys
import time
import traceback
from pathlib import Path

import chess

from engine import board_state_info, compute_stats, _safe_move_flags
from llm_client import LLMClient, MockClient
from prompts import (
    CONTEXT_LEVELS,
    FEED_THOUGHT_CHARS,
    build_system_prompt,
    build_user_prompt,
    parse_move,
    parse_reply_detailed,
)

HERE = Path(__file__).parent
PLACEHOLDER = "<!--EMBEDDED_GAME-->"
SIDES = ("white", "black")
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
)


def log(msg=""):
    print(msg, flush=True)


def load_config(path, overrides, swap):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg.setdefault("max_retries_per_move", 3)
    cfg.setdefault("max_plies", 200)

    if swap:
        players = cfg["players"]
        players["white"], players["black"] = players["black"], players["white"]

    for item in overrides:
        try:
            key, value = item.split("=", 1)
            side, field = key.split(".", 1)
            assert side in SIDES
        except (ValueError, AssertionError):
            raise SystemExit(f"--set inválido: '{item}' (formato: white.campo=valor)")
        try:
            value = json.loads(value)   # true / false / números
        except json.JSONDecodeError:
            pass                        # queda como texto (ej: board+legal)
        cfg["players"][side][field] = value

    for side in SIDES:
        p = cfg["players"][side]
        p.setdefault("active_context", "off")
        p.setdefault("mind_reading", False)
        p.setdefault("tell_mind_read", False)
        if p["active_context"] not in CONTEXT_LEVELS:
            raise SystemExit(
                f"{side}.active_context debe ser uno de {CONTEXT_LEVELS}, "
                f"no '{p['active_context']}'"
            )
    return cfg


def write_outputs(game, json_path, html_path=None):
    json_path.write_text(
        json.dumps(game, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    if html_path is not None:
        template = (HERE / "viewer.html").read_text(encoding="utf-8")
        data = json.dumps(game, ensure_ascii=False).replace("</", "<\\/")
        block = f'<script id="embedded-game" type="application/json">{data}</script>'
        html_path.write_text(template.replace(PLACEHOLDER, block), encoding="utf-8")


def count_illegal(game):
    counts = {"white": 0, "black": 0}
    for ply in game["plies"]:
        counts[ply["color"]] += len(ply["attempts"])
    forfeit = game["meta"].get("forfeit")
    if forfeit:
        counts[forfeit["color"]] += len(forfeit["attempts"])
    return counts


def play(cfg, mock, out_dir, embed):
    sides = {chess.WHITE: cfg["players"]["white"], chess.BLACK: cfg["players"]["black"]}
    clients = {c: (MockClient() if mock else LLMClient(p)) for c, p in sides.items()}
    retries = cfg["max_retries_per_move"]
    max_plies = cfg["max_plies"]

    started = datetime.datetime.now()
    stamp = started.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"game_{stamp}.json"
    html_path = out_dir / f"game_{stamp}.html" if embed else None

    board = chess.Board()
    san_history = []
    last_thought: dict[bool, str | None] = {chess.WHITE: None, chess.BLACK: None}

    def meta_for(p):
        info = {k: p[k] for k in META_KEYS if k in p}
        if mock:
            info["model"] = "mock (al azar)"
        return info

    run_started_mono = time.monotonic()
    game = {
        "meta": {
            "white": meta_for(cfg["players"]["white"]),
            "black": meta_for(cfg["players"]["black"]),
            "config": {
                "max_retries_per_move": retries,
                "max_plies": max_plies,
                "mock": bool(mock),
                "source": "cli",
            },
            "started": started.isoformat(timespec="seconds"),
            "start_fen": board.fen(),
            "result": "*",
            "termination": "in_progress",
        },
        "plies": [],
    }
    meta = game["meta"]

    log(f"Blancas: {meta['white']['name']} ({meta['white']['model']}) "
        f"| contexto={meta['white']['active_context']} "
        f"lee_pensamientos={meta['white']['mind_reading']}")
    log(f"Negras:  {meta['black']['name']} ({meta['black']['model']}) "
        f"| contexto={meta['black']['active_context']} "
        f"lee_pensamientos={meta['black']['mind_reading']}")
    log(f"Guardando en {json_path}\n")

    current_ctx = None
    try:
        while True:
            outcome = board.outcome(claim_draw=True)
            if outcome is not None:
                meta["termination"] = outcome.termination.name.lower()
                meta["result"] = outcome.result()
                break
            if len(game["plies"]) >= max_plies:
                meta["termination"] = "max_plies"
                meta["result"] = "1/2-1/2"
                break

            color = board.turn
            side = "white" if color == chess.WHITE else "black"
            me, opp = sides[color], sides[not color]
            client = clients[color]

            being_read = bool(opp["mind_reading"] and me["tell_mind_read"])
            system = build_system_prompt(color, being_read)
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
            chosen, san, thoughts = None, None, ""
            accepted_call, accepted_parse, accepted_user, accepted_move_text = None, None, "", None
            turn_start = time.monotonic()

            for attempt_no in range(retries + 1):
                user = build_user_prompt(
                    board, san_history, color, me["active_context"],
                    me["mind_reading"], last_thought[not color], failed,
                    truncated_count=truncated_count, unreadable_count=unreadable_count,
                )
                current_ctx = {
                    "ply_n": len(game["plies"]) + 1,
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
                        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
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
                try:
                    chosen = parse_move(board, move_text)
                except ValueError as exc:
                    attempts.append({
                        "attempt_no": attempt_no + 1,
                        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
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
                        "parse_error": str(exc),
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
                break

            current_ctx = None
            turn_elapsed_ms = round((time.monotonic() - turn_start) * 1000)
            n = len(game["plies"]) + 1
            if chosen is None:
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
                log(f"{n:>3}. {me['name']} ({side}) pierde: "
                    f"{len(attempts)} respuestas inválidas seguidas")
                break

            move_flags = _safe_move_flags(board, chosen, False)
            san = board.san(chosen)
            uci = chosen.uci()
            board.push(chosen)
            move_flags["gives_check"] = board.is_check()
            san_history.append(san)
            last_thought[color] = thoughts
            game["plies"].append({
                "n": n,
                "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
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
                "opponent_thought_fed": opp_thought_fed,
                "system_prompt": system,
                "user_prompt": accepted_user,
                "attempts": attempts,
            })
            write_outputs(game, json_path)   # guardado progresivo

            flag = f"  [{len(attempts)} ilegal(es)]" if attempts else ""
            log(f"{n:>3}. {me['name']} ({side}): {san}{flag}")
            if thoughts:
                log(f"       \"{thoughts}\"")

    except KeyboardInterrupt:
        meta["termination"] = "interrupted"
        log("\nInterrumpido: se guarda lo jugado hasta ahora.")
    except RuntimeError as exc:
        meta["termination"] = "error"
        meta["error"] = str(exc)
        if current_ctx is not None:
            cli = current_ctx.pop("client", None)
            current_ctx["api_retries"] = list(getattr(cli, "last_api_retries", []))
            meta["error_context"] = current_ctx
        log(f"\nERROR: {exc}\nSe guarda lo jugado hasta ahora.")
    except Exception as exc:
        meta["termination"] = "error"
        meta["error"] = f"Error inesperado del programa: {type(exc).__name__}: {exc}"
        meta["error_traceback"] = traceback.format_exc()
        raise
    finally:
        meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
        meta["duration_s"] = round(time.monotonic() - run_started_mono, 2)
        meta["stats"] = compute_stats(game)
        write_outputs(game, json_path, html_path)

    log(f"\nResultado: {meta['result']} ({meta['termination']})")
    log(f"Intentos ilegales: {meta['stats']['illegal_attempts']}")
    log(f"JSON: {json_path}")
    if html_path is not None:
        log(f"Visor: {html_path}  (abrilo con doble click)")


def main():
    parser = argparse.ArgumentParser(description="Ajedrez LLM vs LLM")
    parser.add_argument("--config", default=str(HERE / "config.json"))
    parser.add_argument("--out", default=str(HERE / "games"))
    parser.add_argument("--mock", action="store_true",
                        help="jugadores al azar, sin llamar a ninguna API")
    parser.add_argument("--swap", action="store_true",
                        help="intercambia los colores de los jugadores")
    parser.add_argument("--set", action="append", default=[], metavar="LADO.CAMPO=VALOR",
                        help="pisa un valor de la config, ej: white.mind_reading=true")
    parser.add_argument("--max-plies", type=int, help="límite de jugadas (medias jugadas)")
    parser.add_argument("--no-html", action="store_true",
                        help="no generar el HTML autocontenido")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set, args.swap)
    if args.max_plies:
        cfg["max_plies"] = args.max_plies
    play(cfg, args.mock, Path(args.out), embed=not args.no_html)


if __name__ == "__main__":
    sys.exit(main())
