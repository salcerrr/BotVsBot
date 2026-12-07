"""Motores UCI locales (Stockfish, Lc0/Maia, etc.) como jugadores y analizador post-partida."""
import datetime
import json
import math
import os
import shutil
import time
from pathlib import Path

import chess
import chess.engine

HERE = Path(__file__).parent
ENGINES_DIR = HERE / "engines"

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


# ---------- descubrimiento de motores ----------
def _is_executable_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if os.name == "nt":
        return path.suffix.lower() == ".exe"
    return os.access(path, os.X_OK)


def discover_engines(engines_dir=ENGINES_DIR):
    """Devuelve lista de motores UCI encontrados en engines/ y en PATH."""
    base = Path(engines_dir)
    found = []
    seen = set()

    if base.exists():
        for p in sorted(base.rglob("*")):
            if _is_executable_file(p):
                rel = str(p.relative_to(HERE)).replace("\\", "/")
                key = str(p.resolve()).lower()
                if key not in seen:
                    seen.add(key)
                    found.append({
                        "id": rel,
                        "path": str(p.resolve()),
                        "label": p.stem,
                    })

    for cmd in ("stockfish", "lc0"):
        which = shutil.which(cmd)
        if which:
            key = str(Path(which).resolve()).lower()
            if key not in seen:
                seen.add(key)
                found.append({
                    "id": cmd,
                    "path": str(Path(which).resolve()),
                    "label": f"{cmd} (PATH)",
                })

    return found


def discover_weights(engines_dir=ENGINES_DIR):
    """Archivos de pesos neuronales (.pb.gz / .onnx) para Lc0 / Maia en engines/."""
    base = Path(engines_dir)
    if not base.exists():
        return []
    weights = []
    for p in sorted(base.rglob("*")):
        name = p.name.lower()
        if p.is_file() and (name.endswith(".pb.gz") or name.endswith(".onnx")):
            weights.append(str(p.relative_to(HERE)).replace("\\", "/"))
    return weights


def resolve_engine_path(spec, engines_dir=ENGINES_DIR):
    """Resuelve un nombre/ruta de motor ('stockfish', ruta relativa o absoluta) a Path."""
    raw = str(spec or "").strip()
    engines = discover_engines(engines_dir)

    if not raw or raw.lower() in ("stockfish", "stockfish (auto)", "auto"):
        for item in engines:
            if "stockfish" in item["id"].lower() or "stockfish" in item["label"].lower():
                return Path(item["path"])
        if engines:
            return Path(engines[0]["path"])
        raise FileNotFoundError(
            "No encontré ningún motor UCI en la carpeta engines/ ni en el PATH. "
            "Descargá Stockfish y poné el ejecutable en engines/."
        )

    # Coincidencia exacta por id descubierto
    norm = raw.replace("\\", "/")
    for item in engines:
        if item["id"] == norm or item["label"].lower() == raw.lower():
            return Path(item["path"])

    cand = Path(raw)
    if not cand.is_absolute():
        cand = HERE / cand
    if cand.is_file():
        return cand.resolve()

    which = shutil.which(raw)
    if which:
        return Path(which).resolve()

    raise FileNotFoundError(f"No encontré el motor UCI '{raw}'.")


def resolve_weights_path(spec):
    raw = str(spec or "").strip()
    if not raw:
        return None
    cand = Path(raw)
    if not cand.is_absolute():
        cand = HERE / cand
    if cand.is_file():
        return str(cand.resolve())
    raise FileNotFoundError(f"No encontré el archivo de pesos '{raw}'.")


# ---------- cliente UCI como jugador ----------
def _format_score(pov_score, perspective=chess.WHITE):
    if pov_score is None:
        return "?"
    s = pov_score.pov(perspective)
    if s.is_mate():
        m = s.mate()
        return f"+M{m}" if m > 0 else f"-M{abs(m)}"
    cp = s.score()
    if cp is None:
        return "?"
    return f"{cp / 100:+.2f}"


class UCIClient:
    """Adaptador de motor UCI local (Stockfish, Lc0/Maia) con la misma interfaz que LLMClient."""

    def __init__(self, cfg, stop_event=None, on_event=None, chaos=False):
        self.cfg = cfg
        self.name = cfg.get("name", "Stockfish")
        self.model = cfg.get("model") or "stockfish (auto)"
        self.uci_elo = int(cfg.get("uci_elo") or 0)
        self.uci_time_ms = int(cfg.get("uci_time_ms") or 200)
        self.uci_depth = int(cfg.get("uci_depth") or 0)
        self.uci_nodes = int(cfg.get("uci_nodes") or 0)
        self.uci_weights = str(cfg.get("uci_weights") or "").strip()
        self.chaos = bool(chaos)
        self.stop_event = stop_event
        self.on_event = on_event
        self.last_api_retries = []
        self._engine = None
        self._engine_id = self.model
        self._resolved_path = None
        self._effective_limit_note = ""

    def _ensure_open(self):
        if self._engine is not None:
            return self._engine
        try:
            path = resolve_engine_path(self.model)
            self._resolved_path = str(path)
            eng = chess.engine.SimpleEngine.popen_uci(str(path))
        except Exception as exc:
            raise RuntimeError(f"{self.name}: no pude abrir el motor UCI ({exc})") from exc

        self._engine_id = eng.id.get("name") or path.stem
        opts = {}
        notes = []

        if self.uci_weights and "WeightsFile" in eng.options:
            try:
                opts["WeightsFile"] = resolve_weights_path(self.uci_weights)
                notes.append(f"pesos={Path(self.uci_weights).name}")
            except FileNotFoundError as exc:
                eng.quit()
                raise RuntimeError(f"{self.name}: {exc}") from exc

        if self.uci_elo > 0 and "UCI_LimitStrength" in eng.options and "UCI_Elo" in eng.options:
            elo_opt = eng.options["UCI_Elo"]
            lo = elo_opt.min if elo_opt.min is not None else 1320
            hi = elo_opt.max if elo_opt.max is not None else 3190
            clamped = max(lo, min(hi, self.uci_elo))
            opts["UCI_LimitStrength"] = True
            opts["UCI_Elo"] = clamped
            notes.append(f"Elo {clamped}")
            # Si pidieron un Elo menor al mínimo de Stockfish (ej. 800-1200), se recorta además profundidad/Skill
            if self.uci_elo < lo:
                if "Skill Level" in eng.options:
                    opts["Skill Level"] = 0
                notes.append(f"ajustado desde {self.uci_elo}")

        if opts:
            try:
                eng.configure(opts)
            except Exception as exc:
                eng.quit()
                raise RuntimeError(f"{self.name}: error configurando opciones UCI ({exc})") from exc

        self._effective_limit_note = ", ".join(notes)
        self._engine = eng
        return eng

    def close(self):
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None

    def _build_limit(self):
        kwargs = {}
        if self.uci_nodes > 0:
            kwargs["nodes"] = self.uci_nodes
        if self.uci_depth > 0:
            kwargs["depth"] = self.uci_depth
        elif self.uci_elo > 0 and self.uci_elo < 1320 and self.uci_nodes == 0:
            # Niveles principiantes debajo del mínimo UCI_Elo de Stockfish
            kwargs["depth"] = 1 if self.uci_elo <= 900 else 2
        if not kwargs:
            kwargs["time"] = max(0.01, self.uci_time_ms / 1000.0)
        return chess.engine.Limit(**kwargs)

    def _find_king_capture(self, board):
        """Si en modo caos el rey rival quedó en jaque en nuestro turno, lo captura directo."""
        opp_king = board.king(not board.turn)
        if opp_king is None:
            return None
        attackers = list(board.attackers(board.turn, opp_king))
        if not attackers:
            return None
        src = attackers[0]
        piece = board.piece_at(src)
        promo = None
        if piece and piece.piece_type == chess.PAWN and chess.square_rank(opp_king) in (0, 7):
            promo = chess.QUEEN
        return chess.Move(src, opp_king, promo)

    def _fallback_legal_reply(self, board, start, reason):
        """Respaldo seguro si una posición de Caos Total rompe los límites internos de Stockfish."""
        moves = list(board.legal_moves)
        if not moves:
            raise RuntimeError(f"{self.name}: no hay jugadas legales disponibles en esta posición de caos.")
        captures = [m for m in moves if board.is_capture(m)]
        pick = captures[0] if captures else moves[0]
        san = board.san(pick)
        elapsed_ms = round((time.monotonic() - start) * 1000)
        thoughts = f"{self._engine_id}: posición fuera de reglas para UCI ({reason}); jugada legal de respaldo {san}."
        return {
            "text": json.dumps({"thoughts": thoughts, "move": san}, ensure_ascii=False),
            "reasoning": f"UCI fallback move ({reason}): {san}",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0, "cached_tokens": 0},
            "finish_reason": "stop",
            "response_model": self._engine_id,
            "response_id": None,
            "elapsed_ms": elapsed_ms,
            "total_elapsed_ms": elapsed_ms,
            "waited_ms": 0,
            "api_attempts": 1,
            "api_retries": [],
            "request_params": {"model": self._engine_id, "uci": True, "fallback": True},
        }

    def ask_detailed(self, system, user, board=None, max_tokens=None):
        if board is None:
            raise ValueError("UCIClient necesita el tablero (board=...).")
        if self.stop_event is not None and self.stop_event.is_set():
            from llm_client import StopRequested
            raise StopRequested()

        start = time.monotonic()

        # En modo caos, si el rival dejó a su rey regalado en jaque, capturarlo directamente
        king_cap = self._find_king_capture(board)
        if king_cap is not None:
            elapsed_ms = round((time.monotonic() - start) * 1000)
            piece = board.piece_at(king_cap.from_square)
            letter = "" if (piece is None or piece.piece_type == chess.PAWN) else piece.symbol().upper()
            mv_text = f"{letter}{chess.square_name(king_cap.from_square)}x{chess.square_name(king_cap.to_square)}"
            if king_cap.promotion:
                mv_text += "=" + chess.piece_symbol(king_cap.promotion).upper()
            thoughts = f"{self._engine_id}: el rey rival quedó atacado, lo capturo directamente."
            return {
                "text": json.dumps({"thoughts": thoughts, "move": king_cap.uci()}),
                "reasoning": f"King capture detected in chaos position: {mv_text}",
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0, "cached_tokens": 0},
                "finish_reason": "stop",
                "response_model": self._engine_id,
                "response_id": None,
                "elapsed_ms": elapsed_ms,
                "total_elapsed_ms": elapsed_ms,
                "waited_ms": 0,
                "api_attempts": 1,
                "api_retries": [],
                "request_params": {"model": self._engine_id, "uci": True},
            }

        # En modo caos NO enviar el historial de jugadas (move_stack) porque las jugadas
        # ilegales hacen fallar `position startpos moves ...` en Stockfish.
        play_board = board.copy(stack=False) if self.chaos else board
        if self.chaos and not _is_uci_analyzable(play_board):
            return self._fallback_legal_reply(play_board, start, "posición no válida para UCI")

        eng = self._ensure_open()
        limit = self._build_limit()
        try:
            res = eng.play(play_board, limit, info=chess.engine.INFO_ALL)
        except Exception as exc:
            self.close()
            if self.chaos:
                return self._fallback_legal_reply(play_board, start, str(exc))
            raise RuntimeError(f"{self.name}: el motor UCI falló en esta posición ({exc})") from exc

        elapsed_ms = round((time.monotonic() - start) * 1000)
        move = res.move
        if move is None:
            raise RuntimeError(f"{self.name}: el motor UCI no devolvió ninguna jugada.")

        san = board.san(move)
        info = res.info or {}
        score_str = _format_score(info.get("score"), chess.WHITE)
        depth = info.get("depth")
        nodes = info.get("nodes")
        pv_moves = info.get("pv") or [move]
        pv_san = _pv_to_san(board, pv_moves[:6])

        parts = [self._engine_id]
        if self._effective_limit_note:
            parts.append(self._effective_limit_note)
        if depth is not None:
            parts.append(f"prof. {depth}")
        if score_str != "?":
            parts.append(f"eval {score_str}")
        thoughts = f"{' · '.join(parts)}."
        if pv_san:
            thoughts += f" Línea: {' '.join(pv_san[:5])}"

        reasoning_lines = [
            f"Engine: {self._engine_id}",
            f"Path: {self._resolved_path}",
            f"Limit: {limit}",
            f"Eval (White POV): {score_str}",
        ]
        if depth is not None:
            reasoning_lines.append(f"Depth: {depth} (seldepth {info.get('seldepth')})")
        if nodes is not None:
            reasoning_lines.append(f"Nodes: {nodes} ({info.get('nps', 0)} nps)")
        if pv_san:
            reasoning_lines.append(f"PV: {' '.join(pv_san)}")

        reply = json.dumps({"thoughts": thoughts, "move": san}, ensure_ascii=False)
        return {
            "text": reply,
            "reasoning": "\n".join(reasoning_lines),
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0, "cached_tokens": 0},
            "finish_reason": "stop",
            "response_model": self._engine_id,
            "response_id": None,
            "elapsed_ms": elapsed_ms,
            "total_elapsed_ms": elapsed_ms,
            "waited_ms": 0,
            "api_attempts": 1,
            "api_retries": [],
            "request_params": {
                "model": self._engine_id,
                "uci_elo": self.uci_elo,
                "uci_time_ms": self.uci_time_ms,
                "uci_depth": self.uci_depth,
                "uci_nodes": self.uci_nodes,
                "uci_weights": self.uci_weights,
            },
        }

    def ask(self, system, user, board=None, max_tokens=None):
        info = self.ask_detailed(system, user, board=board, max_tokens=max_tokens)
        return info["text"], info["usage"]

    def ping(self):
        try:
            self._ensure_open()
            detail = f" ({self._effective_limit_note})" if self._effective_limit_note else ""
            msg = f"Motor UCI listo: {self._engine_id}{detail}."
            return True, msg
        except RuntimeError as exc:
            return False, str(exc)
        finally:
            self.close()


# ---------- análisis post-partida estilo Chess.com / Lichess ----------
def _pv_to_san(board: chess.Board, moves):
    tmp = board.copy(stack=False)
    out = []
    for mv in moves:
        try:
            out.append(tmp.san(mv))
            tmp.push(mv)
        except Exception:
            break
    return out


def _is_uci_analyzable(board: chess.Board) -> bool:
    """True si la posición es legalmente válida para analizar con Stockfish/UCI."""
    try:
        if not board.is_valid():
            return False
        if len(board.piece_map()) > 32:
            return False
    except Exception:
        return False
    return True


def _score_to_dict(pov_score):
    """Convierte PovScore de python-chess a dict serializable desde el punto de vista de Blancas."""
    if pov_score is None:
        return {"cp": None, "mate": None, "text": "?"}
    w = pov_score.white()
    if w.is_mate():
        m = w.mate()
        return {"cp": None, "mate": m, "text": f"+M{m}" if m > 0 else f"-M{abs(m)}"}
    cp = w.score()
    if cp is None:
        return {"cp": None, "mate": None, "text": "?"}
    return {"cp": cp, "mate": None, "text": f"{cp / 100:+.2f}"}


def win_percent_white(score_dict) -> float:
    """Convierte evaluación (blancas POV) a probabilidad de victoria de Blancas (0..100).

    Usa la curva abierta de Lichess (Expected Points).
    """
    mate = score_dict.get("mate")
    if mate is not None:
        return 100.0 if mate > 0 else 0.0
    cp = score_dict.get("cp")
    if cp is None:
        return 50.0
    cp_clamped = max(-10000, min(10000, cp))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp_clamped)) - 1.0)


def win_percent_for(score_dict, color: str) -> float:
    w = win_percent_white(score_dict)
    return w if color == "white" else (100.0 - w)


def move_accuracy(win_loss: float) -> float:
    """Precisión de una jugada (0..100) según la fórmula abierta de Lichess."""
    val = 103.1668 * math.exp(-0.04354 * max(0.0, win_loss)) - 3.1669
    return max(0.0, min(100.0, val))


def _material_balance(board: chess.Board, color: bool) -> int:
    total = 0
    for sq, piece in board.piece_map().items():
        v = PIECE_VALUES.get(piece.piece_type, 0)
        total += v if piece.color == color else -v
    return total


def _cp_loss_for(before_dict, after_dict, color: str):
    """Pérdida en centipeones (acotada para ACPL), o None si hubo mate."""
    if before_dict.get("cp") is None or after_dict.get("cp") is None:
        return None
    b = max(-1000, min(1000, before_dict["cp"]))
    a = max(-1000, min(1000, after_dict["cp"]))
    diff = (b - a) if color == "white" else (a - b)
    return max(0, diff)


def _classify_move(
    *,
    is_chaos: bool,
    legal_count: int,
    played_uci: str,
    best_uci: str | None,
    win_before: float,
    win_after: float,
    win_loss: float,
    second_gap: float | None,
    mate_before_for_mover: bool,
    mate_after_for_mover: bool,
    prev_opp_was_blunder: bool,
    is_sacrifice: bool,
    ply_n: int,
) -> str:
    if is_chaos:
        return "chaos"
    if legal_count == 1:
        return "forced"

    is_best = bool(best_uci and played_uci == best_uci)
    if is_best:
        if ply_n > 6 and is_sacrifice and win_after >= 50.0 and (second_gap is None or second_gap >= 8.0):
            return "brilliant"
        if second_gap is not None and second_gap >= 15.0 and win_after >= 40.0:
            return "great"
        return "best"

    if win_loss <= 0.5:
        return "best"
    if win_loss <= 2.0:
        return "excellent"
    if win_loss <= 5.0:
        return "good"
    if mate_before_for_mover and not mate_after_for_mover and win_loss > 8.0:
        return "miss"
    if prev_opp_was_blunder and 10.0 < win_loss <= 20.0:
        return "miss"
    if win_loss <= 10.0:
        return "inaccuracy"
    if win_loss <= 20.0:
        return "mistake"
    return "blunder"


def _evaluate_fen(eng, fen: str, limit: chess.engine.Limit, multipv: int = 2):
    """Evalúa un FEN con Stockfish. Devuelve dict con eval, mejor jugada, PV y brecha multipv."""
    board = chess.Board(fen)
    if not _is_uci_analyzable(board):
        return {"evaluable": False, "reason": "posición no válida para motor UCI (caos)"}

    legal_count = board.legal_moves.count()
    if legal_count == 0:
        if board.is_checkmate():
            # Quien tiene el turno acaba de recibir mate
            mate_white = -1 if board.turn == chess.WHITE else 1
            sc = {"cp": None, "mate": mate_white, "text": "#"}
        else:
            sc = {"cp": 0, "mate": None, "text": "0.00"}
        return {
            "evaluable": True,
            "score": sc,
            "win_white": round(win_percent_white(sc), 2),
            "legal_count": 0,
            "best_uci": None,
            "best_san": None,
            "pv_san": [],
            "second_score": None,
        }

    k = min(multipv, legal_count)
    infos = eng.analyse(board, limit, multipv=k)
    if isinstance(infos, dict):
        infos = [infos]
    top = infos[0]
    sc = _score_to_dict(top.get("score"))
    pv = top.get("pv") or []
    best_move = pv[0] if pv else None
    best_san = board.san(best_move) if best_move else None
    pv_san = _pv_to_san(board, pv[:6])
    second_sc = _score_to_dict(infos[1].get("score")) if len(infos) > 1 else None

    return {
        "evaluable": True,
        "score": sc,
        "win_white": round(win_percent_white(sc), 2),
        "legal_count": legal_count,
        "best_uci": best_move.uci() if best_move else None,
        "best_san": best_san,
        "pv_san": pv_san,
        "second_score": second_sc,
    }


def analyze_game(game: dict, engine_spec="stockfish", depth: int = 12, time_ms: int = 150):
    """Analiza todas las jugadas de una partida guardada con Stockfish (estilo Chess.com/Lichess)."""
    path = resolve_engine_path(engine_spec)
    eng = chess.engine.SimpleEngine.popen_uci(str(path))
    started = time.monotonic()

    try:
        engine_name = eng.id.get("name") or path.stem
        limit = chess.engine.Limit(
            depth=max(4, min(22, int(depth))),
            time=max(0.03, min(5.0, int(time_ms) / 1000.0)),
        )

        start_fen = game["meta"].get("start_fen") or chess.STARTING_FEN
        plies = game.get("plies") or []

        # Evaluamos cada posición única: start_fen y el fen después de cada jugada
        fens = [start_fen] + [ply["fen"] for ply in plies]
        pos_evals = []
        for fen in fens:
            try:
                pos_evals.append(_evaluate_fen(eng, fen, limit, multipv=2))
            except (chess.engine.EngineError, chess.engine.EngineTerminatedError):
                pos_evals.append({"evaluable": False, "reason": "el motor UCI rechazó esta posición (caos)"})
                try:
                    eng.quit()
                except Exception:
                    pass
                eng = chess.engine.SimpleEngine.popen_uci(str(path))

        ply_results = []
        counts = {side: {} for side in ("white", "black")}
        acc_list = {"white": [], "black": []}
        cp_losses = {"white": [], "black": []}
        prev_was_blunder = False

        for i, ply in enumerate(plies):
            side = ply["color"]
            mover_color = chess.WHITE if side == "white" else chess.BLACK
            before = pos_evals[i]
            after = pos_evals[i + 1]
            is_chaos = bool(ply.get("chaos"))

            if not before["evaluable"] or not after["evaluable"]:
                entry = {
                    "n": ply["n"],
                    "color": side,
                    "evaluable": False,
                    "classification": "chaos" if is_chaos else "unrated",
                    "eval_before": before.get("score") if before["evaluable"] else None,
                    "eval_after": after.get("score") if after["evaluable"] else None,
                    "win_white_after": after.get("win_white") if after["evaluable"] else None,
                    "best_san": before.get("best_san") if before["evaluable"] else None,
                    "best_uci": before.get("best_uci") if before["evaluable"] else None,
                    "pv_san": before.get("pv_san") if before["evaluable"] else [],
                    "win_loss": None,
                    "cp_loss": None,
                    "accuracy": None,
                }
                counts[side][entry["classification"]] = counts[side].get(entry["classification"], 0) + 1
                ply_results.append(entry)
                prev_was_blunder = False
                continue

            win_before = win_percent_for(before["score"], side)
            win_after = win_percent_for(after["score"], side)
            win_loss = round(max(0.0, win_before - win_after), 2)
            cp_loss = _cp_loss_for(before["score"], after["score"], side)
            acc = round(move_accuracy(win_loss), 1)

            second_gap = None
            if before.get("second_score") is not None:
                second_win = win_percent_for(before["second_score"], side)
                second_gap = round(max(0.0, win_before - second_win), 2)

            mate_b = before["score"].get("mate")
            mate_a = after["score"].get("mate")
            mate_before_for_mover = (mate_b is not None) and ((mate_b > 0) == (side == "white"))
            mate_after_for_mover = (mate_a is not None) and ((mate_a > 0) == (side == "white"))

            # Detección simple de sacrificio para candidatas a 'brilliant'
            is_sacrifice = False
            if not is_chaos and ply.get("uci"):
                try:
                    b_before = chess.Board(ply.get("fen_before") or (start_fen if i == 0 else plies[i - 1]["fen"]))
                    b_after = chess.Board(ply["fen"])
                    mv_obj = chess.Move.from_uci(ply["uci"])
                    moved_piece = b_before.piece_at(mv_obj.from_square)
                    mat_diff = _material_balance(b_after, mover_color) - _material_balance(b_before, mover_color)
                    attacked_by_opp = bool(b_after.attackers(not mover_color, mv_obj.to_square))
                    if moved_piece and PIECE_VALUES.get(moved_piece.piece_type, 0) >= 3 and attacked_by_opp and mat_diff <= 0:
                        is_sacrifice = True
                except Exception:
                    pass

            cls = _classify_move(
                is_chaos=is_chaos,
                legal_count=before["legal_count"],
                played_uci=ply.get("uci", ""),
                best_uci=before.get("best_uci"),
                win_before=win_before,
                win_after=win_after,
                win_loss=win_loss,
                second_gap=second_gap,
                mate_before_for_mover=mate_before_for_mover,
                mate_after_for_mover=mate_after_for_mover,
                prev_opp_was_blunder=prev_was_blunder,
                is_sacrifice=is_sacrifice,
                ply_n=ply["n"],
            )

            counts[side][cls] = counts[side].get(cls, 0) + 1
            if not is_chaos:
                acc_list[side].append(acc)
                if cp_loss is not None:
                    cp_losses[side].append(cp_loss)

            ply_results.append({
                "n": ply["n"],
                "color": side,
                "evaluable": True,
                "classification": cls,
                "eval_before": before["score"],
                "eval_after": after["score"],
                "win_white_after": after["win_white"],
                "best_san": before["best_san"],
                "best_uci": before["best_uci"],
                "pv_san": before["pv_san"],
                "win_loss": win_loss,
                "cp_loss": cp_loss,
                "accuracy": acc if not is_chaos else None,
            })
            prev_was_blunder = cls in ("mistake", "blunder")

        summary = {}
        for side in ("white", "black"):
            accs = acc_list[side]
            cpls = cp_losses[side]
            summary[side] = {
                "accuracy": round(sum(accs) / len(accs), 1) if accs else None,
                "acpl": round(sum(cpls) / len(cpls), 1) if cpls else None,
                "counts": counts[side],
            }

        return {
            "engine": engine_name,
            "depth": int(depth),
            "time_ms": int(time_ms),
            "analyzed_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "duration_s": round(time.monotonic() - started, 2),
            "start_eval": pos_evals[0]["score"] if pos_evals[0]["evaluable"] else None,
            "start_win_white": pos_evals[0]["win_white"] if pos_evals[0]["evaluable"] else 50.0,
            "summary": summary,
            "plies": ply_results,
        }
    finally:
        try:
            eng.quit()
        except Exception:
            pass
