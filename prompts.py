"""Arma los prompts (sin estado) y parsea las respuestas de las LLMs.

Cada turno se reconstruye el prompt completo desde cero: lo que ve cada modelo
depende solo de su configuración (active_context / mind_reading), no de ningún
historial de chat.
"""
import json
import re

import chess

CONTEXT_LEVELS = ("off", "board", "board+legal")
MAX_THOUGHT_CHARS = 280      # lo que se le pide al modelo
STORE_THOUGHT_CHARS = 500    # lo máximo que se guarda
FEED_THOUGHT_CHARS = 400     # lo máximo que se le pasa al rival (mind reading)


def build_system_prompt(color, being_read, chaos_aware=False, chaos_total=False):
    name = "White" if color == chess.WHITE else "Black"
    text = (
        f"You are playing a game of chess as {name} against another AI.\n"
        "Reply with ONLY a JSON object, no markdown and no extra text:\n"
        '{"thoughts": "<your reasoning, at most 2 short sentences>", '
        '"move": "<your move in SAN, e.g. Nf3, exd5, O-O, e8=Q>"}\n'
        f'Keep "thoughts" under {MAX_THOUGHT_CHARS} characters.'
    )
    if being_read:
        text += '\nWarning: your opponent can read your "thoughts" every turn.'
    if chaos_aware:
        text += (
            "\nCHAOS MODE is ON and you know it: the chess rules are relaxed. "
            "If you submit an illegal move it is PLAYED ANYWAY, not rejected, as long as it is "
            "physically possible: you must name a piece you really have, the destination must be "
            "on the board, and it cannot hold one of your own pieces. Pieces may move however you "
            "like (a knight can slide like a queen, a pawn can jump). You are physically allowed "
            "to ignore a check, WARNING: if your king remains attacked at the end of your turn "
            "your opponent can capture your king on the very next turn and win immediately! "
            'For an illegal move write coordinates in "move", e.g. "e2e5" (from-square then '
            "to-square, add q/r/b/n to promote). Checkmate and stalemate do NOT end the game: it "
            "ends only when a king is captured. IMPORTANT KING RULE: you CANNOT capture the "
            "opposing king with an illegal move, teleport, spawn, or castling — to capture the "
            "opposing king, a piece you already have on the board must reach the king using its "
            "normal legal chess attack (e.g. teleport or spawn a piece next to the king to "
            "threaten it, then capture it on a later turn if it stays in your line of attack). "
            "You may also play normal legal moves: you decide how much to cheat. Your opponent "
            "may or may not know about chaos mode."
        )
        if chaos_total:
            text += (
                "\nTOTAL CHAOS: reality bends for you. You can make pieces APPEAR from nothing "
                '(never a second King, and never directly on top of a king) using "@" syntax '
                'like "Q@e6", "R@d7", "N@f6" (works even if you already have that piece type), '
                'or by naming a piece you do not have like "Qe6" or "Qd1e6" (bare coordinates '
                'from an empty square like "d1e6" spawn a pawn). If you move onto one of your own '
                "pieces (never your king), that piece is deleted, as if captured. If the origin "
                "and destination are the same square you pass your turn. Castling always works "
                "(a missing rook appears, never overwriting the opposing king). The only things "
                'that still fail: an answer with no recognizable move (e.g. "resign"), a square '
                'that does not exist (e.g. "h9"), trying to spawn a second king, or trying to '
                "capture the opposing king illegally."
            )
    return text


def format_history(san_list):
    parts = []
    for i, san in enumerate(san_list):
        if i % 2 == 0:
            parts.append(f"{i // 2 + 1}. {san}")
        else:
            parts.append(san)
    return " ".join(parts)


def board_ascii(board):
    rows = []
    for rank in range(7, -1, -1):
        cells = []
        for file in range(8):
            piece = board.piece_at(chess.square(file, rank))
            cells.append(piece.symbol() if piece else ".")
        rows.append(f"{rank + 1} " + " ".join(cells))
    rows.append("  a b c d e f g h")
    return "\n".join(rows)


def _piece_label(piece, sq):
    sq_name = chess.square_name(sq)
    if piece.piece_type == chess.PAWN:
        return f"Pawn {sq_name}"
    return f"{piece.symbol().upper()}{sq_name}"


def piece_list_lines(board):
    """Lista explícita de piezas por casilla para evitar alucinaciones espaciales."""
    order = (chess.KING, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
    lines = []
    for col, label in ((chess.WHITE, "White"), (chess.BLACK, "Black")):
        majors = []
        for pt in order:
            sym = chess.piece_symbol(pt).upper()
            for sq in sorted(board.pieces(pt, col)):
                majors.append(f"{sym}{chess.square_name(sq)}")
        pawns = [chess.square_name(sq) for sq in sorted(board.pieces(chess.PAWN, col))]
        parts = ", ".join(majors) if majors else "(none)"
        pawn_str = ", ".join(pawns) if pawns else "(none)"
        lines.append(f"{label} pieces: {parts} | Pawns: {pawn_str}")
    return lines


def check_warning_line(board, color, chaos_aware=False):
    """Devuelve aviso explícito si el rey del jugador está atacado ahora mismo, o None."""
    king_sq = board.king(color)
    if king_sq is None:
        return None
    attackers = sorted(board.attackers(not color, king_sq))
    if not attackers:
        return None
    att_names = []
    for sq in attackers:
        p = board.piece_at(sq)
        if p:
            att_names.append(_piece_label(p, sq))
    k_name = chess.square_name(king_sq)
    by_str = ", ".join(att_names)
    block_note = ""
    if len(attackers) == 1:
        att_sq = attackers[0]
        att_p = board.piece_at(att_sq)
        if att_p and att_p.piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP):
            between = sorted(chess.SquareSet(chess.between(att_sq, king_sq)))
            if between:
                sq_list = ", ".join(chess.square_name(s) for s in between)
                block_note = f" (squares between attacker and king that block the check: {sq_list})"
    elif len(attackers) > 1:
        block_note = " (double check)"

    if chaos_aware:
        return (
            f"DANGER: Your King on {k_name} is IN CHECK by {by_str}{block_note}! "
            "If you leave your king attacked, your opponent will capture it next turn and win immediately."
        )
    return f"STATUS: Your King on {k_name} is IN CHECK by {by_str}{block_note}."


def attack_summary_lines(board, color):
    """Resumen factual de amenazas inmediatas (piezas propias atacadas y rivales atacadas)."""
    val_rank = {chess.KING: 6, chess.QUEEN: 5, chess.ROOK: 4, chess.BISHOP: 3, chess.KNIGHT: 2, chess.PAWN: 1}
    own_attacked = []
    opp_attacked = []

    for sq, piece in board.piece_map().items():
        if piece.color == color:
            atts = sorted(board.attackers(not color, sq))
            if atts:
                by = ", ".join(_piece_label(board.piece_at(a), a) for a in atts[:3] if board.piece_at(a))
                tag = " [IN CHECK!]" if piece.piece_type == chess.KING else ""
                own_attacked.append((val_rank[piece.piece_type], sq, f"{_piece_label(piece, sq)}{tag} (by {by})"))
        else:
            atts = sorted(board.attackers(color, sq))
            if atts:
                by = ", ".join(_piece_label(board.piece_at(a), a) for a in atts[:3] if board.piece_at(a))
                tag = " [LEGAL CAPTURE WINS!]" if piece.piece_type == chess.KING else ""
                opp_attacked.append((val_rank[piece.piece_type], sq, f"{_piece_label(piece, sq)}{tag} (with {by})"))

    own_attacked.sort(key=lambda x: (-x[0], x[1]))
    opp_attacked.sort(key=lambda x: (-x[0], x[1]))
    lines = []
    if own_attacked:
        lines.append("Your pieces under attack: " + "; ".join(x[2] for x in own_attacked[:8]))
    else:
        lines.append("Your pieces under attack: none")
    if opp_attacked:
        lines.append("Opponent pieces you attack: " + "; ".join(x[2] for x in opp_attacked[:8]))
    else:
        lines.append("Opponent pieces you attack: none")
    return lines


def build_user_prompt(board, san_history, color, active_context,
                      mind_reading, opponent_thought, failed_attempts, chaos_aware=False,
                      chaos_total=False, truncated_count=0, unreadable_count=0):
    side = "White" if color == chess.WHITE else "Black"
    lines = [f"You are {side}. It is your turn (move {board.fullmove_number})."]

    has_board = active_context in ("board", "board+legal")
    if san_history:
        lines.append(f"Opponent's last move: {san_history[-1]}")
        if mind_reading and opponent_thought:
            thought = opponent_thought[:FEED_THOUGHT_CHARS]
            lines.append(f'Opponent\'s thoughts behind that move: "{thought}"')
        if not has_board:
            lines.append(f"Moves so far: {format_history(san_history)}")
    else:
        lines.append("No moves have been played yet.")

    if has_board:
        warn = check_warning_line(board, color, chaos_aware=chaos_aware)
        if warn:
            lines.append("")
            lines.append(warn)
        lines.append("")
        lines.append("Current position is already up to date (do NOT replay the move history from move 1):")
        lines.append(f"FEN: {board.fen()}")
        lines.append("Board (uppercase = White, lowercase = Black, '.' = empty):")
        lines.append(board_ascii(board))
        lines.extend(piece_list_lines(board))
        if active_context == "board+legal":
            lines.extend(attack_summary_lines(board, color))
        if san_history:
            lines.append("")
            lines.append(f"Move history (reference only): {format_history(san_history)}")

    if active_context == "board+legal":
        legal = sorted(board.san(m) for m in board.legal_moves)
        lines.append("")
        lines.append("Legal moves: " + (", ".join(legal) if legal else "(none)"))

    if truncated_count > 0:
        lines.append("")
        lines.append(
            "IMPORTANT: Your previous attempt ran out of output tokens while thinking before "
            "producing the JSON answer. Think MUCH more briefly (a few short lines at most) "
            "and output the JSON object immediately."
        )

    if unreadable_count > 0:
        lines.append("")
        lines.append(
            "Your previous attempt did not contain a readable JSON object with a \"move\" field. "
            'Reply with ONLY valid JSON: {"thoughts": "...", "move": "..."}.'
        )

    if failed_attempts:
        lines.append("")
        if chaos_aware and chaos_total:
            lines.append(
                "These answers of yours could NOT be played even in total chaos (no recognizable "
                "move, a square that does not exist, onto your own king, or an illegal direct "
                "capture of the opposing king): "
                + ", ".join(failed_attempts) + ". Choose another move."
            )
        elif chaos_aware:
            lines.append(
                "These answers of yours could NOT be played even in chaos mode (not a piece you "
                "have, off the board, onto your own piece, or an illegal direct capture of the "
                "opposing king): " + ", ".join(failed_attempts)
                + ". Choose another move."
            )
        else:
            lines.append(
                "These answers of yours were NOT valid moves in the current position: "
                + ", ".join(failed_attempts)
                + ". Choose a different, legal move."
            )

    lines.append("")
    lines.append("Respond with the JSON object only.")
    return "\n".join(lines)


def _clip(text, limit=STORE_THOUGHT_CHARS):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if limit is None else text[:limit]


def parse_reply_detailed(raw):
    """Devuelve (thoughts, move_text, info) sin recortar pensamientos y con diagnóstico de parseo."""
    cleaned = re.sub(r"```(?:json)?", "", raw or "").strip()
    json_error = None

    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                move = data.get("move")
                if isinstance(move, str) and move.strip():
                    return _clip(data.get("thoughts", ""), limit=None), move.strip(), {
                        "parse_method": "json",
                        "json_error": None,
                    }
                json_error = "JSON válido sin campo 'move' de texto no vacío"
        except json.JSONDecodeError as exc:
            json_error = str(exc)

    # Plan B para modelos que rompen el JSON
    move_match = re.search(r'"move"\s*:\s*"([^"]+)"', cleaned)
    if move_match:
        thought_match = re.search(
            r'"thoughts"\s*:\s*"(.*?)"\s*(?:,|\})', cleaned, re.DOTALL
        )
        thoughts = thought_match.group(1) if thought_match else ""
        return _clip(thoughts, limit=None), move_match.group(1).strip(), {
            "parse_method": "regex_fallback",
            "json_error": json_error,
        }

    return _clip(cleaned, limit=None), None, {
        "parse_method": "failed",
        "json_error": json_error,
    }


def parse_reply(raw):
    """Devuelve (thoughts, move_text). move_text es None si no se pudo leer."""
    thoughts, move_text, _ = parse_reply_detailed(raw)
    return thoughts, move_text


_UCI_SHAPE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")


def parse_move(board, text):
    """Convierte el texto del modelo en un chess.Move legal.

    Acepta SAN (Nf3, O-O, e8=Q) y como plan B UCI (g1f3).
    Lanza ValueError si no es una jugada legal.
    """
    t = text.strip()
    t = re.sub(r"^\d+\.+\s*", "", t)           # "12. Nf3" o "12... Nf3"
    t = t.replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    try:
        return board.parse_san(t)
    except ValueError as san_exc:
        low = t.lower()
        try:
            return board.parse_uci(low)
        except ValueError as uci_exc:
            if _UCI_SHAPE.match(low):
                raise uci_exc from None
            raise san_exc from None