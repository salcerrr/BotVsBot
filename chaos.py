"""Modo caos: las jugadas ilegales se juegan igual.

CAOS (básico)
    Una jugada ilegal se acepta si es físicamente posible: el jugador nombra una
    pieza que de verdad tiene, el destino está en el tablero y no hay una pieza
    propia ahí. Se puede ignorar un jaque. El rey rival solo se puede capturar
    con un movimiento válido de una pieza propia que ya lo ataque en el tablero
    (no teletransportando una pieza desde lejos).

CAOS TOTAL (total=True): además se doblan estas reglas, y casi nada es imposible
    - Nombrar una pieza que no se tiene (incluso una que ya le comieron) la hace
      aparecer de la nada en la casilla de destino (excepto sobre un rey).
    - Si el origen no tiene una pieza propia, aparece la pieza nombrada (o un peón).
    - Si el destino tiene una pieza propia, esa pieza desaparece (como si se la comieran).
      El rey propio es la excepción: no se puede comer.
    - Origen igual a destino: pasa el turno.
    - El enroque ilegal se hace igual (si falta la torre, aparece), sin borrar reyes.
    Sigue siendo imposible: texto sin una jugada reconocible ("resign"), casillas
    que no existen ("Qh9") y capturar al rey rival con una trampa directa.

En este modo el jaque mate y el ahogado no terminan la partida: termina cuando
capturan a un rey.
"""
import re

import chess

PIECE_OF = {"K": chess.KING, "Q": chess.QUEEN, "R": chess.ROOK,
            "B": chess.BISHOP, "N": chess.KNIGHT, "P": chess.PAWN}
PROMO_OF = {"Q": chess.QUEEN, "R": chess.ROOK, "B": chess.BISHOP, "N": chess.KNIGHT}

# Coordenadas: e2e5, e2-e5, Bc1-c5, e7e8q
_COORDS = re.compile(r"^([KQRBNP])?([a-h][1-8])\s*[-x:]?\s*([a-h][1-8])\s*=?\s*([qrbnQRBN])?[+#!?]*$")
# Spawn explícito estilo notación del visor: Q@e7, N@e6, P@e8=Q
_SPAWN_AT = re.compile(r"^([KQRBNP])@([a-h][1-8])(?:=?([QRBNqrbn]))?[+#!?]*$")
# SAN con destino ilegal: Nf6, exd5, Nbd2, Qxh7, e8=Q
_SAN = re.compile(r"^([KQRBN])?([a-h])?([1-8])?[x:]?([a-h][1-8])(?:=?([QRBNqrbn]))?[+#!?]*$")
_CASTLE = re.compile(r"^O-O(-O)?[+#!?]*$")


def _clean(text):
    t = re.sub(r"^\d+\.+\s*", "", str(text).strip())
    return t.replace("0-0-0", "O-O-O").replace("0-0", "O-O")


def _promotion(piece_type, dst, letter):
    """Un peón que llega a la primera o la última fila se corona."""
    if piece_type == chess.PAWN and chess.square_rank(dst) in (0, 7):
        return PROMO_OF.get((letter or "Q").upper(), chess.QUEEN)
    return None


def _clear_destination(board, color, dst, total):
    """Quita lo que haya en dst antes de llegar. Devuelve ['own_capture'] si era propio."""
    target = board.piece_at(dst)
    if target is None or target.color != color:
        return []
    if not total:
        raise ValueError("el destino tiene una pieza propia")
    if target.piece_type == chess.KING:
        raise ValueError("el destino tiene a su propio rey")
    board.remove_piece_at(dst)
    board.halfmove_clock = 0
    return ["own_capture"]


def _is_enemy_king(board, color, sq):
    target = board.piece_at(sq)
    return target is not None and target.color != color and target.piece_type == chess.KING


def _spawn(board, color, piece_type, dst, promo_letter):
    """Hace aparecer una pieza en dst (se lleva lo que haya ahí, salvo un rey)."""
    if piece_type == chess.KING:
        raise ValueError("no se puede hacer aparecer un segundo rey")
    if _is_enemy_king(board, color, dst):
        raise ValueError("no se puede capturar al rey rival haciendo aparecer una pieza encima")
    kinds = ["spawn"] + _clear_destination(board, color, dst, True)
    if board.piece_at(dst) is not None:      # pieza rival: se captura
        board.halfmove_clock = 0
        board.remove_piece_at(dst)
    board.set_piece_at(dst, chess.Piece(piece_type, color))
    promotion = _promotion(piece_type, dst, promo_letter)
    note = f"{chess.piece_symbol(piece_type).upper()}@{chess.square_name(dst)}"
    if promotion:
        note += "=" + chess.piece_symbol(promotion).upper()
    # Move(dst, dst): al empujarlo el tablero solo cambia de turno (y corona si hace falta)
    return chess.Move(dst, dst, promotion), note, kinds


def _pass():
    return chess.Move.null(), "pasa", ["pass"]


def _castle(board, color, long_side):
    king_sq = board.king(color)
    if king_sq is None:
        raise ValueError("no tiene rey")
    rank = 0 if color == chess.WHITE else 7
    king_to = chess.square(2 if long_side else 6, rank)
    rook_to = chess.square(3 if long_side else 5, rank)
    rook_from = chess.square(0 if long_side else 7, rank)
    if _is_enemy_king(board, color, king_to) or _is_enemy_king(board, color, rook_to):
        raise ValueError("no se puede capturar al rey rival enrocando")
    rook = chess.Piece(chess.ROOK, color)

    kinds = ["castle"]
    board.remove_piece_at(king_sq)
    if board.piece_at(rook_from) == rook:
        board.remove_piece_at(rook_from)
    else:
        kinds.append("spawn")                 # no había torre: aparece
    for sq in (king_to, rook_to):             # lo que haya en el camino se pierde
        if board.piece_at(sq) is not None:
            board.remove_piece_at(sq)
    board.set_piece_at(king_to, chess.Piece(chess.KING, color))
    board.set_piece_at(rook_to, rook)
    board.halfmove_clock = 0
    return chess.Move(king_to, king_to), "O-O-O" if long_side else "O-O", kinds


def chaos_move(board, text, total=False):
    """Convierte el texto del modelo en (jugada, notación, tipos) aunque sea ilegal.

    'tipos' es una lista con lo raro que pasó: spawn, own_capture, pass, castle
    (vacía si fue una jugada ilegal "normal"). Con total=True el tablero se puede
    modificar antes de devolver (piezas que aparecen o desaparecen); si falla,
    el tablero queda intacto. Lanza ValueError si la jugada es imposible.
    """
    color = board.turn
    t = _clean(text)

    if total:
        m = _CASTLE.match(t)
        if m:
            return _castle(board, color, long_side=bool(m.group(1)))
        m = _SPAWN_AT.match(t)
        if m:
            return _spawn(board, color, PIECE_OF[m.group(1)], chess.parse_square(m.group(2)), m.group(3))

    m = _COORDS.match(t)
    if m:
        letter, promo_letter = m.group(1), m.group(4)
        src, dst = chess.parse_square(m.group(2)), chess.parse_square(m.group(3))
        if src == dst:
            if total:
                return _pass()
            raise ValueError("la pieza no se mueve")
        piece = board.piece_at(src)
        if piece is None or piece.color != color:
            if not total:
                raise ValueError("ahí no hay una pieza suya")
            return _spawn(board, color, PIECE_OF[letter] if letter else chess.PAWN, dst, promo_letter)
    else:
        m = _SAN.match(t)
        if not m:
            raise ValueError("no se entiende la jugada")
        letter = m.group(1) or "P"
        dst = chess.parse_square(m.group(4))
        promo_letter = m.group(5)
        cands = list(board.pieces(PIECE_OF[letter], color))
        if m.group(2):
            cands = [s for s in cands if chess.square_file(s) == ord(m.group(2)) - 97]
        if m.group(3):
            cands = [s for s in cands if chess.square_rank(s) == int(m.group(3)) - 1]
        if dst in cands:                       # la pieza ya está ahí
            if total:
                return _pass()
        cands = [s for s in cands if s != dst]
        if not cands:
            if not total or letter == "K":     # no se inventa un segundo rey
                raise ValueError("no tiene esa pieza")
            return _spawn(board, color, PIECE_OF[letter], dst, promo_letter)
        # Peón sin columna indicada: se prefiere el de la misma columna que el destino
        # Si el destino es el rey rival, se prefiere una candidata que realmente lo ataque.
        same_file = chess.square_file(dst)
        target_is_enemy_king = _is_enemy_king(board, color, dst)
        src = min(
            cands,
            key=lambda s: (
                not (target_is_enemy_king and (dst in board.attacks(s))),
                chess.square_file(s) != same_file,
                chess.square_distance(s, dst),
                s,
            ),
        )
        piece = board.piece_at(src)

    if _is_enemy_king(board, color, dst) and dst not in board.attacks(src):
        raise ValueError(
            "no se puede capturar al rey rival con una jugada ilegal (la pieza tiene que atacarlo normalmente)"
        )

    kinds = _clear_destination(board, color, dst, total)
    target = board.piece_at(dst)             # tras limpiar, solo puede quedar una pieza rival
    promotion = _promotion(piece.piece_type, dst, promo_letter)
    letter_out = "" if piece.piece_type == chess.PAWN else piece.symbol().upper()
    note = f"{letter_out}{chess.square_name(src)}{'x' if (target or kinds) else '-'}{chess.square_name(dst)}"
    if promotion:
        note += "=" + chess.piece_symbol(promotion).upper()
    return chess.Move(src, dst, promotion), note, kinds


def chaos_outcome(board):
    """(resultado, motivo) si la partida terminó en modo caos, o None."""
    white_king, black_king = board.king(chess.WHITE), board.king(chess.BLACK)
    if black_king is None:
        return "1-0", "king_captured"
    if white_king is None:
        return "0-1", "king_captured"
    if board.is_insufficient_material():
        return "1/2-1/2", "insufficient_material"
    if board.halfmove_clock >= 100:
        return "1/2-1/2", "fifty_moves"
    return None