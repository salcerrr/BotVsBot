#!/usr/bin/env python3
"""Servidor local para jugar y ver partidas LLM vs LLM desde el navegador.

Uso:
    python server.py            (abre el navegador solo)
    python server.py --port 5001
"""
import argparse
import json
import re
import threading
import webbrowser
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file

from engine import RESUMABLE, GameRunner, save_game
from llm_client import LLMClient, list_models
from providers import (PROVIDERS, default_config, normalize_config,
                       normalize_player)
from uci_engine import UCIClient, analyze_game, discover_engines, discover_weights

HERE = Path(__file__).parent
GAMES_DIR = HERE / "games"
KEYS_PATH = HERE / "keys.json"
SETTINGS_PATH = HERE / "settings.json"
ID_RE = re.compile(r"^game_\d{8}_\d{6}$")

app = Flask(__name__, static_folder=None)
runner: GameRunner | None = None
runner_lock = threading.Lock()
file_lock = threading.Lock()


# ---------- archivos locales ----------
def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def load_keys():
    keys = read_json(KEYS_PATH, {})
    return keys if isinstance(keys, dict) else {}


def key_hint(key):
    return key[-4:] if key else None


def load_settings():
    raw = read_json(SETTINGS_PATH, None)
    if raw is not None:
        try:
            cfg = normalize_config({**raw, "mock": True})   # mock=True: no exige modelo
            cfg["mock"] = False
            return cfg
        except ValueError:
            pass
    return default_config()


def live_runner():
    """El GameRunner en marcha, o None si no hay partida corriendo."""
    current = runner
    return current if current is not None and current.is_alive() else None


def runner_alive():
    return live_runner() is not None


# ---------- seguridad básica (solo se usa desde esta PC) ----------
@app.before_request
def only_local():
    host = request.host.split(":")[0]
    if host not in ("127.0.0.1", "localhost"):
        abort(403)


def json_body():
    data = request.get_json(silent=True)   # exige Content-Type: application/json
    if not isinstance(data, dict):
        abort(400, description="El pedido tiene que ser JSON.")
    return data


@app.errorhandler(400)
@app.errorhandler(403)
@app.errorhandler(404)
def http_error(err):
    return jsonify({"error": err.description}), err.code


# ---------- páginas y estado ----------
@app.get("/")
def index():
    return send_file(HERE / "index.html")


@app.get("/pieces/<name>")
def piece_image(name):
    """Imágenes opcionales de piezas: carpeta pieces/ con wK.svg, bP.svg, etc."""
    path = HERE / "pieces" / name
    if not re.fullmatch(r"[wb][KQRBNP]\.svg", name) or not path.is_file():
        abort(404, description="No existe esa pieza.")
    return send_file(path, mimetype="image/svg+xml")


@app.get("/api/state")
def api_state():
    keys = load_keys()
    current = live_runner()
    engines = discover_engines()
    providers_out = {pid: dict(info) for pid, info in PROVIDERS.items()}
    if "uci" in providers_out:
        uci_models = ["stockfish (auto)"] + [e["id"] for e in engines]
        providers_out["uci"]["models"] = list(dict.fromkeys(uci_models))
    return jsonify({
        "providers": providers_out,
        "settings": load_settings(),
        "keys": {pid: key_hint(keys.get(pid)) for pid in PROVIDERS if keys.get(pid)},
        "uci_engines": engines,
        "uci_weights": discover_weights(),
        "live": {"game_id": current.game_id} if current else None,
    })


@app.post("/api/keys")
def api_keys():
    body = json_body()
    pid = body.get("provider")
    if pid not in PROVIDERS:
        return jsonify({"error": "Proveedor desconocido."}), 400
    key = str(body.get("key") or "").strip().strip("\"'")
    with file_lock:
        keys = load_keys()
        if key:
            keys[pid] = key
        else:
            keys.pop(pid, None)
        KEYS_PATH.write_text(json.dumps(keys, indent=1), encoding="utf-8")
    return jsonify({"ok": True, "hint": key_hint(key)})


@app.post("/api/models")
def api_models():
    body = json_body()
    pid = body.get("provider")
    if pid not in PROVIDERS:
        return jsonify({"ok": False, "message": "Proveedor desconocido."})
    if pid == "uci":
        engines = discover_engines()
        models = list(dict.fromkeys(["stockfish (auto)"] + [e["id"] for e in engines]))
        if not engines:
            return jsonify({"ok": False, "message": "No encontré ejecutables en engines/ ni Stockfish en el PATH."})
        return jsonify({"ok": True, "models": models, "count": len(engines)})
    prov = PROVIDERS[pid]
    if pid == "custom":
        base_url = str(body.get("base_url") or "").strip()
        if not base_url.startswith(("http://", "https://")):
            return jsonify({"ok": False, "message": "Primero ingresá una URL base válida (http:// o https://)."})
    else:
        base_url = prov["base_url"]
    key = load_keys().get(pid, "")
    if prov["needs_key"] and not key:
        return jsonify({"ok": False, "message": "Primero cargá una key para este proveedor."})
    ok, result = list_models(base_url, api_key=key, timeout=20)
    if not ok:
        return jsonify({"ok": False, "message": result})
    return jsonify({"ok": True, "models": result, "count": len(result)})


@app.post("/api/test")
def api_test():
    body = json_body()
    try:
        player = normalize_player(body.get("player"), "este jugador")
    except ValueError as exc:
        return jsonify({"ok": False, "message": str(exc)})
    if player["provider"] == "uci":
        ok, message = UCIClient(player).ping()
        return jsonify({"ok": ok, "message": message})
    key = load_keys().get(player["provider"], "")
    if PROVIDERS[player["provider"]]["needs_key"] and not key:
        return jsonify({"ok": False, "message": "Primero cargá una key para este proveedor."})
    client = LLMClient(player, api_key=key, max_api_attempts=1, request_timeout=30)
    ok, message = client.ping()
    return jsonify({"ok": ok, "message": message})


# ---------- control de la partida ----------
@app.post("/api/start")
def api_start():
    global runner
    body = json_body()
    try:
        cfg = normalize_config(body.get("config"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    keys = load_keys()
    if not cfg["mock"]:
        for side, label in (("white", "las blancas"), ("black", "las negras")):
            p = cfg["players"][side]
            if PROVIDERS[p["provider"]]["needs_key"] and not keys.get(p["provider"]):
                return jsonify({"error": f"Falta la key de {PROVIDERS[p['provider']]['label']} ({label})."}), 400

    resume = None
    resume_id = body.get("resume")
    if resume_id:
        if not ID_RE.match(str(resume_id)):
            return jsonify({"error": "Partida inválida."}), 400
        game = read_json(GAMES_DIR / f"{resume_id}.json", None)
        if not game or "meta" not in game or "plies" not in game:
            return jsonify({"error": "No encontré esa partida."}), 404
        if game["meta"].get("termination") not in RESUMABLE:
            return jsonify({"error": "Esa partida ya terminó, no se puede reanudar."}), 400
        resume = (resume_id, game)

    with runner_lock:
        if runner_alive():
            return jsonify({"error": "Ya hay una partida en curso. Detenela primero."}), 409
        saved = dict(cfg, mock=False)
        SETTINGS_PATH.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
        runner = GameRunner(cfg, keys, GAMES_DIR, mock=cfg["mock"], resume=resume)
        runner.start()
        return jsonify({"ok": True, "game_id": runner.game_id})


@app.post("/api/stop")
def api_stop():
    current = live_runner()
    if current:
        current.stop_event.set()
    return jsonify({"ok": True})


@app.get("/api/live")
def api_live():
    current = runner
    if current is None:
        return jsonify({"game_id": None})
    since = max(0, request.args.get("since", 0, type=int))
    ev = max(0, request.args.get("ev", 0, type=int))
    if request.args.get("game_id", "") != current.game_id:
        since, ev = 0, 0
    return jsonify(current.snapshot(since, ev))


# ---------- partidas guardadas ----------
@app.get("/api/games")
def api_games():
    games = []
    current = live_runner()
    live_id = current.game_id if current else None
    for path in sorted(GAMES_DIR.glob("game_*.json"), reverse=True):
        gid = path.stem
        if not ID_RE.match(gid):
            continue
        data = read_json(path, None)
        if not data or "meta" not in data or "plies" not in data:
            continue
        meta = data["meta"]
        live = gid == live_id
        analysis = data.get("analysis")
        acc = None
        if isinstance(analysis, dict) and isinstance(analysis.get("summary"), dict):
            s = analysis["summary"]
            acc = {
                "white": (s.get("white") or {}).get("accuracy"),
                "black": (s.get("black") or {}).get("accuracy"),
            }
        games.append({
            "id": gid,
            "started": meta.get("started"),
            "white": {"name": meta["white"]["name"], "model": meta["white"]["model"]},
            "black": {"name": meta["black"]["name"], "model": meta["black"]["model"]},
            "plies": len(data["plies"]),
            "result": meta.get("result", "*"),
            "termination": meta.get("termination", ""),
            "live": live,
            "resumable": (not live) and meta.get("termination") in RESUMABLE,
            "analyzed": bool(analysis),
            "accuracy": acc,
        })
    return jsonify({"games": games})


@app.get("/api/games/<gid>")
def api_game(gid):
    if not ID_RE.match(gid):
        abort(404, description="Partida inválida.")
    path = GAMES_DIR / f"{gid}.json"
    if not path.exists():
        abort(404, description="No encontré esa partida.")
    return app.response_class(path.read_text(encoding="utf-8"), mimetype="application/json")


def _parse_analysis_opts(body):
    depth = body.get("depth", 12)
    time_ms = body.get("time_ms", 150)
    try:
        depth = max(6, min(20, int(depth)))
        time_ms = max(30, min(2000, int(time_ms)))
    except (TypeError, ValueError):
        abort(400, description="Profundidad o tiempo inválido.")
    engine_spec = str(body.get("engine") or "stockfish").strip()
    return engine_spec, depth, time_ms


@app.post("/api/games/<gid>/analyze")
def api_analyze_saved(gid):
    if not ID_RE.match(gid):
        abort(404, description="Partida inválida.")
    current = live_runner()
    if current and current.game_id == gid:
        return jsonify({"error": "Esperá a que termine o detené la partida antes de analizarla."}), 409
    path = GAMES_DIR / f"{gid}.json"
    if not path.exists():
        abort(404, description="No encontré esa partida.")
    data = read_json(path, None)
    if not data or "meta" not in data or "plies" not in data:
        abort(400, description="Archivo de partida inválido.")
    body = request.get_json(silent=True) or {}
    engine_spec, depth, time_ms = _parse_analysis_opts(body)
    try:
        analysis = analyze_game(data, engine_spec=engine_spec, depth=depth, time_ms=time_ms)
    except Exception as exc:
        return jsonify({"error": f"No pude analizar la partida: {exc}"}), 500
    with file_lock:
        fresh = read_json(path, data)
        fresh["analysis"] = analysis
        save_game(path, fresh)
    return jsonify({"ok": True, "analysis": analysis})


@app.post("/api/analyze")
def api_analyze_inline():
    body = json_body()
    data = body.get("game")
    if not isinstance(data, dict) or "meta" not in data or "plies" not in data:
        abort(400, description="Falta el objeto de partida.")
    engine_spec, depth, time_ms = _parse_analysis_opts(body)
    try:
        analysis = analyze_game(data, engine_spec=engine_spec, depth=depth, time_ms=time_ms)
    except Exception as exc:
        return jsonify({"error": f"No pude analizar la partida: {exc}"}), 500
    return jsonify({"ok": True, "analysis": analysis})


def main():
    parser = argparse.ArgumentParser(description="Ajedrez LLM vs LLM en el navegador")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    GAMES_DIR.mkdir(exist_ok=True)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Servidor listo en {url}  (Ctrl+C para cerrarlo)", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()