"""Proveedores de LLM preconfigurados y validación de la configuración."""
from prompts import CONTEXT_LEVELS

PROVIDERS = {
    "gemini": {
        "label": "Google Gemini (AI Studio)",
        "short": "Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-3.8-flash",
        "models": ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-4-hydrogen", "gemini-4-neon", "gemini-flash-latest"],
        "model_hint": "",
        "needs_key": True,
        "min_interval": 5,
        "reasoning_effort": "low",
        "key_url": "https://aistudio.google.com/apikey",
    },
    "groq": {
        "label": "Groq",
        "short": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b",
        "models": ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
        "model_hint": "",
        "needs_key": True,
        "min_interval": 2.5,
        "reasoning_effort": "low",
        "key_url": "https://console.groq.com/keys",
    },
    "openrouter": {
        "label": "OpenRouter",
        "short": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "",
        "models": [],
        "model_hint": "elegí un modelo con sufijo :free",
        "needs_key": True,
        "min_interval": 3,
        "reasoning_effort": "",
        "key_url": "https://openrouter.ai/keys",
    },
    "ollama": {
        "label": "Ollama (en tu PC, sin key)",
        "short": "Ollama",
        "base_url": "http://localhost:11434/v1",
        "model": "",
        "models": [],
        "model_hint": "ej: llama3.1",
        "needs_key": False,
        "min_interval": 0,
        "reasoning_effort": "",
        "key_url": "",
    },
    "uci": {
        "label": "Motor de ajedrez UCI (Stockfish / Maia local)",
        "short": "Stockfish",
        "base_url": "",
        "model": "stockfish (auto)",
        "models": ["stockfish (auto)"],
        "model_hint": "stockfish (auto) o ruta al .exe",
        "needs_key": False,
        "min_interval": 0,
        "reasoning_effort": "",
        "key_url": "",
        "is_uci": True,
    },
    "custom": {
        "label": "Otro (compatible con OpenAI)",
        "short": "Modelo",
        "base_url": "",
        "model": "",
        "models": [],
        "model_hint": "nombre del modelo",
        "needs_key": True,
        "min_interval": 2,
        "reasoning_effort": "",
        "key_url": "",
    },
}

EFFORTS = ("", "low", "medium", "high")


def default_player(provider_id):
    p = PROVIDERS[provider_id]
    return {
        "provider": provider_id,
        "name": p["short"],
        "model": p["model"],
        "base_url": p["base_url"],
        "min_interval": p["min_interval"],
        "max_tokens": 4096,
        "reasoning_effort": p["reasoning_effort"],
        "active_context": "off",
        "mind_reading": False,
        "tell_mind_read": False,
        "chaos_aware": False,
        "uci_elo": 1500,
        "uci_time_ms": 200,
        "uci_depth": 0,
        "uci_nodes": 0,
        "uci_weights": "",
    }


def default_config():
    return {
        "max_retries_per_move": 3,
        "max_plies": 200,
        "api_max_attempts": 6,
        "request_timeout": 60,
        "chaos": False,
        "chaos_total": False,
        "mock": False,
        "players": {
            "white": default_player("gemini"),
            "black": default_player("groq"),
        },
    }


def _int(value):
    return int(float(value))


def _number(raw, label, default, lo, hi, cast):
    value = default if raw in (None, "") else raw
    try:
        value = cast(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{label}' tiene que ser un número.")
    if not lo <= value <= hi:
        raise ValueError(f"'{label}' tiene que estar entre {lo} y {hi}.")
    return value


def normalize_player(raw, side_label, require_model=True):
    if not isinstance(raw, dict):
        raise ValueError(f"Falta la configuración de las {side_label}.")
    pid = raw.get("provider")
    if pid not in PROVIDERS:
        raise ValueError(f"Proveedor desconocido en las {side_label}.")
    prov = PROVIDERS[pid]

    name = str(raw.get("name") or "").strip()[:24] or prov["short"]
    model = str(raw.get("model") or "").strip()
    if require_model and not model:
        raise ValueError(f"Falta el modelo de {name} ({side_label}).")

    if pid == "custom":
        base_url = str(raw.get("base_url") or "").strip()
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"La URL base de {name} ({side_label}) tiene que empezar con http:// o https://")
    else:
        base_url = prov["base_url"]

    effort = str(raw.get("reasoning_effort") or "")
    if effort not in EFFORTS:
        raise ValueError(f"Esfuerzo de razonamiento inválido en las {side_label}.")

    context = raw.get("active_context", "off")
    if context not in CONTEXT_LEVELS:
        raise ValueError(f"Contexto del tablero inválido en las {side_label}.")

    player = {
        "provider": pid,
        "name": name,
        "model": model,
        "base_url": base_url,
        "min_interval": _number(raw.get("min_interval"), "Espera mínima entre pedidos", prov["min_interval"], 0, 120, float),
        "max_tokens": _number(raw.get("max_tokens"), "Tokens máximos por respuesta", 4096, 64, 16000, _int),
        "reasoning_effort": effort,
        "active_context": context,
        "mind_reading": bool(raw.get("mind_reading")),
        "tell_mind_read": bool(raw.get("tell_mind_read")),
        "chaos_aware": bool(raw.get("chaos_aware")),
    }
    if pid == "uci":
        elo_raw = raw.get("uci_elo")
        if elo_raw in (None, "", 0, "0"):
            uci_elo = 0
        else:
            uci_elo = _number(elo_raw, "Elo del motor UCI", 1500, 600, 3190, _int)
        player["uci_elo"] = uci_elo
        player["uci_time_ms"] = _number(raw.get("uci_time_ms"), "Tiempo por jugada (ms)", 200, 10, 10000, _int)
        player["uci_depth"] = _number(raw.get("uci_depth"), "Profundidad máxima", 0, 0, 25, _int)
        player["uci_nodes"] = _number(raw.get("uci_nodes"), "Límite de nodos", 0, 0, 10000000, _int)
        player["uci_weights"] = str(raw.get("uci_weights") or "").strip()
    return player


def normalize_config(raw):
    """Valida y completa la configuración. Lanza ValueError con un mensaje legible."""
    if not isinstance(raw, dict):
        raise ValueError("Configuración inválida.")
    mock = bool(raw.get("mock"))
    players_raw = raw.get("players") or {}
    cfg = {
        "max_retries_per_move": _number(raw.get("max_retries_per_move"), "Reintentos por jugada ilegal", 3, 0, 10, _int),
        "max_plies": _number(raw.get("max_plies"), "Límite de jugadas", 200, 2, 1000, _int),
        "api_max_attempts": _number(raw.get("api_max_attempts"), "Intentos ante errores de la API", 6, 1, 12, _int),
        "request_timeout": _number(raw.get("request_timeout"), "Tiempo máximo por pedido", 60, 10, 300, _int),
        "chaos": bool(raw.get("chaos")),
        "chaos_total": bool(raw.get("chaos")) and bool(raw.get("chaos_total")),
        "mock": mock,
        "players": {
            "white": normalize_player(players_raw.get("white"), "blancas", require_model=not mock),
            "black": normalize_player(players_raw.get("black"), "negras", require_model=not mock),
        },
    }
    white, black = cfg["players"]["white"], cfg["players"]["black"]
    if white["name"] == black["name"]:
        black["name"] = (black["name"][:21] + " (2)")
    return cfg