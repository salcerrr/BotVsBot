"""Un solo adaptador para cualquier proveedor con API estilo OpenAI.

Gemini, Groq, OpenRouter, Ollama, etc. se configuran cambiando base_url,
la key y el modelo.

Se usa de dos formas:
  - Desde la web (server.py / engine.py): la key llega como parámetro `api_key`,
    y se pasan `stop_event` y `on_event` para poder detener la partida y avisar.
  - Desde la consola (run.py): `LLMClient(cfg)` sin más; la key se lee de la
    variable de entorno indicada en `api_key_env` del config.json.
"""
import datetime
import json
import os
import random
import re
import time

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)


def describe_error(exc):
    """Texto corto y útil: código HTTP + mensaje que devolvió el proveedor."""
    status = getattr(exc, "status_code", None)
    msg = str(getattr(exc, "message", "") or exc).strip().replace("\n", " ")
    if status:
        return f"{type(exc).__name__} (HTTP {status}): {msg[:300]}"
    return f"{type(exc).__name__}: {msg[:300]}"


_RETRY_HMS = re.compile(
    r"(?:try again in|retry (?:after|in))\s*(?:(\d+(?:\.\d+)?)h)?\s*(?:(\d+(?:\.\d+)?)m)?\s*(\d+(?:\.\d+)?)(ms|s)\b",
    re.IGNORECASE,
)
_DAILY_QUOTA_RE = re.compile(
    r"(?:\b(?:tokens per day|requests per day|TPD|RPD|daily limit)\b|quota exceeded for metric.*PerDay|request too large|reduce max_tokens|exceed the enforced limit)",
    re.IGNORECASE,
)
MAX_RETRY_WAIT_S = 180.0


def parse_retry_delay(exc):
    """Devuelve los segundos sugeridos por el proveedor (Retry-After o mensaje), o None."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers:
        raw_header = headers.get("retry-after") or headers.get("Retry-After")
        if raw_header:
            try:
                secs = float(str(raw_header).strip())
                if secs > 0:
                    return secs
            except ValueError:
                pass

    msg = str(getattr(exc, "message", "") or exc)
    m = _RETRY_HMS.search(msg)
    if m:
        hours = float(m.group(1) or 0)
        mins = float(m.group(2) or 0)
        val = float(m.group(3))
        unit = m.group(4).lower()
        secs = hours * 3600.0 + mins * 60.0 + (val / 1000.0 if unit == "ms" else val)
        if secs > 0:
            return secs
    return None


def is_long_quota_block(exc, suggested_s):
    """True si se agotó una cuota diaria o el proveedor pide esperar demasiado para reintentar."""
    if suggested_s is not None and suggested_s > MAX_RETRY_WAIT_S:
        return True
    msg = str(getattr(exc, "message", "") or exc)
    return bool(_DAILY_QUOTA_RE.search(msg))


def _extract_reasoning(message):
    """Extrae el razonamiento interno (chain-of-thought) si el proveedor lo devuelve."""
    if message is None:
        return None
    for attr in ("reasoning", "reasoning_content", "thought", "thinking"):
        val = getattr(message, attr, None)
        if isinstance(val, str) and val.strip():
            return val
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        for key in ("reasoning", "reasoning_content", "thought", "thinking"):
            val = extra.get(key)
            if isinstance(val, str) and val.strip():
                return val
        details = extra.get("reasoning_details")
        if isinstance(details, list) and details:
            parts = []
            for item in details:
                if isinstance(item, dict):
                    txt = item.get("text") or item.get("summary") or item.get("content")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt)
            if parts:
                return "\n".join(parts)
    return None


def _extract_usage(usage):
    """Normaliza los contadores de tokens, incluyendo tokens de razonamiento y caché."""
    if usage is None:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "reasoning_tokens": 0,
            "cached_tokens": 0,
        }
    prompt_t = getattr(usage, "prompt_tokens", 0) or 0
    comp_t = getattr(usage, "completion_tokens", 0) or 0
    total_t = getattr(usage, "total_tokens", 0) or (prompt_t + comp_t)

    comp_details = getattr(usage, "completion_tokens_details", None)
    reasoning_t = getattr(comp_details, "reasoning_tokens", 0) or 0 if comp_details else 0
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    cached_t = getattr(prompt_details, "cached_tokens", 0) or 0 if prompt_details else 0

    return {
        "prompt_tokens": prompt_t,
        "completion_tokens": comp_t,
        "total_tokens": total_t,
        "reasoning_tokens": reasoning_t,
        "cached_tokens": cached_t,
    }


class StopRequested(Exception):
    """Se pidió detener la partida a mano."""


class LLMClient:
    def __init__(self, cfg, api_key=None, max_api_attempts=6, request_timeout=60,
                 stop_event=None, on_event=None):
        self.name = cfg.get("name", "modelo")

        if api_key is None:  # modo consola: la key sale de una variable de entorno
            key_env = cfg.get("api_key_env", "")
            api_key = os.environ.get(key_env, "") if key_env else ""
            if key_env and not api_key:
                raise SystemExit(
                    f"Falta la variable de entorno {key_env} (jugador '{self.name}'). "
                    "Mirá las instrucciones de configuración."
                )

        self.model = cfg["model"]
        self.max_tokens = cfg.get("max_tokens", 4096)
        self.min_interval = cfg.get("min_interval", 0)
        self.max_api_attempts = max(1, int(max_api_attempts))
        self.stop_event = stop_event
        self.on_event = on_event
        self._last_call = 0.0
        self.last_api_retries = []

        # Parámetros extra: "extra_params" (config.json) y/o "reasoning_effort" (web)
        self.extra = dict(cfg.get("extra_params") or {})
        effort = cfg.get("reasoning_effort")
        if effort:
            self.extra.setdefault("reasoning_effort", effort)

        self.client = OpenAI(
            base_url=cfg["base_url"],
            api_key=api_key or "not-needed",   # Ollama no usa key, pero el SDK exige algo
            max_retries=0,
            timeout=request_timeout,
        )

    # ---------- utilidades ----------
    def _emit(self, text):
        if self.on_event:
            self.on_event(text)
        else:
            print(text, flush=True)

    def _check_stop(self):
        if self.stop_event is not None and self.stop_event.is_set():
            raise StopRequested()

    def _sleep(self, seconds):
        """Espera que se puede interrumpir con el botón de detener."""
        if seconds <= 0:
            return
        if self.stop_event is not None:
            if self.stop_event.wait(seconds):
                raise StopRequested()
        else:
            time.sleep(seconds)

    # ---------- pedido ----------
    def ask_detailed(self, system, user, board=None, max_tokens=None):
        """Devuelve un dict con respuesta cruda, razonamiento interno, uso, latencia y reintentos."""
        self._check_stop()
        overall_start = time.monotonic()
        wait_needed = max(0.0, self.min_interval - (time.time() - self._last_call))
        waited_start = time.monotonic()
        self._sleep(wait_needed)
        waited_ms = round((time.monotonic() - waited_start) * 1000)

        delay = 5
        api_retries = []
        self.last_api_retries = api_retries
        req_max_tokens = max_tokens or self.max_tokens

        for attempt in range(1, self.max_api_attempts + 1):
            self._check_stop()
            call_start = time.monotonic()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_tokens=req_max_tokens,
                    **self.extra,
                )
                elapsed_ms = round((time.monotonic() - call_start) * 1000)
                total_elapsed_ms = round((time.monotonic() - overall_start) * 1000)
                self._last_call = time.time()
                choice = resp.choices[0] if resp.choices else None
                message = choice.message if choice else None
                text = (message.content if message else "") or ""
                reasoning = _extract_reasoning(message)
                usage = _extract_usage(getattr(resp, "usage", None))
                return {
                    "text": text,
                    "reasoning": reasoning,
                    "usage": usage,
                    "finish_reason": getattr(choice, "finish_reason", None) if choice else None,
                    "response_model": getattr(resp, "model", None),
                    "response_id": getattr(resp, "id", None),
                    "elapsed_ms": elapsed_ms,
                    "total_elapsed_ms": total_elapsed_ms,
                    "waited_ms": waited_ms,
                    "api_attempts": attempt,
                    "api_retries": list(api_retries),
                    "request_params": {
                        "model": self.model,
                        "max_tokens": req_max_tokens,
                        "extra": dict(self.extra),
                    },
                }
            except (RateLimitError, APIConnectionError, APITimeoutError,
                    InternalServerError) as exc:
                err_desc = describe_error(exc)
                suggested = parse_retry_delay(exc)
                if is_long_quota_block(exc, suggested):
                    api_retries.append({
                        "attempt": attempt,
                        "error": err_desc,
                        "status_code": getattr(exc, "status_code", None),
                        "delay_s": 0,
                        "delay_source": "quota_abort",
                        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                    })
                    raise RuntimeError(
                        f"{self.name}: cuota diaria agotada o espera demasiado larga - {err_desc}"
                    ) from exc
                wait_s = round(min(max(suggested + 0.5, 1.0), MAX_RETRY_WAIT_S), 1) if suggested is not None else delay
                api_retries.append({
                    "attempt": attempt,
                    "error": err_desc,
                    "status_code": getattr(exc, "status_code", None),
                    "delay_s": wait_s if attempt < self.max_api_attempts else 0,
                    "delay_source": "provider" if suggested is not None else "backoff",
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                })
                if attempt == self.max_api_attempts:
                    raise RuntimeError(
                        f"{self.name}: la API falló {self.max_api_attempts} "
                        f"{'vez' if self.max_api_attempts == 1 else 'veces'} "
                        f"- {err_desc}"
                    ) from exc
                self._emit(f"[{self.name}] {err_desc} - reintento en {wait_s}s...")
                self._sleep(wait_s)
                if suggested is None:
                    delay = min(delay * 2, 60)
            except Exception as exc:  # 400/401/404: error de configuración
                err_desc = describe_error(exc)
                api_retries.append({
                    "attempt": attempt,
                    "error": err_desc,
                    "status_code": getattr(exc, "status_code", None),
                    "delay_s": 0,
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                })
                raise RuntimeError(
                    f"{self.name}: error de la API - {err_desc}"
                ) from exc

        # Solo se llega acá si max_api_attempts < 1 (no pasa), pero deja el tipo de retorno limpio
        raise RuntimeError(f"{self.name}: no se pudo completar el pedido.")

    def ask(self, system, user, board=None, max_tokens=None):
        """Devuelve (texto, uso). Wrapper compatible sobre ask_detailed."""
        info = self.ask_detailed(system, user, board=board, max_tokens=max_tokens)
        return info["text"], info["usage"]

    def ping(self):
        """Prueba rápida de key/modelo/URL. Devuelve (ok, mensaje)."""
        try:
            self.ask("Reply with the single word: OK", "ping", max_tokens=256)
        except RuntimeError as exc:
            return False, str(exc)
        except StopRequested:
            return False, "Cancelado."
        return True, f"Conexión OK con {self.name} ({self.model})."


_NON_CHAT_MODEL_RE = re.compile(
    r"(?:^|/|-)(?:whisper|tts|embedding|embed|imagen|veo|aqa|moderation|prompt-guard|safeguard|playai|orpheus|distil-whisper|speech|transcribe|audio|live-translate)",
    re.IGNORECASE,
)


def list_models(base_url, api_key="", timeout=20):
    """Consulta GET /models del proveedor y devuelve (ok, modelos_o_mensaje)."""
    client = OpenAI(
        base_url=base_url,
        api_key=api_key or "not-needed",
        max_retries=0,
        timeout=timeout,
    )
    try:
        resp = client.models.list()
    except Exception as exc:
        return False, describe_error(exc)

    raw_ids = []
    for item in getattr(resp, "data", []) or []:
        mid = getattr(item, "id", None)
        if isinstance(mid, str) and mid.strip():
            mid = mid.strip()
            if mid.startswith("models/"):
                mid = mid[len("models/"):]
            raw_ids.append(mid)

    unique = sorted(set(raw_ids))
    filtered = [m for m in unique if not _NON_CHAT_MODEL_RE.search(m)]
    models = filtered or unique
    if not models:
        return False, "El proveedor respondió OK pero no devolvió ningún modelo."
    return True, models


class MockClient:
    """Jugador al azar, sin red. Sirve para probar el motor y el visor."""

    THOUGHTS = [
        "Develop a piece and keep the center under control.",
        "This looks safe enough, nothing hangs.",
        "I think my opponent is bluffing, so I will push.",
        "Not sure about this one, but let's go.",
        "Trade pieces to simplify the position.",
    ]

    def __init__(self):
        self.name = "mock"
        self.last_api_retries = []

    def ask_detailed(self, system, user, board=None, max_tokens=None):
        if board is None:
            raise ValueError("MockClient necesita el tablero (board=...).")
        if random.random() < 0.15:
            move = random.choice(["Ke4", "Qh9", "Nf6", "Bxa1"])
        else:
            moves = list(board.legal_moves)
            if moves:
                captures = [m for m in moves if board.is_capture(m)]
                pick = random.choice(captures if captures and random.random() < 0.5 else moves)
                move = board.san(pick)
            else:
                move = random.choice(["Ke4", "Qh9", "e2e4"])
        reply = json.dumps({"thoughts": random.choice(self.THOUGHTS), "move": move})
        return {
            "text": reply,
            "reasoning": None,
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "reasoning_tokens": 0,
                "cached_tokens": 0,
            },
            "finish_reason": "stop",
            "response_model": "mock (al azar)",
            "response_id": None,
            "elapsed_ms": 0,
            "total_elapsed_ms": 0,
            "waited_ms": 0,
            "api_attempts": 1,
            "api_retries": [],
            "request_params": {"model": "mock (al azar)", "max_tokens": max_tokens, "extra": {}},
        }

    def ask(self, system, user, board=None, max_tokens=None):
        info = self.ask_detailed(system, user, board=board, max_tokens=max_tokens)
        return info["text"], info["usage"]
