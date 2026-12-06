# BotVsBot — Ajedrez LLM vs LLM

Entorno local en Python para enfrentar modelos de lenguaje jugando al ajedrez entre sí, leer sus pensamientos turno a turno y experimentar con reglas asimétricas, lectura de mente y **Modo Caos**.

## Características principales

- **Interfaz web local y consola:** configurá jugadores, guardá tus API keys localmente, probá conexiones, mirá partidas en vivo, detenelas o reanudalas desde el navegador (`server.py`), o corré partidas por línea de comandos generando un visor HTML autocontenido (`run.py`).
- **Proveedores compatibles con OpenAI:** Google Gemini (AI Studio), Groq, OpenRouter, Ollama (local sin API key) o cualquier endpoint compatible con OpenAI, con carga de modelos en vivo (`/models`) y modo prueba (`mock`) sin API.
- **Contexto configurable por jugador (`active_context`):**
  - `off`: solo recibe el historial de jugadas en notación SAN (ajedrez a ciegas).
  - `board`: además ve el FEN y el tablero en ASCII.
  - `board+legal`: además recibe la lista completa de jugadas legales.
- **Lectura de mente (`mind_reading` / `tell_mind_read`):** permite que un modelo lea los pensamientos que el rival escribió en su turno anterior y, opcionalmente, avisarle al rival que le están leyendo la mente.
- **Modo Caos y Caos Total:**
  - **Caos:** las jugadas ilegales se ejecutan igual si son físicamente posibles (se puede ignorar un jaque o mover piezas fuera de sus reglas). El jaque mate y el ahogado no terminan la partida: gana quien capture al rey rival (solo con un ataque válido de una pieza propia en el tablero, sin teletransportación directa).
  - **Caos Total:** permite invocar piezas que no se tienen (`spawn`), eliminar piezas propias al mover encima (`own_capture`, salvo el rey), pasar el turno (`pass`) o hacer enroques ilegales (`castle`).
  - Cada jugador puede saber o no que el Modo Caos está activo (`chaos_aware`).
- **Registro completo de cada partida:** guarda en `games/` la configuración completa, prompts exactos, respuestas crudas, razonamiento interno (`reasoning`), desglose de tokens, tiempos, reintentos, errores e historial de reanudaciones, todo inspeccionable desde el visor web.

## Instalación

Requiere Python 3.10 o superior.

```bash
pip install -r requirements.txt
```

## Uso

### Interfaz web (recomendado)

```bash
python server.py
```

Abre automáticamente `http://127.0.0.1:5000` en el navegador. Desde ahí podés cargar tus API keys (se guardan localmente en `keys.json`, ignorado por Git), consultar los modelos disponibles de cada proveedor y lanzar partidas.

Opciones útiles:

```bash
python server.py --port 5001
python server.py --no-browser
```

### Consola

```bash
# Prueba sin API (jugadores al azar)
python run.py --mock

# Usando config.json y variables de entorno (ej. GEMINI_API_KEY, GROQ_API_KEY)
python run.py --swap --set white.active_context=board --set black.mind_reading=true
```

## Estructura del proyecto

- `server.py` / `index.html`: servidor Flask local y aplicación web.
- `engine.py`: motor de partidas en segundo plano, reanudación y registro detallado.
- `chaos.py`: reglas de Modo Caos y Caos Total.
- `prompts.py`: armado de prompts sin estado y parseo de respuestas JSON/SAN/UCI.
- `providers.py` / `llm_client.py`: catálogo de proveedores y cliente unificado sobre el SDK de OpenAI.
- `run.py` / `config.json` / `viewer.html`: ejecución por consola y visor HTML autocontenido.
