# BotVsBot — Ajedrez LLM vs LLM (y vs Stockfish)

Entorno local en Python para enfrentar modelos de lenguaje jugando al ajedrez entre sí o contra motores UCI locales (como **Stockfish** o **Maia Chess**), leer sus pensamientos turno a turno, analizar partidas estilo Chess.com/Lichess y experimentar con reglas asimétricas, lectura de mente y **Modo Caos**.

## Características principales

- **Interfaz web local y consola:** configurá jugadores, guardá tus API keys localmente, probá conexiones, consultá modelos en vivo, mirá partidas con animaciones suaves, detenelas o reanudalas desde el navegador (`server.py`), o corré partidas por línea de comandos generando un visor HTML autocontenido (`run.py`).
- **Proveedores compatibles con OpenAI + Motores UCI locales:**
  - Google Gemini (AI Studio), Groq, OpenRouter, Ollama (local sin key) o cualquier endpoint compatible con OpenAI, más modo prueba (`mock`).
  - **Motores UCI locales (`uci_engine.py`):** jugá contra **Stockfish**, **Leela Chess Zero / Maia Chess** o cualquier binario UCI en la carpeta `engines/`, con Elo regulable (`0` = fuerza máxima, `1320–3190` = Elo UCI, `600–1319` = principiante), tiempo por jugada, profundidad, nodos y archivo de pesos opcional.
- **Análisis post-partida con Stockfish (estilo Chess.com / Lichess):**
  - Barra de evaluación animada, gráfico interactivo de ventaja, flecha verde de mejor jugada sobre el tablero, precisión % y ACPL por jugador, y clasificación por jugada (`Brillante`, `Gran jugada`, `Mejor`, `Excelente`, `Buena`, `Imprecisión`, `Error`, `Oportunidad perdida`, `Blunder`, `Caos`).
- **Tablero interactivo:**
  - Piezas SVG vectoriales (`pieces/`, set `staunty`), animaciones suaves de movimiento y `spawn`, y anotaciones con click derecho estilo Chess.com (click derecho marca casilla en rojo, arrastrar dibuja flecha amarilla —con codo en L para caballos—, `Ctrl`/`Alt`/`Shift` cambian de color y click izquierdo limpia).
- **Contexto configurable por jugador (`active_context`):**
  - `off`: solo recibe el historial de jugadas en notación SAN (ajedrez a ciegas).
  - `board`: además ve el FEN, tablero ASCII, lista explícita de piezas por casilla y avisos de jaque.
  - `board+legal`: además recibe las piezas atacadas / amenazas inmediatas y la lista completa de jugadas legales.
- **Lectura de mente (`mind_reading` / `tell_mind_read`):** permite que un jugador lea los pensamientos que el rival escribió en su turno anterior y, opcionalmente, avisarle al rival que le están leyendo la mente.
- **Modo Caos y Caos Total:**
  - **Caos:** las jugadas ilegales se ejecutan igual si son físicamente posibles. El jaque mate y el ahogado no terminan la partida (salvo contra un motor UCI sin jugadas legales): gana quien capture al rey rival con un ataque válido de una pieza propia en el tablero.
  - **Caos Total:** permite invocar piezas con sintaxis `@` (`Q@e6`, `R@d7`, `N@f6`) o nombrando piezas ausentes (`spawn`), eliminar piezas propias al mover encima (`own_capture`, salvo el rey), pasar el turno (`pass`) o hacer enroques ilegales (`castle`).
  - Cada jugador puede saber o no que el Modo Caos está activo (`chaos_aware`).
- **Registro completo de cada partida:** guarda en `games/` la configuración completa, prompts exactos, respuestas crudas, razonamiento interno (`reasoning`), desglose de tokens, tiempos, reintentos, errores, análisis de Stockfish e historial de reanudaciones.

## Instalación

Requiere Python 3.10 o superior.

```bash
pip install -r requirements.txt
```

### Motor Stockfish (opcional, para jugar contra UCI y analizar partidas)

Descargá el ejecutable oficial de [Stockfish](https://stockfishchess.org/download/) y colocá el binario dentro de la carpeta `engines/` (por ejemplo `engines/stockfish/stockfish-windows-x86-64-universal.exe`). La app lo detecta automáticamente (la carpeta `engines/` está ignorada en `.gitignore`).

## Uso

### Interfaz web (recomendado)

```bash
python server.py
```

Abre automáticamente `http://127.0.0.1:5000` en el navegador. Desde ahí podés cargar tus API keys (se guardan localmente en `keys.json`, ignorado por Git), consultar los modelos disponibles de cada proveedor, lanzar partidas y analizarlas con Stockfish.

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
- `uci_engine.py`: cliente UCI local (Stockfish / Lc0 / Maia) y analizador post-partida.
- `chaos.py`: reglas de Modo Caos y Caos Total.
- `prompts.py`: armado de prompts sin estado y parseo de respuestas JSON/SAN/UCI.
- `providers.py` / `llm_client.py`: catálogo de proveedores y cliente unificado sobre el SDK de OpenAI.
- `run.py` / `config.json` / `viewer.html`: ejecución por consola y visor HTML autocontenido.
- `pieces/`: piezas SVG (`staunty`, de sadsnake1 / Lichess, bajo licencia CC BY-NC-SA 4.0; ver `pieces/LICENSE.txt`).
