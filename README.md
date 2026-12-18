# OpenSkydive

Voice control for your Mac, no $200 subscription required.

An open-source alternative to OpenAI Skydive. Bring your own model.

Tap the right Option key to make OpenSkydive start listening:
1. A local speech model turns your speech into text on your Mac.
2. An LLM-powered agent turns your words into a plan. You can use any OpenAI-compatible Responses API endpoint.
3. [Dexter-1 0.8B](https://github.com/Steelman-Labs/dexter) VLA executes the mouse actions.

Supported:
- Interrupting execution by hitting Escape twice.
- Agent questions for you.
- Approvals on irreversible actions.
- Concurrent execution – agent can start working before you are done speaking.
- The panel and its bubbles are visible only to you. The agent does not see them, and its clicks pass through them.

## Quick start

Tell your agent:
```
Please install Steelman-Labs/open-skydive, I want to try it
```

Or install it yourself:
```bash
git clone --recurse-submodules https://github.com/Steelman-Labs/open-skydive.git
cd open-skydive
uv sync
cp .env.example .env
```

Fill in `.env`, then start the app:
```bash
uv run open-skydive
```

## Mac app

To open OpenSkydive from Spotlight or the Dock, build it into `~/Applications`:
```bash
uv run python -m open_skydive.signing
uv run python -m open_skydive.bundle
```

## Requirements

- A Mac with Apple silicon. The default speech model runs on the Mac with MLX.
- [uv](https://docs.astral.sh/uv/). It installs Python 3.13 for you.
- Optional: a Dexter-1 server. Without one, the agent clicks by pixel.
- An OpenAI-compatible Responses API endpoint with a model that accepts screenshots.

## Running the Dexter server

open-skydive talks to a Dexter-1 server over a WebSocket. See [dexter README](https://github.com/Steelman-Labs/dexter#running-the-server) for how to run one.

The quickest way is a local server on the Mac:
```bash
cd dexter/src/server
uv sync
uv run dexter-server serve --host 127.0.0.1 --port 8765 --device mlx
```

Set `DEXTER_SERVER_URL` to `ws://127.0.0.1:8765/ws` to use this server. The MLX server has 700 ms or more of round-trip latency. The model was not trained for that delay, so some gestures fail. For better results, run the server on a 4090-class GPU and set `DEXTER_SERVER_URL` to its address.

## Settings

`.env` holds all settings. `.env.example` lists them with defaults.

- `OPENAI_BASE_URL` is the base address of an OpenAI-compatible Responses API endpoint, with any path prefix such as `/v1`.
- `OPENAI_API_KEY` is the key for that endpoint.
- `OPENAI_MODEL` is the model name or gateway alias. The model must accept screenshots.
- `OPENAI_MODEL_PARAMS` is a JSON object of extra request fields. It cannot hold `model`, `input`, `store`, `include` or `text`.
- `DEXTER_SERVER_URL` is the Dexter-1 server. Leave it empty to work without Dexter. `DEXTER_API_KEY` is its key. An `https://` address needs a key. At startup the app checks Dexter in the background and shows a bubble when it is off, not answering or still starting.
- `DEXTER_POINTER_TIMEOUT_S` limits each pointer try to two seconds by default. `DEXTER_IDLE_TIMEOUT_S` stops it when half a second passes after the model's first answer without a press or scroll. The time the server takes to give that first answer does not count. It must not be longer than `DEXTER_POINTER_TIMEOUT_S`.
- `DEXTER_POINTER_RETRIES` allows four more tries after a try that times out with no press or scroll.
- `DEXTER_IDLE_REPLAYS` allows three more tries after a try that Dexter reports complete with no press or scroll.
- `WAIT_STILL_S` ends a planner's wait early once the screen has changed and then stayed still for one second by default. If the screen never changes, or the wait is shorter than `WAIT_STILL_S`, the wait runs its full time.
- `MODEL_RETRIES` is how many times a failed model request is sent again.
- `MAX_MODEL_CALLS` is how many model requests can run at once. The default is 2.
- `LOOKAHEAD_STEPS` is how many actions are left in a batch when the agent starts to plan the next steps. The default is 1. A batch of only that many actions gets no early planning.
- `SPEECH_BACKEND` picks the speech recognizer: `parakeet`, `gigaam` or `whisper`. The default is `parakeet`. See [Speech backends](#speech-backends).
- `SPEECH_MODEL` is the checkpoint for that backend. The default, `mlx-community/parakeet-tdt-0.6b-v2`, hears English.
- `LISTEN_SHORTCUT` is the key that turns listening on and off. The default is `alt_r`, the right Option key.

### Speech backends

`SPEECH_BACKEND` picks one of three presets, and `SPEECH_MODEL` picks any checkpoint that preset can load. Speech recognition runs on your Mac. The first launch downloads the checkpoint, so allow time for it before speaking.

| `SPEECH_BACKEND` | Install | Example `SPEECH_MODEL` | Hears |
| --- | --- | --- | --- |
| `parakeet` | included | `mlx-community/parakeet-tdt-0.6b-v2` | English |
| `parakeet` | included | `mlx-community/parakeet-tdt-0.6b-v3` | 25 European languages, Russian included |
| `gigaam` | `uv sync --extra gigaam` | `v4_rnnt` | Russian and English |
| `gigaam` | `uv sync --extra gigaam` | `multilingual_v2_rnnt` | 21 languages, strongest on CIS languages |
| `whisper` | `uv sync --extra whisper` | `mlx-community/whisper-large-v3-turbo` | About 99 languages |

Parakeet and Whisper run on the GPU with MLX. They decode the whole utterance again on each microphone snapshot and confirm the words that two decodes agree on. Parakeet takes any Parakeet MLX checkpoint from Hugging Face, and Whisper takes any Whisper MLX checkpoint.

GigaAM uses the [official GigaAM SDK](https://github.com/salute-developers/GigaAM) and PyTorch on the CPU. It streams each utterance with 640 ms of future context. Shorter contexts dropped the app name in a Russian command with a pause before "GitHub Desktop". `SPEECH_MODEL` takes a GigaAM SDK model name. The model must support streaming and have the punctuated `e2e` head. The app checks both at startup. Checkpoints go to `~/.cache/gigaam`, and `v4_rnnt` is about 486 MB.

The app sends a sentence to the agent early when it ends with punctuation and does not end on an unfinished phrase. That check knows only English and Russian words. In other languages, more sentences reach the agent when you pause.

A plain `uv sync` removes the extras. Add the same `--extra` again after it.

## Development

```bash
uv sync
uv run pytest
uv run lint-imports
uv run pre-commit run --all-files
```

Dexter is a pinned git submodule at `dexter/`. `uv sync` installs its client packages from there. Read [CONTRIBUTING.md](CONTRIBUTING.md) for the code style and [CLAUDE.md](CLAUDE.md) for how to move the pin.

## License

Apache 2.0.
