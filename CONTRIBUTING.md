# Contributing to Voxzilla 🦖

Thanks for your interest in contributing! Voxzilla aims to be the best local-first AI dictation tool — high engineering quality, modular architecture, and a great user experience.

## Getting Started

### Development Environment

```bash
# Clone and set up
git clone https://github.com/voxzilla/voxzilla.git
cd voxzilla
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Running Tests

```bash
pytest                          # All tests
pytest tests/test_asr/          # ASR-specific tests
pytest -xvs                     # Verbose, stop on first failure
```

### Code Quality

We use strict type checking and linting:

```bash
mypy src/                       # Type checking (strict mode)
ruff check src/                 # Linting
ruff format src/                # Formatting
```

All CI checks must pass before merge.

## Architecture

Voxzilla follows a **Strategy Pattern** architecture. Every major component is defined by an abstract base class and has pluggable implementations:

```
Abstract Base          →  Implementations
─────────────────────────────────────────────
ASREngine              →  MLXWhisperEngine, FasterWhisperEngine
CorrectionEngine       →  LMStudioEngine, OllamaEngine (or None)
TextInjector           →  MacOSTextInjector
HotkeyListener         →  PynputHotkeyListener
```

To add a new engine, implement the abstract base class and register it in the corresponding factory module.

### Key Files

| File | Purpose |
|------|---------|
| `src/voxzilla/config.py` | Pydantic config model with YAML/env loading |
| `src/voxzilla/daemon.py` | Main application — wires everything together |
| `src/voxzilla/pipeline/orchestrator.py` | Pipeline coordinator: ASR → Correction → Injection |
| `src/voxzilla/correction/prompts.py` | LLM prompts for text correction |
| `src/voxzilla/ui/cli.py` | Click CLI with setup wizard, status, config management |

### Data Flow

1. **Hotkey pressed** → Daemon starts audio capture thread
2. **Hotkey released** → Audio buffer → ASR engine (`transcribe()`) → raw text
3. **Raw text** → Correction engine (`correct()`) → cleaned text (async)
4. **Cleaned text** → Text injector (`inject()`) → appears in active app

## Adding a New ASR Engine

1. Create `src/voxzilla/asr/your_engine.py`
2. Subclass `ASREngine` and implement `name`, `is_loaded`, `load()`, `transcribe()`
3. Add the engine to the `ASREngine` enum in `config.py`
4. Register it in `src/voxzilla/asr/factory.py`
5. Add tests in `tests/test_asr/`

## Adding a New Correction Engine

1. Create `src/voxzilla/correction/your_engine.py`
2. Subclass `CorrectionEngine` and implement `name`, `correct()`, `health_check()`
3. Add the engine to the `CorrectionEngine` enum in `config.py`
4. Register it in `src/voxzilla/correction/factory.py`
5. Add tests in `tests/test_correction/`

## Prompt Engineering

The text correction prompts in `src/voxzilla/correction/prompts.py` are carefully tuned. When modifying:

- Keep temperature at 0.0 for consistent output
- Test against real ASR output with fillers and self-corrections
- Ensure the model doesn't hallucinate or change meaning
- Verify the prompt works across different correction models (at minimum: FlowScribe 0.5B and Qwen2.5-7B)

## Code Style

- **Python 3.12+** with full type hints
- **Google-style docstrings** for all public functions
- **Line length**: 100 characters
- **Quote style**: Double quotes
- **Naming**: snake_case for functions/variables, PascalCase for classes
- **No dead code**: Remove commented-out code before committing

## Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add streaming ASR support
fix: clipboard not restored after paste
docs: update model recommendations
refactor: extract VAD into separate module
test: add integration tests for pipeline
```

## Platform Support

### Current (v1)
- **macOS** (Apple Silicon) — primary target
- Intel Macs work via faster-whisper fallback

### Planned
- **Windows**: Text injection via Windows API, hotkey via pynput
- **Linux**: Text injection via xdotool/wtype, hotkey via pynput

When adding platform-specific code, use the abstract base class pattern so the factory selects the right implementation at runtime.

## Question?

Open an issue or start a discussion. We're building the best local dictation tool together! 🦖
