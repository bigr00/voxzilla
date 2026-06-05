"""Voxzilla CLI — the main command-line interface.

Provides commands for starting the dictation daemon, checking status,
managing configuration, listing models, and running setup.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from voxzilla import __version__
from voxzilla.config import ASREngine, CorrectionEngine, CorrectionStyle, HotkeyMode, VoxzillaConfig

console = Console()
logger = logging.getLogger(__name__)


# =============================================================================
# Helper: setup logging
# =============================================================================


def setup_logging(config: VoxzillaConfig) -> None:
    """Configure logging based on config."""
    level = getattr(logging, config.logging.level.value)

    handlers: list[logging.Handler] = [RichHandler(console=console, rich_tracebacks=True)]
    if config.logging.file:
        from logging import FileHandler

        handlers.append(FileHandler(config.logging.file))

    logging.basicConfig(
        level=level,
        format=config.logging.format,
        handlers=handlers,
    )


# =============================================================================
# Banner
# =============================================================================


BANNER = """
[bold bright_green]██╗   ██╗ ██████╗ ██╗  ██╗███████╗██╗██╗     ██╗      █████╗[/]
[bold green]██║   ██║██╔═══██╗╚██╗██╔╝╚══███╔╝██║██║     ██║     ██╔══██╗[/]
[bold chartreuse]██║   ██║██║   ██║ ╚███╔╝   ███╔╝ ██║██║     ██║     ███████║[/]
[bold green]╚██╗ ██╔╝██║   ██║ ██╔██╗  ███╔╝  ██║██║     ██║     ██╔══██║[/]
[bold bright_green] ╚████╔╝ ╚██████╔╝██╔╝ ██╗███████╗██║███████╗███████╗██║  ██║[/]
[bold yellow]  ╚═══╝   ╚═════╝ ╚═╝  ╚═╝╚══════╝╚═╝╚══════╝╚══════╝╚═╝  ╚═╝[/]
[bold dim]                    🦖 The Voice Godzilla v{version} 🦖[/]
[dim]              Local AI dictation — speak naturally, get polished text[/]
""".format(version=__version__)


# =============================================================================
# CLI group
# =============================================================================


@click.group()
@click.version_option(__version__, prog_name="voxzilla")
@click.option("--config", "-c", "config_path", type=click.Path(exists=True),
              help="Path to config file.")
@click.pass_context
def main(ctx: click.Context, config_path: str | None = None) -> None:
    """Voxzilla 🦖 — Local AI dictation layer.

    Speak naturally. Get polished text. All running locally on your machine.

    \\b
    Quick start:
      voxzilla setup     # First-time setup wizard
      voxzilla start     # Start the dictation daemon
      voxzilla status    # Check if running and configured
    """
    ctx.ensure_object(dict)

    if ctx.invoked_subcommand != "setup":
        # Load config (skip for setup — it may not exist yet)
        try:
            cfg = VoxzillaConfig.load(config_path)
        except Exception:
            # Create a default config for display purposes
            cfg = VoxzillaConfig()
        ctx.obj["config"] = cfg


# =============================================================================
# start command
# =============================================================================


@main.command()
@click.option("--no-correction", is_flag=True, help="Skip text correction (raw transcription only).")
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
@click.option("--cpu", "force_cpu", is_flag=True,
              help="Force CPU-only MLX inference (default on M5 Macs).")
@click.option("--gpu", "force_gpu", is_flag=True,
              help="Force Metal GPU even on M5 (may crash — Apple driver bug).")
@click.pass_context
def start(ctx: click.Context, no_correction: bool = False, verbose: bool = False,
          force_cpu: bool = False, force_gpu: bool = False) -> None:
    """Start the Voxzilla dictation daemon.

    Listens for the configured hotkey and processes dictation through
    the ASR → Correction → Injection pipeline.

    Press Ctrl+C to stop.

    \b
    Apple M5 note: Metal GPU is automatically disabled on M5 Macs due to
    known Apple driver bugs.  Use --gpu to force GPU mode at your own risk.
    """
    console.print(BANNER)
    console.print("[bold]Starting Voxzilla daemon...[/]\n")

    config: VoxzillaConfig = ctx.obj.get("config", VoxzillaConfig())

    if verbose:
        config.logging.level = "DEBUG"  # type: ignore[assignment]

    if force_cpu:
        import os
        os.environ["VOXZILLA_MLX_CPU_ONLY"] = "1"
        console.print("[dim]CPU-only mode enabled (Metal GPU bypassed).[/]\n")
    elif force_gpu:
        import os
        os.environ["VOXZILLA_MLX_FORCE_GPU"] = "1"
        console.print("[yellow]⚠ GPU mode forced — may crash on M5 hardware.[/]\n")

    setup_logging(config)

    # Import here to avoid loading heavy deps on CLI help
    from voxzilla.daemon import VoxzillaDaemon

    daemon = VoxzillaDaemon(config, no_correction=no_correction)

    # Handle Ctrl+C gracefully
    def _shutdown(signum: int, frame: object) -> None:
        console.print("\n[yellow]Shutting down...[/]")
        daemon.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # --- Status callback: display results to the user ---
    def _on_status(data: dict) -> None:
        state = data.get("state", "")
        result = data.get("result")

        if state == "recording":
            console.print("\n[bold red]🎤 Recording...[/] speak now!\n")

        elif state == "partial":
            text = data.get("text", "")
            if text:
                # Live streaming preview — dim italic to distinguish from final
                console.print(f"  [dim italic]{text}[/]")

        elif state == "complete" and result:
            transcript_path = data.get("transcript_path", "unknown")
            clipboard_ok = data.get("clipboard", False)

            # Separator to distinguish streaming preview from final result
            console.print("\n[dim]───[/]\n")

            # Build a rich panel with the final text
            panel = Panel(
                result.final_text,
                title="🦖 Dictation Result",
                border_style="bright_green",
                padding=(1, 2),
            )
            console.print("\n")
            console.print(panel)

            # Show metadata
            info = []
            info.append(f"📝 [dim]Saved to:[/] [underline]{transcript_path}[/]")
            if clipboard_ok:
                info.append(f"📋 [dim]Copied to clipboard[/]")
            else:
                info.append(f"📋 [yellow]Clipboard copy failed[/]")
            if result.asr_result:
                info.append(f"🌐 [dim]Language:[/] {result.asr_result.language}")
            info.append(f"⏱  [dim]Latency:[/] {result.total_latency_ms:.0f}ms")

            console.print("  " + "  │  ".join(info))

            # If raw and corrected differ, show raw
            if result.raw_transcript != result.final_text:
                console.print(f"\n  [dim]Raw: \"{result.raw_transcript}\"[/]")

            console.print("")  # blank line for spacing

        elif state == "error":
            error_msg = data.get("error", "Unknown error")
            console.print(f"\n[bold red]❌ Error:[/] {error_msg}\n")

    daemon.add_status_callback(_on_status)

    try:
        daemon.start()
        console.print("[green]✓[/] Voxzilla is running. Hold [bold]{}[/] to dictate.\n".format(
            config.hotkey.key.upper()
        ))
        console.print("[dim]Press Ctrl+C to stop.[/]")

        # Keep the main thread alive
        daemon.join()

    except KeyboardInterrupt:
        daemon.stop()
    except Exception as exc:
        console.print(f"[red]Error: {exc}[/]")
        logger.exception("Failed to start daemon")
        sys.exit(1)


# =============================================================================
# status command
# =============================================================================


@main.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Show Voxzilla status and configuration."""
    console.print(BANNER)
    config: VoxzillaConfig = ctx.obj.get("config", VoxzillaConfig())

    # Configuration summary
    table = Table(title="Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("ASR Engine", config.asr.engine.value)
    table.add_row("ASR Model", config.asr.model)
    table.add_row("Language", config.asr.language)
    table.add_row("Correction Engine", config.correction.engine.value)
    if config.correction.engine.value != "none":
        table.add_row("Correction Model", config.correction.model)
        table.add_row("Correction Style", config.correction.style.value)
        table.add_row("LM Studio URL", config.correction.base_url)
    table.add_row("Hotkey", config.hotkey.key.upper())
    table.add_row("Mode", config.hotkey.mode.value)
    table.add_row("Sample Rate", f"{config.audio.sample_rate} Hz")

    console.print(table)

    # Quick checks
    console.print("\n[bold]System Checks:[/]")

    import platform
    console.print(f"  Platform: [cyan]{platform.system()} {platform.machine()}[/]")

    # Check ASR engine
    try:
        if config.asr.engine.value == "mlx_whisper":
            import mlx_whisper
            console.print("  mlx-whisper: [green]✓ available[/]")
        elif config.asr.engine.value == "faster_whisper":
            import faster_whisper
            console.print("  faster-whisper: [green]✓ available[/]")
    except ImportError:
        console.print(f"  {config.asr.engine.value}: [red]✗ not installed[/]")

    # Check LM Studio
    if config.correction.engine.value != "none":
        console.print(f"  LM Studio ({config.correction.base_url}): ", nl=False)
        try:
            import httpx
            r = httpx.get(f"{config.correction.base_url}/models", timeout=3)
            if r.status_code == 200:
                console.print("[green]✓ reachable[/]")
            else:
                console.print(f"[yellow]⚠ HTTP {r.status_code}[/]")
        except Exception:
            console.print("[red]✗ not reachable — is LM Studio running?[/]")


# =============================================================================
# setup command
# =============================================================================


@main.command()
@click.pass_context
def setup(ctx: click.Context) -> None:
    """Run the first-time setup wizard.

    Guides you through configuring ASR, correction engine, and hotkey.
    """
    console.print(BANNER)
    console.print("[bold]Welcome to Voxzilla Setup! 🦖[/]\n")
    console.print("Let's get you set up with local AI dictation.\n")

    config = VoxzillaConfig()

    # --- ASR Engine ---
    console.print("[bold]Step 1: Speech Recognition (ASR)[/]")
    console.print("Choose your ASR engine:")
    console.print("  [1] mlx-whisper — [green]Recommended[/] for Apple Silicon (fastest)")
    console.print("  [2] faster-whisper — CPU-only, works on Intel Macs")

    choice = click.prompt("Choice", type=int, default=1)
    if choice == 2:
        config.asr.engine = ASREngine.FASTER_WHISPER

    config.asr.model = click.prompt(
        "Whisper model size",
        type=click.Choice(["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]),
        default="large-v3-turbo",
    )

    # --- Correction Engine ---
    console.print("\n[bold]Step 2: Text Correction[/]")
    console.print("Choose your correction backend:")
    console.print("  [1] LM Studio — [green]Recommended[/] (local, best models)")
    console.print("  [2] Ollama — Alternative local backend")
    console.print("  [3] None — Raw transcription only (no cleanup)")

    choice = click.prompt("Choice", type=int, default=1)
    if choice == 2:
        config.correction.engine = CorrectionEngine.OLLAMA
        config.correction.base_url = "http://localhost:11434/v1"
        config.correction.model = click.prompt(
            "Ollama model", default="qwen2.5:7b"
        )
    elif choice == 3:
        config.correction.engine = CorrectionEngine.NONE
    else:
        config.correction.engine = CorrectionEngine.LM_STUDIO
        console.print("\n[bold]Recommended Correction Models:[/]")
        console.print("  • FlowScribe 0.5B — Fastest (~0.5s), specialized for dictation")
        console.print("  • Qwen2.5-7B-Instruct — Best quality (~2.6s), great instruction following")
        console.print("  • Llama 3.2-3B-Instruct — Good balance (~1.4s)")
        console.print("\nDownload one in LM Studio and enter the model name below.")
        config.correction.model = click.prompt(
            "Model name", default="flowscribe-0.5b"
        )

    if config.correction.engine.value != "none":
        config.correction.style = CorrectionStyle(
            click.prompt(
                "Correction style",
                type=click.Choice(["auto", "professional", "casual", "verbatim"]),
                default="auto",
            )
        )

    # --- Hotkey ---
    console.print("\n[bold]Step 3: Hotkey[/]")
    config.hotkey.key = click.prompt(
        "Trigger key",
        type=click.Choice(["ctrl", "cmd", "alt", "shift", "fn"]),
        default="ctrl",
    )
    config.hotkey.mode = HotkeyMode(
        click.prompt(
            "Dictation mode",
            type=click.Choice(["push_to_talk", "toggle"]),
            default="push_to_talk",
        )
    )

    # --- Save ---
    config_path = config.save_user_config()
    console.print(f"\n[green]✓[/] Configuration saved to: {config_path}")

    # --- Pre-download ASR model ---
    if config.asr.engine == ASREngine.MLX_WHISPER:
        from huggingface_hub import snapshot_download, try_to_load_from_cache

        hf_repo = f"mlx-community/whisper-{config.asr.model}"
        # Check for the actual model weights, not just the tiny config.json
        is_cached = try_to_load_from_cache(repo_id=hf_repo, filename="weights.safetensors")
        if not is_cached:
            console.print(
                f"\n[bold]📥 Downloading ASR model: {config.asr.model}[/]"
            )
            model_size = "~1.6 GB" if "large" in config.asr.model else "varies"
            console.print(
                f"   This is a one-time download ({model_size}). The model will be cached for future use."
            )
            try:
                snapshot_download(repo_id=hf_repo, resume_download=True)
                console.print("[green]✓[/] ASR model cached successfully.")
            except Exception as exc:
                console.print(
                    f"[yellow]⚠[/] Could not pre-download model: {exc}"
                )
                console.print(
                    "   The model will be downloaded automatically on first use."
                )
        else:
            console.print(
                f"\n[green]✓[/] ASR model '{config.asr.model}' already cached."
            )

        # Smoke test: verify the model can be loaded on this hardware
        console.print("\n[bold]🔍 Verifying model works on your hardware...[/]")
        try:
            import mlx.core as mx
            from mlx_whisper.load_models import load_model as _load_whisper_model

            fp16 = config.asr.fp16
            dtype = mx.float16 if fp16 else mx.float32
            console.print("   Loading model into memory (this may take a moment)...")
            _load_whisper_model(hf_repo, dtype=dtype)
            console.print("[green]✓[/] Model verified — your hardware is ready for dictation!")
        except Exception as exc:
            console.print(f"[yellow]⚠[/] Model verification failed: {exc}")
            console.print(
                "\n[yellow]   If you see a 'metal::malloc' or buffer allocation error,[/]"
            )
            console.print(
                "   [yellow]your M5 chip may need CPU-only mode. Run:[/]"
            )
            console.print(
                "     [bold]voxzilla start --cpu[/]"
            )
            console.print(
                "   [dim]Or set VOXZILLA_MLX_CPU_ONLY=1 in your environment.[/]"
            )

    # --- Model recommendations ---
    if config.correction.engine.value == "lm_studio":
        from voxzilla.models.manager import ModelManager

        console.print("\n" + ModelManager.get_lm_studio_setup_guide())

    console.print("\n[bold green]Setup complete! 🎉[/]")
    console.print(f"Run [bold]voxzilla start[/] to begin dictating. Hold [bold]{config.hotkey.key.upper()}[/] and speak!")


# =============================================================================
# config command
# =============================================================================


@main.command()
@click.argument("action", type=click.Choice(["show", "path", "edit"]))
@click.pass_context
def config(ctx: click.Context, action: str) -> None:
    """Manage Voxzilla configuration.

    \b
    Actions:
      show   Print current configuration
      path   Show config file path
      edit   Open config in default editor
    """
    config: VoxzillaConfig = ctx.obj.get("config", VoxzillaConfig())

    if action == "show":
        import yaml

        console.print(yaml.dump(config.model_dump(), default_flow_style=False, sort_keys=False))

    elif action == "path":
        user_path = VoxzillaConfig._default_user_path()
        if user_path.exists():
            console.print(f"Config file: [green]{user_path}[/]")
        else:
            console.print(f"Config file: [yellow]{user_path}[/] (not created yet — run 'voxzilla setup')")

    elif action == "edit":
        user_path = VoxzillaConfig._default_user_path()
        if not user_path.exists():
            console.print("[yellow]No config file yet. Run 'voxzilla setup' first.[/]")
            return
        click.edit(filename=str(user_path))


# =============================================================================
# models command
# =============================================================================


@main.command()
@click.option("--asr", "show_asr", is_flag=True, help="Show ASR models.")
@click.option("--correction", "show_correction", is_flag=True, help="Show correction models.")
def models(show_asr: bool = False, show_correction: bool = False) -> None:
    """List available and recommended models."""
    from voxzilla.models.manager import ASR_MODELS, CORRECTION_MODELS, ModelManager

    show_all = not show_asr and not show_correction

    if show_all or show_asr:
        console.print("\n[bold]ASR Models:[/]")
        asr_table = Table()
        asr_table.add_column("Model", style="cyan")
        asr_table.add_column("Engine", style="dim")
        asr_table.add_column("Size", style="yellow")
        asr_table.add_column("Description")
        asr_table.add_column("", style="green")

        for m in ASR_MODELS:
            tag = "★ RECOMMENDED" if m.recommended else ""
            asr_table.add_row(m.name, m.engine, f"{m.size_gb:.1f} GB", m.description, tag)
        console.print(asr_table)

    if show_all or show_correction:
        console.print("\n[bold]Correction Models (for LM Studio / Ollama):[/]")
        corr_table = Table()
        corr_table.add_column("Model", style="cyan")
        corr_table.add_column("Engine", style="dim")
        corr_table.add_column("Size", style="yellow")
        corr_table.add_column("Description")
        corr_table.add_column("", style="green")

        for m in CORRECTION_MODELS:
            tag = "★ RECOMMENDED" if m.recommended else ""
            corr_table.add_row(m.name, m.engine, f"{m.size_gb:.1f} GB", m.description, tag)
        console.print(corr_table)

    console.print("\n" + ModelManager.get_lm_studio_setup_guide())


# =============================================================================
# Entry point
# =============================================================================


if __name__ == "__main__":
    main()
