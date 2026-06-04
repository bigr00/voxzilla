#!/usr/bin/env python3
"""Voxzilla benchmark tool.

Measures ASR latency, correction latency, and end-to-end pipeline time.
Useful for comparing models and configuration options.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --model large-v3-turbo --correction-model qwen2.5-7b
    python scripts/benchmark.py --runs 10 --output benchmark_results.json
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

import click
import numpy as np
from rich.console import Console
from rich.table import Table

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from voxzilla.asr.base import ASREngine
from voxzilla.config import VoxzillaConfig
from voxzilla.correction.base import CorrectionEngine
from voxzilla.pipeline.orchestrator import PipelineResult

console = Console()
logger = logging.getLogger(__name__)


# =============================================================================
# Test audio generation
# =============================================================================


def generate_test_audio(
    duration_s: float = 5.0,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Generate synthetic audio for benchmarking.

    Creates a sine wave with varying frequency to simulate speech.
    This is NOT real speech — use real audio files for accuracy tests.

    Args:
        duration_s: Audio duration in seconds.
        sample_rate: Sample rate in Hz.

    Returns:
        Float32 numpy array of audio samples.
    """
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)

    # Simulate speech-like varying frequency (fundamental + harmonics)
    freq_base = 120 + 40 * np.sin(2 * np.pi * 0.5 * t)  # 80-160 Hz fundamental
    audio = 0.5 * np.sin(2 * np.pi * freq_base * t)
    audio += 0.3 * np.sin(2 * np.pi * freq_base * 2 * t)
    audio += 0.15 * np.sin(2 * np.pi * freq_base * 3 * t)

    # Amplitude envelope (fade in/out)
    fade_ms = 100
    fade_samples = int(fade_ms * sample_rate / 1000)
    envelope = np.ones(len(audio))
    envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
    envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)
    audio *= envelope

    return audio.astype(np.float32)


# =============================================================================
# Benchmark functions
# =============================================================================


def benchmark_asr(engine: ASREngine, audio: np.ndarray, sample_rate: int) -> dict:
    """Benchmark the ASR engine.

    Args:
        engine: Initialized ASR engine.
        audio: Audio samples.
        sample_rate: Sample rate in Hz.

    Returns:
        Dict with timing and result info.
    """
    console.print(f"  Benchmarking ASR: {engine.name} ({engine.model_name})...", end=" ")

    # Warmup
    engine.transcribe(audio[:sample_rate], sample_rate)  # 1 second

    # Measure
    t_start = time.perf_counter()
    result = engine.transcribe(audio, sample_rate)
    elapsed_ms = (time.perf_counter() - t_start) * 1000

    audio_duration_s = len(audio) / sample_rate
    rtf = elapsed_ms / (audio_duration_s * 1000)  # Real-Time Factor

    console.print(f"[green]{elapsed_ms:.0f}ms[/] (RTF: {rtf:.3f}x, text: '{result.text[:60]}...')")

    return {
        "engine": engine.name,
        "model": engine.model_name,
        "audio_duration_s": audio_duration_s,
        "latency_ms": elapsed_ms,
        "rtf": rtf,
        "text_length": len(result.text),
        "language": result.language,
        "confidence": result.confidence,
    }


async def benchmark_correction(
    engine: CorrectionEngine,
    test_texts: list[str],
) -> list[dict]:
    """Benchmark the correction engine.

    Args:
        engine: Initialized correction engine.
        test_texts: List of raw transcripts to correct.

    Returns:
        List of dicts with timing and result info for each text.
    """
    results = []
    for i, text in enumerate(test_texts):
        console.print(f"  Correcting text {i+1}/{len(test_texts)} ({len(text)} chars)...", end=" ")
        try:
            result = await engine.correct(text)
            results.append({
                "original_length": len(text),
                "corrected_length": len(result.corrected_text),
                "latency_ms": result.latency_ms,
                "model": result.model,
            })
            console.print(f"[green]{result.latency_ms:.0f}ms[/] → '{result.corrected_text[:60]}...'")
        except Exception as exc:
            console.print(f"[red]Failed: {exc}[/]")
            results.append({
                "original_length": len(text),
                "error": str(exc),
            })
    return results


# =============================================================================
# CLI
# =============================================================================


@click.command()
@click.option("--model", "-m", default="large-v3-turbo", help="ASR model to benchmark.")
@click.option("--engine", "-e", default="mlx_whisper", help="ASR engine (mlx_whisper, faster_whisper).")
@click.option("--correction-model", "-c", default="flowscribe-0.5b", help="Correction model.")
@click.option("--correction-url", default="http://localhost:1234/v1", help="LM Studio / Ollama URL.")
@click.option("--duration", "-d", default=10.0, help="Test audio duration in seconds.")
@click.option("--runs", "-r", default=3, help="Number of benchmark runs.")
@click.option("--skip-correction", is_flag=True, help="Skip correction benchmark.")
@click.option("--output", "-o", default=None, help="Save results to JSON file.")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output.")
def main(
    model: str,
    engine: str,
    correction_model: str,
    correction_url: str,
    duration: float,
    runs: int,
    skip_correction: bool,
    output: str | None,
    verbose: bool,
) -> None:
    """Benchmark Voxzilla ASR and Correction pipeline performance.

    Measures latency, Real-Time Factor (RTF), and throughput
    for both ASR transcription and LLM text correction stages.
    """
    console.print("\n[bold bright_green]🦖 Voxzilla Benchmark[/]\n")

    # --- Setup ---
    config = VoxzillaConfig()
    config.asr.engine = engine  # type: ignore[assignment]
    config.asr.model = model
    config.correction.model = correction_model
    config.correction.base_url = correction_url

    console.print(f"ASR: {engine} / {model}")
    console.print(f"Correction: {correction_model} @ {correction_url}")
    console.print(f"Test audio: {duration:.0f}s, Runs: {runs}\n")

    # Generate test audio
    console.print("[bold]Generating test audio...[/]")
    audio = generate_test_audio(duration_s=duration)

    # --- ASR Benchmark ---
    console.print(f"\n[bold]━━━ ASR Benchmark ({runs} runs) ━━━[/]")

    # Create engine
    asr_config = config.asr
    from voxzilla.asr.factory import create_asr_engine

    asr_engine = create_asr_engine(asr_config)
    asr_engine.load()

    asr_results = []
    for run in range(runs):
        console.print(f"  Run {run + 1}/{runs}:")
        result = benchmark_asr(asr_engine, audio, config.audio.sample_rate)
        result["run"] = run + 1
        asr_results.append(result)

    # Summary
    asr_latencies = [r["latency_ms"] for r in asr_results]
    console.print(f"\n  [bold]ASR Summary:[/] avg={np.mean(asr_latencies):.0f}ms, "
                  f"min={np.min(asr_latencies):.0f}ms, max={np.max(asr_latencies):.0f}ms, "
                  f"RTF={np.mean([r['rtf'] for r in asr_results]):.3f}x")

    # --- Correction Benchmark ---
    correction_results = []
    if not skip_correction:
        console.print(f"\n[bold]━━━ Correction Benchmark ━━━[/]")

        from voxzilla.correction.factory import create_correction_engine

        corr_engine = create_correction_engine(config.correction)

        if corr_engine is None:
            console.print("[yellow]Correction engine is 'none' — skipping.[/]")
        else:
            # Test texts simulating raw ASR output with disfluencies
            test_texts = [
                "um yeah I think we should like schedule the meeting for Thursday no wait Friday actually",
                "so basically what I'm trying to say is that the uh the quarterly numbers are looking pretty good you know",
                "I need to uh send an email to John sorry I mean James about the contract renewal",
            ]

            correction_results = asyncio.run(benchmark_correction(corr_engine, test_texts))

            if correction_results:
                latencies = [r.get("latency_ms", 0) for r in correction_results if "latency_ms" in r]
                if latencies:
                    console.print(f"\n  [bold]Correction Summary:[/] avg={np.mean(latencies):.0f}ms, "
                                  f"min={np.min(latencies):.0f}ms, max={np.max(latencies):.0f}ms")

    # --- Results ---
    all_results = {
        "config": {
            "asr_engine": engine,
            "asr_model": model,
            "correction_model": correction_model,
            "audio_duration_s": duration,
            "runs": runs,
        },
        "asr": asr_results,
        "correction": correction_results,
    }

    if output:
        with open(output, "w") as f:
            json.dump(all_results, f, indent=2)
        console.print(f"\n[green]Results saved to: {output}[/]")

    console.print("\n[bold green]Benchmark complete! 🦖[/]\n")


if __name__ == "__main__":
    main()
