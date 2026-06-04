#!/usr/bin/env bash
# =============================================================================
# Voxzilla Model Setup Script
# =============================================================================
# Downloads the recommended ASR model and provides guidance for setting up
# LM Studio with the recommended correction model.
#
# Usage:
#   chmod +x scripts/setup_models.sh
#   ./scripts/setup_models.sh
# =============================================================================

set -euo pipefail

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
BOLD='\033[1m'
NC='\033[0m' # No Color

echo ""
echo -e "${GREEN}${BOLD}🦖 Voxzilla Model Setup${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

# ---------------------------------------------------------------------------
# Check Python
# ---------------------------------------------------------------------------
echo -e "${BOLD}Checking Python...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}✗ Python 3 not found. Please install Python 3.12+.${NC}"
    exit 1
fi

PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo -e "${GREEN}✓ Python ${PYTHON_VERSION}${NC}"

# ---------------------------------------------------------------------------
# Install voxzilla in development mode
# ---------------------------------------------------------------------------
echo ""
echo -e "${BOLD}Installing Voxzilla...${NC}"
cd "$(dirname "$0")/.."

if [ -f "pyproject.toml" ]; then
    python3 -m pip install -e "." --quiet 2>&1 | tail -1
    echo -e "${GREEN}✓ Voxzilla installed${NC}"
else
    echo -e "${RED}✗ pyproject.toml not found. Run from the voxzilla project root.${NC}"
    exit 1
fi

# ---------------------------------------------------------------------------
# Download ASR model
# ---------------------------------------------------------------------------
echo ""
echo -e "${BOLD}ASR Model (Whisper large-v3-turbo)${NC}"
echo -e "  This is the recommended speech recognition model."
echo -e "  It will be downloaded automatically on first use by mlx-whisper."
echo ""

# Pre-download the model to avoid first-use delay
echo -e "  Pre-downloading model to cache..."
python3 -c "
from huggingface_hub import snapshot_download
import sys
try:
    path = snapshot_download('mlx-community/whisper-large-v3-turbo', resume_download=True)
    print(f'  {GREEN}✓ Model downloaded to: {path}{NC}')
except Exception as e:
    print(f'  {YELLOW}⚠ Could not pre-download: {e}{NC}')
    print('  The model will be downloaded on first use.')
" 2>&1 | tail -5

# ---------------------------------------------------------------------------
# LM Studio guidance
# ---------------------------------------------------------------------------
echo ""
echo -e "${BOLD}━━━ Correction Model (LM Studio) ━━━${NC}"
echo ""
echo -e "  Voxzilla uses ${BOLD}LM Studio${NC} for AI text correction."
echo -e "  LM Studio runs LLMs locally on your Mac with GPU acceleration."
echo ""
echo -e "  ${BOLD}Step 1:${NC} Download LM Studio from ${BLUE}https://lmstudio.ai/${NC}"
echo ""
echo -e "  ${BOLD}Step 2:${NC} In LM Studio, search for and download one of these models:"
echo ""
echo -e "    ${GREEN}★ FlowScribe 0.5B${NC} — Fastest (~0.5s), specialized for dictation cleanup"
echo -e "      Search: 'FlowScribe 0.5B GGUF' → Choose Q4_K_M quantization"
echo -e "      Size: ~400 MB"
echo ""
echo -e "    ${BLUE}★ Qwen2.5-7B-Instruct${NC} — Best quality (~2.6s on M2 Pro)"
echo -e "      Search: 'Qwen2.5-7B-Instruct GGUF' → Choose Q4_K_M quantization"
echo -e "      Size: ~4.7 GB"
echo ""
echo -e "    ${BLUE}★ Llama 3.2-3B-Instruct${NC} — Good balance (~1.4s on M2 Pro)"
echo -e "      Search: 'Llama 3.2 3B Instruct GGUF' → Choose Q4_K_M quantization"
echo -e "      Size: ~2 GB"
echo ""
echo -e "  ${BOLD}Step 3:${NC} Load the model in LM Studio"
echo -e "  ${BOLD}Step 4:${NC} Go to the Server tab and start the local server"
echo -e "           Default URL: ${BLUE}http://localhost:1234/v1${NC}"
echo ""
echo -e "  ${BOLD}Step 5:${NC} Run 'voxzilla setup' to configure Voxzilla"
echo ""

# ---------------------------------------------------------------------------
# Verify installation
# ---------------------------------------------------------------------------
echo -e "${BOLD}━━━ Verifying Installation ━━━${NC}"
echo ""

# Check mlx-whisper
if python3 -c "import mlx_whisper" 2>/dev/null; then
    echo -e "${GREEN}✓ mlx-whisper is installed${NC}"
else
    echo -e "${YELLOW}⚠ mlx-whisper not installed. Install with: pip install mlx-whisper${NC}"
fi

# Check sounddevice
if python3 -c "import sounddevice" 2>/dev/null; then
    echo -e "${GREEN}✓ sounddevice is installed${NC}"
else
    echo -e "${YELLOW}⚠ sounddevice not installed. Install with: pip install sounddevice${NC}"
fi

# Check audio devices
echo ""
echo -e "${BOLD}Audio Devices:${NC}"
python3 -c "
import sounddevice as sd
devices = sd.query_devices()
for i, d in enumerate(devices):
    if d['max_input_channels'] > 0:
        print(f'  [{i}] {d[\"name\"]} — {d[\"max_input_channels\"]}ch, {d[\"default_samplerate\"]:.0f}Hz')
" 2>/dev/null || echo -e "${YELLOW}  Could not query audio devices.${NC}"

# Check LM Studio
echo ""
echo -e "${BOLD}LM Studio Connection:${NC}"
if curl -s http://localhost:1234/v1/models > /dev/null 2>&1; then
    echo -e "${GREEN}✓ LM Studio is running at http://localhost:1234/v1${NC}"
    echo "  Loaded models:"
    curl -s http://localhost:1234/v1/models | python3 -c "
import json, sys
try:
    data = json.load(sys.stdin)
    for m in data.get('data', []):
        print(f'    - {m.get(\"id\", \"unknown\")}')
except:
    print('    (could not parse response)')
" 2>/dev/null
else
    echo -e "${YELLOW}⚠ LM Studio is not running. Start it and load a model.${NC}"
fi

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
echo ""
echo -e "${GREEN}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}${BOLD}  Setup Complete! 🦖${NC}"
echo ""
echo -e "  Next steps:"
echo -e "  1. Run ${BOLD}voxzilla setup${NC} to configure your preferences"
echo -e "  2. Run ${BOLD}voxzilla start${NC} to begin dictating"
echo -e "  3. Hold ${BOLD}Ctrl${NC} and speak — your words appear as polished text!"
echo ""
echo -e "${GREEN}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
