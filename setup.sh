#!/bin/bash
# ============================================================
# SPS Benchmark Setup Script
# Run once after cloning: bash setup.sh
# ============================================================

set -e

echo ""
echo "============================================================"
echo "  SPS Benchmark Setup"
echo "============================================================"

# Step 1: Initialize CL framework submodule
echo ""
echo "[1/4] Initializing CL framework submodule..."
git submodule update --init --recursive
echo "      Done."

# Step 2: Install Python dependencies
echo ""
echo "[2/4] Installing Python dependencies..."
pip install -r requirements.txt --quiet
echo "      Done."

# Step 3: Patch the CL framework's utils/metrics.py and utils/training.py
echo ""
echo "[3/4] Patching the CL framework to include SPS..."
python3 patch_framework.py
echo "      Done."

# Step 4: Quick smoke test
echo ""
echo "[4/4] Running smoke test (no GPU needed)..."
python3 demo.py > /dev/null 2>&1 && echo "      Demo passed." || echo "      Demo failed — check Python path."

echo ""
echo "============================================================"
echo "  Setup complete!"
echo ""
echo "  Quick test (no GPU, 1 epoch):"
echo "    python3 run.py --model derpp --dataset seq-mnist --n_epochs 1"
echo ""
echo "  Full experiment:"
echo "    python3 run.py --model derpp --dataset seq-cifar100 --n_epochs 50"
echo ""
echo "  All models: derpp, der, er, er-ace, ewc-on, lwf, gdumb, icarl"
echo "  All datasets: seq-mnist, seq-cifar100, seq-tinyimg,"
echo "                seq-cub200, seq-cars196, perm-mnist, rot-mnist"
echo "============================================================"
echo ""
