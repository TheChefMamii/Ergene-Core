#!/usr/bin/env bash
# Optional: Model compilation script (runs during setup phase with internet)
# This script compiles the model for TIDL accelerator using edgeai-tensorlab
# Run this on the development PC, not on the O1 board

set -euo pipefail

echo "=== Model Compilation for T3 Gemstone O1 ==="
echo "This script should be run on the development PC (Ubuntu 22.04)"
echo ""

# Check if edgeai-tensorlab is available
if [ ! -d "edgeai-tensorlab" ]; then
    echo "Cloning edgeai-tensorlab..."
    git clone https://github.com/t3gemstone/edgeai-tensorlab.git
fi

cd edgeai-tensorlab

# Setup if not already done
if [ ! -f ".setup_done" ]; then
    echo "Running setup.sh..."
    ./setup.sh
    touch .setup_done
fi

echo "Starting devbox shell..."
devbox shell << 'EOF'
# Inside devbox
echo "Creating distrobox container..."
task box

echo "Installing packages..."
task install

echo "Ready for model compilation!"
echo "Next steps:"
echo "1. Configure YAML for FOD-A dataset"
echo "2. Train model via Edge AI Model Maker"
echo "3. Compile for AM67A target"
echo "4. Copy artifacts to ../model/"
EOF

echo "Compilation environment ready."
echo "Artifacts will be in edgeai-tensorlab/output/"
echo "Copy to ../model/ before deploying to O1 board."