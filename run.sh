#!/usr/bin/env bash

# Stop execution if any command fails
set -euo pipefail

# Run from the project directory
cd "$(dirname "$0")"

# Allow graphs to be generated inside Docker
export MPLBACKEND=Agg

if [ "$#" -eq 0 ]; then
    # Compare all three models
    python -m src.main

    # Train, evaluate and save the selected final model
    python -m src.main --final
else
    # Allow individual experiments through command-line arguments
    python -m src.main "$@"
fi