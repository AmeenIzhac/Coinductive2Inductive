#!/usr/bin/env python3
"""CLI for running inference on Scribble protocol files."""
import argparse
import warnings

warnings.filterwarnings("ignore", message="enable_nested_tensor")
warnings.filterwarnings("ignore", message="Support for mismatched")

from pathlib import Path

from src.model import load_model, generate
from src.protocol import scribble_to_compact, compact_to_scribble

# Get the directory where this script is located
SCRIPT_DIR = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description="Convert coinductive protocols to inductive form")
    parser.add_argument("file", help="Path to a .scr file containing a protocol in Scribble format")
    args = parser.parse_args()
    
    # Read the scribble file
    with open(args.file, 'r') as f:
        scribble_content = f.read()
    
    # Convert scribble to compact format for the model
    compact_input = scribble_to_compact(scribble_content)
    
    # Load model and generate output
    model = load_model(SCRIPT_DIR / "data" / "model.pt")
    compact_output = generate(model, compact_input)
    
    # Convert output back to scribble format and print
    output_scribble = compact_to_scribble(compact_output)
    print(output_scribble)


if __name__ == "__main__":
    main()
