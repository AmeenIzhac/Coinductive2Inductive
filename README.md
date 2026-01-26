# Coinductive2Inductive

A transformer-based tool for converting coinductive (recursive) multiparty session type protocols to their inductive (unfolded) form.

## Overview

This project uses a sequence-to-sequence transformer model to automatically convert protocols written in Scribble format from coinductive definitions (using `rec` and `continue`) to equivalent inductive representations.

## Requirements

- Python 3.8+
- PyTorch
- NumPy
- SymPy

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd Coinductive2Inductive
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running Inference

To convert a Scribble protocol file from coinductive to inductive form:

```bash
python generate.py <path-to-scribble-file>
```

**Example:**
```bash
python generate.py examples/example1.scr
```

The tool will:
1. Read the Scribble protocol from the file
2. Convert it to the model's compact format
3. Run inference using the pre-trained model
4. Output the equivalent inductive protocol in Scribble format

### Example Protocol

Input (`examples/example1.scr`):
```scribble
global protocol example(role B, role F, role G) {
  rec t1 {
    m2 from G to F;
    m1 from G to B;
    m2 from G to F;
    m1 from G to B;
    continue t1;
  }
}
```

### Training Your Own Model

If you want to train a new model:

1. Prepare your training data as a JSON file with pairs of (coinductive, inductive) protocol representations and place it in the `data/` folder

2. Run the training script:
   ```bash
   python -m src.train
   ```

   This will:
   - Load training samples from `data/samples100k.json`
   - Train the transformer model
   - Save the trained model to `data/model.pt`

### Project Structure

```
Coinductive2Inductive/
├── generate.py          # CLI for running inference
├── requirements.txt     # Python dependencies
├── README.md
├── src/                 # Source code package
│   ├── __init__.py
│   ├── model.py         # Transformer model architecture
│   ├── protocol.py      # Protocol types and parsing functions
│   ├── train.py         # Training script
│   └── mpst_generator.py# MPST protocol generator
├── data/                # Model and training data
│   ├── model.pt         # Pre-trained model weights
│   ├── samples100k.json # Training data (100k samples)
│   ├── sapmles40k.json  # Training data (40k samples)
│   └── test-samples.json# Test data
└── examples/            # Example Scribble protocol files
    ├── example1.scr
    ├── example2.scr
    └── ...
```

## License

[Add your license here]
