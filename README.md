# Self-Pruning Neural Network (PyTorch + CIFAR-10)

A production-quality implementation of a neural network that **prunes its own weights during training** using learnable gate parameters and L1 sparsity regularisation.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run all three experiments (Low / Med / High λ)
python self_pruning_nn.py

# 3. Optional arguments
python self_pruning_nn.py --epochs 60 --batch_size 256 --patience 8
```

## What Happens

1. CIFAR-10 is downloaded automatically to `./data/`
2. Three training runs execute sequentially for λ ∈ {1e-4, 5e-3, 2e-2}
3. For each run, the console prints per-epoch metrics including sparsity
4. After all runs, plots are saved to `./results/`:
   - `gate_histograms.png`      — gate distributions per layer per λ
   - `sparsity_vs_accuracy.png` — head-to-head comparison bar chart
   - `curves_low_λ.png` etc.   — training curves per experiment

## Project Structure

```
Self-Pruning Neural Network/
├── self_pruning_nn.py   ← Full implementation (single script)
├── requirements.txt     ← Python dependencies
├── report.md            ← Technical write-up
├── README.md            ← This file
├── data/                ← CIFAR-10 (auto-downloaded)
└── results/             ← Output plots (auto-created)
```

## CLI Arguments

| Argument       | Default | Description                        |
|----------------|---------|------------------------------------|
| `--epochs`     | 30      | Max epochs per experiment          |
| `--batch_size` | 256     | Mini-batch size                    |
| `--lr`         | 3e-4    | Adam learning rate (main params)   |
| `--patience`   | 6       | Early-stopping patience            |
| `--data_dir`   | ./data  | CIFAR-10 download directory        |
| `--out_dir`    | results | Output directory for plots         |
| `--no_cuda`    | False   | Force CPU even if GPU available    |

## Key Concepts

- **PrunableLinear**: Custom `nn.Module` with `weight`, `bias`, and `gate_scores` parameters.  
  Forward: `output = (weight × sigmoid(gate_scores)) · x + bias`
- **SparsityLoss**: Mean of all gate values (L1 norm). Drives gates toward 0 = prunes weights.
- **λ**: Trade-off coefficient. Higher → more sparsity, lower accuracy.
- **Early Stopping**: Halts when val-loss stagnates; best checkpoint is restored.
- **Compression Ratio**: `total_params / active_params` — printed before and after training.
