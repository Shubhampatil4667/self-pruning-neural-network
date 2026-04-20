"""
================================================================================
  Self-Pruning Neural Network with Learnable Gate Parameters
  Author  : AI Engineer
  Dataset : CIFAR-10
  Framework: PyTorch
================================================================================

Architecture
------------
  PrunableLinear  → custom layer with weight × sigmoid(gate_scores)
  SparsityLoss    → L1 norm of all gate values
  TotalLoss       → CrossEntropy + λ * SparsityLoss

Experiments
-----------
  Run three independent training sessions with λ ∈ [low, medium, high]
  and compare test-accuracy vs sparsity.
================================================================================
"""

import os
import sys
import io

# ── Windows CP1252 terminal fix ───────────────────────────────────────────────
# Reconfigure stdout/stderr to UTF-8 so Unicode chars in docstrings / print
# statements don't raise UnicodeEncodeError on Windows.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)
# ─────────────────────────────────────────────────────────────────────────────

import time
import copy
import random
import argparse
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe on all OSes)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

import torchvision
import torchvision.transforms as transforms

warnings.filterwarnings("ignore", category=UserWarning)

# ─────────────────────────────────────────────────────────────────────────────
# 0.  Global Configuration
# ─────────────────────────────────────────────────────────────────────────────

SEED        = 42
BATCH_SIZE  = 256
EPOCHS      = 30          # set higher (e.g. 60) for better convergence
LR          = 3e-4
LAMBDA_LOW  = 1e-4        # almost no pruning pressure
LAMBDA_MED  = 5e-3        # moderate pruning
LAMBDA_HIGH = 2e-2        # aggressive pruning
GATE_THRESH = 1e-2        # gate < this ⇒ weight effectively pruned
PATIENCE    = 6           # early-stopping patience (epochs without val-loss improvement)
OUT_DIR     = Path("results")

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)


def set_seed(seed: int = SEED) -> None:
    """Fix all random-number generators for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def get_device() -> torch.device:
    """
    Select the best available compute device in priority order:
      CUDA (NVIDIA GPU) > XPU (Intel GPU via IPEX) > CPU
    Also prints a clear diagnostic so the user knows what's being used.
    """
    # --- NVIDIA CUDA ---
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[INFO] Device : CUDA GPU  ({gpu_name}, {vram_gb:.1f} GB VRAM)")
        # Enable cuDNN autotuner for fixed-input-size workloads
        torch.backends.cudnn.benchmark = True
        return device

    # --- Intel XPU (requires intel_extension_for_pytorch) ---
    try:
        import intel_extension_for_pytorch as ipex  # noqa: F401
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            device = torch.device("xpu")
            print(f"[INFO] Device : Intel XPU  ({torch.xpu.get_device_name(0)})")
            return device
    except ImportError:
        pass

    # --- CPU fallback: maximise throughput ---
    n_cores = os.cpu_count() or 4
    torch.set_num_threads(n_cores)          # intra-op parallelism
    torch.set_num_interop_threads(max(1, n_cores // 2))  # inter-op
    device = torch.device("cpu")
    print(f"[INFO] Device : CPU  ({n_cores} logical cores)")
    print("[WARN] No CUDA GPU detected on this machine.")
    print("       Intel UHD 620 is a display GPU only — it does NOT support CUDA.")
    print(f"       Training on CPU with {n_cores} threads. Expect ~2-3 min/epoch.")
    print("       Tip: reduce --epochs to 10 for a quick demo run.")
    return device


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Custom Layer — PrunableLinear
# ─────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that multiplies each weight element
    by a learned *gate* value in (0, 1).

    Parameters
    ----------
    in_features  : int  – size of each input sample
    out_features : int  – size of each output sample
    bias         : bool – if True, adds a learnable bias (default: True)

    Internals
    ---------
    weight      : Parameter [out_features, in_features]  – standard weights
    bias        : Parameter [out_features]               – standard bias
    gate_scores : Parameter [out_features, in_features]  – raw (unbounded) gate logits

    Forward
    -------
    gates         = sigmoid(gate_scores)          ∈ (0, 1)
    pruned_weight = weight * gates                element-wise masking
    output        = pruned_weight @ x.T + bias    standard affine transform
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # --- trainable parameters ---
        self.weight      = nn.Parameter(torch.empty(out_features, in_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self._init_parameters()

    def _init_parameters(self) -> None:
        """
        Kaiming-uniform for weights (same as nn.Linear default).
        Gate scores initialised near 1  →  gates ≈ sigmoid(2) ≈ 0.88
        so early training resembles a normal linear layer.
        """
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.constant_(self.gate_scores, 2.0)   # sigmoid(2) ≈ 0.88

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the gated linear transformation.
        Gradient flows through BOTH weight and gate_scores via autograd.
        """
        gates         = torch.sigmoid(self.gate_scores)          # ∈ (0, 1)
        pruned_weight = self.weight * gates                      # element-wise
        return F.linear(x, pruned_weight, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the gate values (detached) as a flat CPU tensor."""
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores).detach().cpu().flatten()

    def sparsity(self, threshold: float = GATE_THRESH) -> float:
        """Fraction of weights whose gate < threshold."""
        gates = self.get_gates()
        return (gates < threshold).float().mean().item()

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, "
                f"bias={self.bias is not None}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Model Architecture — Self-Pruning MLP for CIFAR-10
# ─────────────────────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Feedforward MLP where every linear layer is a PrunableLinear.
    Input : 32×32×3 = 3072 (flattened CIFAR-10 image)
    Output: 10 logits (CIFAR-10 classes)

    Architecture
    ------------
    PrunableLinear(3072 → 1024) → BN → ReLU → Dropout
    PrunableLinear(1024 →  512) → BN → ReLU → Dropout
    PrunableLinear( 512 →  256) → BN → ReLU → Dropout
    PrunableLinear( 256 →   10)
    """

    def __init__(self, dropout: float = 0.3):
        super().__init__()

        self.net = nn.Sequential(
            # Block 1
            PrunableLinear(3072, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            # Block 2
            PrunableLinear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            # Block 3
            PrunableLinear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            # Classifier head
            PrunableLinear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)   # flatten spatial dims
        return self.net(x)

    # ---- helpers -----------------------------------------------------------

    def prunable_layers(self) -> list[PrunableLinear]:
        """Return all PrunableLinear layers in the model."""
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def all_gates(self) -> torch.Tensor:
        """Concatenated gate values across every PrunableLinear layer."""
        return torch.cat([layer.get_gates() for layer in self.prunable_layers()])

    def global_sparsity(self, threshold: float = GATE_THRESH) -> float:
        """Global sparsity = fraction of prunable weights with gate < threshold."""
        gates = self.all_gates()
        return (gates < threshold).float().mean().item()

    def total_prunable_params(self) -> int:
        """Total weight parameters that are gate-controlled."""
        return sum(
            layer.weight.numel() for layer in self.prunable_layers()
        )

    def active_params(self, threshold: float = GATE_THRESH) -> int:
        """Number of weight params whose gate is >= threshold (i.e. kept)."""
        total = self.total_prunable_params()
        pruned = int(self.global_sparsity(threshold) * total)
        return total - pruned

    def compression_ratio(self, threshold: float = GATE_THRESH) -> float:
        """total_params / active_params  (higher = more compressed)."""
        active = self.active_params(threshold)
        if active == 0:
            return float("inf")
        return self.total_prunable_params() / active

    def parameter_report(self, threshold: float = GATE_THRESH) -> str:
        total   = self.total_prunable_params()
        pruned  = int(self.global_sparsity(threshold) * total)
        active  = total - pruned
        ratio   = self.compression_ratio(threshold)
        return (
            f"  Prunable weight params : {total:>10,}\n"
            f"  Active (gate >= {threshold:.0e})  : {active:>10,}\n"
            f"  Pruned (gate <  {threshold:.0e})  : {pruned:>10,}\n"
            f"  Compression ratio       :      {ratio:.2f}x"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Loss Function
# ─────────────────────────────────────────────────────────────────────────────

class SparsityRegularizedLoss(nn.Module):
    """
    Total Loss = CrossEntropyLoss(logits, targets)
               + λ × SparsityLoss

    SparsityLoss = mean of all gate values (L1 norm of gates).
    Minimising the mean gate value encourages the network to drive
    gates towards 0 (i.e., prune those weights).

    Parameters
    ----------
    lam : float – regularisation coefficient λ
    """

    def __init__(self, lam: float = 1e-3):
        super().__init__()
        self.lam        = lam
        self.ce_loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        logits  : torch.Tensor,
        targets : torch.Tensor,
        model   : SelfPruningNet,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        total_loss    : scalar – optimised loss
        ce_loss       : scalar – classification component
        sparsity_loss : scalar – L1-norm component
        """
        ce_loss = self.ce_loss_fn(logits, targets)

        # Collect all gate tensors (keeping the computation graph)
        all_gates = []
        for layer in model.prunable_layers():
            all_gates.append(torch.sigmoid(layer.gate_scores).view(-1))
        sparsity_loss = torch.cat(all_gates).mean()   # L1-norm proxy

        total_loss = ce_loss + self.lam * sparsity_loss
        return total_loss, ce_loss, sparsity_loss


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Data Loading
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders(
    batch_size: int = BATCH_SIZE,
    data_dir  : str = "./data",
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:
    """
    Download and return CIFAR-10 train & test DataLoaders with standard
    augmentation on the training set.
    """
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True,  download=True, transform=train_transform
    )
    test_set  = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin, drop_last=True
    )
    test_loader  = DataLoader(
        test_set,  batch_size=batch_size*2, shuffle=False,
        num_workers=num_workers, pin_memory=pin
    )
    print(f"[INFO] CIFAR-10 → {len(train_set):,} train / {len(test_set):,} test samples")
    return train_loader, test_loader


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Training Loop
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Stop training when validation loss doesn't improve for `patience` epochs.
    Saves the best model state_dict automatically.
    """

    def __init__(self, patience: int = PATIENCE, min_delta: float = 1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_loss  = float("inf")
        self.best_state : dict | None = None
        self.stop       = False

    def step(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss  = val_loss
            self.best_state = copy.deepcopy(model.state_dict())
            self.counter    = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        return self.stop

    def restore_best(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def train_epoch(
    model       : SelfPruningNet,
    loader      : DataLoader,
    optimizer   : optim.Optimizer,
    loss_fn     : SparsityRegularizedLoss,
    device      : torch.device,
    scheduler   : optim.lr_scheduler._LRScheduler | None = None,
) -> dict[str, float]:
    """Run one epoch of training. Returns dict of average losses."""
    model.train()
    total_loss_sum = ce_loss_sum = sp_loss_sum = correct = total = 0

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        total_loss, ce_loss, sp_loss = loss_fn(logits, labels, model)
        total_loss.backward()

        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        n = labels.size(0)
        total_loss_sum += total_loss.item() * n
        ce_loss_sum    += ce_loss.item()    * n
        sp_loss_sum    += sp_loss.item()    * n
        correct        += (logits.argmax(1) == labels).sum().item()
        total          += n

    if scheduler is not None:
        scheduler.step()

    return {
        "loss"     : total_loss_sum / total,
        "ce_loss"  : ce_loss_sum    / total,
        "sp_loss"  : sp_loss_sum    / total,
        "accuracy" : correct        / total,
    }


@torch.no_grad()
def evaluate(
    model   : SelfPruningNet,
    loader  : DataLoader,
    loss_fn : SparsityRegularizedLoss,
    device  : torch.device,
) -> dict[str, float]:
    """Evaluate model on loader. Returns loss dict + accuracy + sparsity."""
    model.eval()
    total_loss_sum = ce_loss_sum = sp_loss_sum = correct = total = 0

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        logits = model(images)
        total_loss, ce_loss, sp_loss = loss_fn(logits, labels, model)

        n = labels.size(0)
        total_loss_sum += total_loss.item() * n
        ce_loss_sum    += ce_loss.item()    * n
        sp_loss_sum    += sp_loss.item()    * n
        correct        += (logits.argmax(1) == labels).sum().item()
        total          += n

    return {
        "loss"     : total_loss_sum / total,
        "ce_loss"  : ce_loss_sum    / total,
        "sp_loss"  : sp_loss_sum    / total,
        "accuracy" : correct        / total,
        "sparsity" : model.global_sparsity(),
    }


def train(
    lam       : float,
    tag       : str,
    train_loader : DataLoader,
    test_loader  : DataLoader,
    device    : torch.device,
    epochs    : int = EPOCHS,
) -> tuple[SelfPruningNet, dict]:
    """
    Full training run for a given λ value.

    Returns the trained model and a history dict containing per-epoch metrics.
    """
    print(f"\n{'='*72}")
    print(f"  Experiment: λ = {lam}  ({tag})")
    print(f"{'='*72}")

    set_seed(SEED)
    model   = SelfPruningNet(dropout=0.3).to(device)
    loss_fn = SparsityRegularizedLoss(lam=lam)

    # Separate learning rates: lower LR for gate_scores to keep training stable
    gate_params   = [p for n, p in model.named_parameters() if "gate_scores" in n]
    other_params  = [p for n, p in model.named_parameters() if "gate_scores" not in n]
    optimizer = optim.Adam([
        {"params": other_params, "lr": LR},
        {"params": gate_params,  "lr": LR * 0.3},
    ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    stopper   = EarlyStopping(patience=PATIENCE)

    history = {k: [] for k in [
        "train_loss", "train_ce", "train_sp", "train_acc",
        "val_loss",   "val_ce",   "val_sp",   "val_acc", "val_sparsity"
    ]}

    # ── print parameter report BEFORE training ──────────────────────────────
    print("\n[Before training – parameter report]")
    print(model.parameter_report())

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        tr = train_epoch(model, train_loader, optimizer, loss_fn, device, scheduler)
        vl = evaluate(model, test_loader,  loss_fn, device)

        # bookkeeping
        history["train_loss"].append(tr["loss"])
        history["train_ce"  ].append(tr["ce_loss"])
        history["train_sp"  ].append(tr["sp_loss"])
        history["train_acc" ].append(tr["accuracy"])
        history["val_loss"  ].append(vl["loss"])
        history["val_ce"    ].append(vl["ce_loss"])
        history["val_sp"    ].append(vl["sp_loss"])
        history["val_acc"   ].append(vl["accuracy"])
        history["val_sparsity"].append(vl["sparsity"])

        elapsed = time.time() - t_start
        print(
            f"  Epoch {epoch:>3}/{epochs} | "
            f"Loss {tr['loss']:.4f} (CE {tr['ce_loss']:.4f} | SP {tr['sp_loss']:.4f}) | "
            f"TrainAcc {tr['accuracy']*100:.1f}% | "
            f"ValAcc {vl['accuracy']*100:.1f}% | "
            f"Sparsity {vl['sparsity']*100:.1f}% | "
            f"Elapsed {elapsed:.0f}s"
        )

        should_stop = stopper.step(vl["loss"], model)
        if should_stop:
            print(f"  [Early stopping triggered at epoch {epoch}]")
            break

    # Restore best checkpoint
    stopper.restore_best(model)

    # ── print parameter report AFTER training ───────────────────────────────
    print("\n[After training – parameter report]")
    print(model.parameter_report())
    cr = model.compression_ratio()
    print(f"\n  Compression ratio : {cr:.2f}x")

    return model, history


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def plot_gate_histograms(
    models   : list[tuple[str, SelfPruningNet]],
    save_path: Path,
) -> None:
    """
    Plot the distribution of gate values for each trained model,
    split by individual PrunableLinear layers.
    """
    n_models = len(models)
    fig, axes = plt.subplots(
        n_models, 4,
        figsize=(20, 4 * n_models),
        facecolor="#0f0f1a",
    )
    if n_models == 1:
        axes = axes[np.newaxis, :]

    layer_names = ["Layer 1\n(3072→1024)", "Layer 2\n(1024→512)",
                   "Layer 3\n(512→256)",  "Layer 4\n(256→10)"]

    colours = ["#7c3aed", "#2563eb", "#0891b2", "#059669"]

    for row, (tag, model) in enumerate(models):
        layers = model.prunable_layers()
        for col, (layer, lname, colour) in enumerate(zip(layers, layer_names, colours)):
            ax = axes[row, col]
            gates = layer.get_gates().numpy()
            ax.hist(gates, bins=80, color=colour, alpha=0.85, edgecolor="none")
            ax.axvline(GATE_THRESH, color="#f59e0b", lw=1.5, linestyle="--", label=f"threshold={GATE_THRESH}")
            ax.set_facecolor("#1a1a2e")
            ax.tick_params(colors="white", labelsize=7)
            for spine in ax.spines.values():
                spine.set_color("#333355")
            ax.set_title(lname, color="white", fontsize=8)
            if col == 0:
                ax.set_ylabel(tag, color="#a78bfa", fontsize=9, fontweight="bold")
            ax.set_xlabel("Gate value", color="#94a3b8", fontsize=7)
            sparsity = (gates < GATE_THRESH).mean() * 100
            ax.text(
                0.97, 0.95, f"Sparse: {sparsity:.1f}%",
                transform=ax.transAxes, ha="right", va="top",
                color="#f59e0b", fontsize=7,
            )
            if col == 3:
                ax.legend(fontsize=6, facecolor="#1a1a2e", labelcolor="white", loc="upper left")

    fig.suptitle(
        "Gate Value Distributions across Layers and λ Settings",
        color="white", fontsize=14, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Saved] {save_path}")


def plot_sparsity_vs_accuracy(
    results  : list[dict],
    save_path: Path,
) -> None:
    """
    Bar + scatter plot comparing sparsity and accuracy across λ settings.
    """
    tags      = [r["tag"]      for r in results]
    sparsities= [r["sparsity"] * 100  for r in results]
    accuracies= [r["accuracy"] * 100  for r in results]
    lambdas   = [r["lam"]      for r in results]

    x = np.arange(len(tags))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(10, 6), facecolor="#0f0f1a")
    ax1.set_facecolor("#1a1a2e")

    bars1 = ax1.bar(x - width/2, accuracies,  width, label="Test Accuracy (%)",
                    color="#7c3aed", alpha=0.85)
    bars2 = ax1.bar(x + width/2, sparsities, width, label="Sparsity (%)",
                    color="#0891b2", alpha=0.85)

    ax1.set_xlabel("Experiment (λ setting)", color="white", fontsize=11)
    ax1.set_ylabel("Percentage (%)", color="white", fontsize=11)
    ax1.set_xticks(x)
    labels_str = [f"{t}\n(λ={l})" for t, l in zip(tags, lambdas)]
    ax1.set_xticklabels(labels_str, color="white", fontsize=9)
    ax1.tick_params(colors="white")
    ax1.set_ylim(0, 110)
    ax1.yaxis.label.set_color("white")

    for spine in ax1.spines.values():
        spine.set_color("#333355")

    # Annotate bars
    for bar in bars1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 1.2,
                 f"{h:.1f}%", ha="center", va="bottom", color="#a78bfa", fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 1.2,
                 f"{h:.1f}%", ha="center", va="bottom", color="#67e8f9", fontsize=9)

    ax1.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=10, loc="upper left")
    ax1.set_title(
        "Accuracy vs Sparsity Trade-off across λ Values",
        color="white", fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Saved] {save_path}")


def plot_training_curves(
    tag      : str,
    history  : dict,
    save_path: Path,
) -> None:
    """Plot loss and accuracy curves for a single training run."""
    epochs_range = range(1, len(history["train_loss"]) + 1)
    fig = plt.figure(figsize=(15, 5), facecolor="#0f0f1a")
    gs  = gridspec.GridSpec(1, 3, figure=fig)

    plot_cfg = [
        ("Loss (Total)",     ["train_loss", "val_loss"],    ["#7c3aed", "#a78bfa"]),
        ("CE + Sparsity",    ["train_ce",   "train_sp"],    ["#0891b2", "#f59e0b"]),
        ("Accuracy",         ["train_acc",  "val_acc"],     ["#059669", "#34d399"]),
    ]

    for idx, (title, keys, colors) in enumerate(plot_cfg):
        ax = fig.add_subplot(gs[idx])
        ax.set_facecolor("#1a1a2e")
        for key, color in zip(keys, colors):
            label = key.replace("_", " ").title()
            ax.plot(epochs_range, history[key], color=color, lw=2, label=label)
        ax.set_title(title, color="white", fontsize=11)
        ax.set_xlabel("Epoch", color="white", fontsize=9)
        ax.tick_params(colors="white")
        ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=8)
        for spine in ax.spines.values():
            spine.set_color("#333355")

    fig.suptitle(f"Training curves — {tag}", color="white", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Saved] {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Results Table (console)
# ─────────────────────────────────────────────────────────────────────────────

def print_results_table(results: list[dict]) -> None:
    """Pretty-print a summary table of all experiments."""
    header = (
        f"{'Tag':<12} {'λ':>8} {'TestAcc%':>10} {'Sparsity%':>12} "
        f"{'ActParams':>12} {'CompRatio':>12}"
    )
    print(f"\n{'='*70}")
    print("  RESULTS SUMMARY")
    print(f"{'='*70}")
    print(header)
    print("-" * 70)
    for r in results:
        print(
            f"  {r['tag']:<10} {r['lam']:>8.0e}  "
            f"{r['accuracy']*100:>9.2f}%  "
            f"{r['sparsity']*100:>10.2f}%  "
            f"{r['active_params']:>12,}  "
            f"{r['compression']:>11.2f}x"
        )
    print(f"{'='*70}\n")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Main Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Self-Pruning Neural Network – CIFAR-10")
    parser.add_argument("--epochs",     type=int,   default=EPOCHS,      help="Training epochs per experiment")
    parser.add_argument("--batch_size", type=int,   default=BATCH_SIZE,  help="Mini-batch size")
    parser.add_argument("--lr",         type=float, default=LR,          help="Learning rate")
    parser.add_argument("--patience",   type=int,   default=PATIENCE,    help="Early-stopping patience")
    parser.add_argument("--data_dir",   type=str,   default="./data",    help="CIFAR-10 data root")
    parser.add_argument("--out_dir",    type=str,   default=str(OUT_DIR),help="Output directory for plots")
    parser.add_argument("--no_cuda",      action="store_true",             help="Force CPU even if GPU available")
    parser.add_argument("--num_workers",  type=int, default=2,             help="DataLoader workers (auto=0 on CPU)")
    args = parser.parse_args()

    # ── Setup ───────────────────────────────────────────────────────────────
    set_seed(SEED)
    OUT_DIR_PATH = Path(args.out_dir)
    OUT_DIR_PATH.mkdir(parents=True, exist_ok=True)

    device = get_device() if not args.no_cuda else torch.device("cpu")

    # On CPU: set num_workers=0 to avoid Windows multiprocessing overhead
    nw = args.num_workers if device.type == "cuda" else 0
    train_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size, data_dir=args.data_dir, num_workers=nw
    )

    # ── Experiments ──────────────────────────────────────────────────────────
    experiments = [
        (LAMBDA_LOW,  "Low-λ"),
        (LAMBDA_MED,  "Med-λ"),
        (LAMBDA_HIGH, "High-λ"),
    ]

    all_models  : list[tuple[str, SelfPruningNet]] = []
    all_results : list[dict]                        = []
    all_histories: list[tuple[str, dict]]           = []

    for lam, tag in experiments:
        model, history = train(
            lam=lam, tag=tag,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
        )

        # Final evaluation
        loss_fn = SparsityRegularizedLoss(lam=lam)
        metrics = evaluate(model, test_loader, loss_fn, device)

        result = {
            "tag"          : tag,
            "lam"          : lam,
            "accuracy"     : metrics["accuracy"],
            "sparsity"     : model.global_sparsity(),
            "active_params": model.active_params(),
            "compression"  : model.compression_ratio(),
        }
        all_models.append((tag, model))
        all_results.append(result)
        all_histories.append((tag, history))

        # Plot per-run training curves
        plot_training_curves(
            tag=tag, history=history,
            save_path=OUT_DIR_PATH / f"curves_{tag.lower().replace('-','_')}.png"
        )

    # ── Summary table ────────────────────────────────────────────────────────
    print_results_table(all_results)

    # ── Visualisations ───────────────────────────────────────────────────────
    plot_gate_histograms(
        models=all_models,
        save_path=OUT_DIR_PATH / "gate_histograms.png",
    )
    plot_sparsity_vs_accuracy(
        results=all_results,
        save_path=OUT_DIR_PATH / "sparsity_vs_accuracy.png",
    )

    print("\n✅  All experiments complete.  Results saved to:", OUT_DIR_PATH.resolve())


if __name__ == "__main__":
    main()
