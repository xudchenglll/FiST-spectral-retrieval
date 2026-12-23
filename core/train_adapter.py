"""
train_adapter.py - 训练 Adapter 网络进行域对齐

在冻结的 PiST 嵌入上训练轻量级 Adapter，
将 ICEBERG 预测谱图嵌入映射到真实谱图嵌入空间。

使用方法:
    python train_adapter.py --cache ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/ch4_domain_gap/cache/paired_embeddings.npz --adapter-type bottleneck --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/ch4_domain_gap/models
"""

import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =============================================================================
# Adapter Network Definitions
# =============================================================================

class LinearAdapter(nn.Module):
    """Linear Adapter: 512 → 512 + LayerNorm + Residual"""
    def __init__(self, dim=512):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x + self.linear(x))


class MLPAdapter(nn.Module):
    """MLP Adapter: 512 → 1024 → 512, GELU + LayerNorm + Residual"""
    def __init__(self, dim=512, hidden_dim=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x + self.net(x))


class BottleneckAdapter(nn.Module):
    """
    Bottleneck Adapter with learnable residual scale + L2 normalization.

    Architecture:
        Input (512) → LayerNorm → Down(512→bottleneck) → GELU
        → [MLP Block: bottleneck→hidden→bottleneck] × N (with inner residual)
        → Up(bottleneck→512) → Dropout
        → α * Adapter(x) + x → L2 Normalize → Output (512)

    Key improvements over Linear/MLP:
        1. Bottleneck compression forces learning low-rank domain shift
        2. Learnable residual scale α (init 0.1) for stable training
        3. Built-in L2 normalization (consistent with cosine retrieval)
        4. Near-zero up-projection init (starts near identity mapping)
    """
    def __init__(self, dim=512, bottleneck_dim=64, hidden_dim=128,
                 num_mlp_layers=1, dropout=0.1, scale_init=0.1):
        super().__init__()
        self.dim = dim

        # Input normalization
        self.input_norm = nn.LayerNorm(dim)

        # Down projection: 512 → bottleneck
        self.down_proj = nn.Linear(dim, bottleneck_dim)
        self.activation = nn.GELU()

        # Optional MLP blocks in bottleneck space (with inner residual)
        self.mlp_blocks = nn.ModuleList()
        for _ in range(num_mlp_layers):
            self.mlp_blocks.append(nn.Sequential(
                nn.Linear(bottleneck_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, bottleneck_dim),
            ))
            self.mlp_blocks.append(nn.LayerNorm(bottleneck_dim))

        # Up projection: bottleneck → 512
        self.up_proj = nn.Linear(bottleneck_dim, dim)

        # Dropout before residual
        self.dropout = nn.Dropout(dropout)

        # Learnable residual scale (init small → start near identity)
        self.residual_scale = nn.Parameter(
            torch.tensor(scale_init, dtype=torch.float32)
        )

        self._init_weights()

    def _init_weights(self):
        # Down projection: Xavier
        nn.init.xavier_uniform_(self.down_proj.weight)
        nn.init.zeros_(self.down_proj.bias)
        # Up projection: near-zero so initial output ≈ identity
        nn.init.normal_(self.up_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.up_proj.bias)
        # MLP blocks: Xavier
        for layer in self.mlp_blocks:
            if isinstance(layer, nn.Sequential):
                for sub in layer:
                    if isinstance(sub, nn.Linear):
                        nn.init.xavier_uniform_(sub.weight)
                        nn.init.zeros_(sub.bias)

    def forward(self, x):
        residual = x

        # Input norm → down → activation
        h = self.input_norm(x)
        h = self.activation(self.down_proj(h))

        # MLP blocks with inner residual
        for i, layer in enumerate(self.mlp_blocks):
            if isinstance(layer, nn.Sequential):
                h = h + layer(h)   # inner residual
            else:
                h = layer(h)       # LayerNorm

        # Up → dropout → outer residual
        h = self.up_proj(h)
        h = self.dropout(h)
        out = self.residual_scale * h + residual

        # L2 normalize (consistent with cosine retrieval)
        out = nn.functional.normalize(out, p=2, dim=-1)
        return out


def create_adapter(adapter_type, dim=512):
    if adapter_type == "linear":
        return LinearAdapter(dim)
    elif adapter_type == "mlp":
        return MLPAdapter(dim)
    elif adapter_type == "bottleneck":
        return BottleneckAdapter(dim)
    else:
        raise ValueError(f"Unknown adapter type: {adapter_type}")


# =============================================================================
# Dataset
# =============================================================================

class PairedEmbeddingDataset(Dataset):
    """Dataset of (pred_embedding, real_embedding) pairs."""
    def __init__(self, pred_emb, real_emb):
        self.pred = torch.from_numpy(pred_emb).float()
        self.real = torch.from_numpy(real_emb).float()

    def __len__(self):
        return len(self.pred)

    def __getitem__(self, idx):
        return self.pred[idx], self.real[idx]


# =============================================================================
# Training
# =============================================================================

def train_adapter(args):
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load cached embeddings
    print("[1] Loading cached embeddings ...")
    data = np.load(args.cache, allow_pickle=True)
    pred_emb = data["pred_emb"]
    real_emb = data["real_emb"]
    splits = data["splits"]

    dim = pred_emb.shape[1]
    print(f"  Embedding dim: {dim}")
    print(f"  Total pairs: {len(pred_emb):,}")

    # Split into train / val
    train_mask = (splits == "train") | (splits == "val")
    test_mask = splits == "test"

    # Use 90% of train+val for training, 10% for validation
    train_indices = np.where(train_mask)[0]
    np.random.seed(42)
    np.random.shuffle(train_indices)
    split_point = int(len(train_indices) * 0.9)
    tr_idx = train_indices[:split_point]
    va_idx = train_indices[split_point:]

    print(f"  Train: {len(tr_idx):,}, Val: {len(va_idx):,}, Test: {test_mask.sum():,}")

    train_ds = PairedEmbeddingDataset(pred_emb[tr_idx], real_emb[tr_idx])
    val_ds = PairedEmbeddingDataset(pred_emb[va_idx], real_emb[va_idx])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False)

    # Create adapter
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = create_adapter(args.adapter_type, dim).to(device)
    n_params = sum(p.numel() for p in adapter.parameters())
    print(f"\n[2] Adapter: {args.adapter_type}, params: {n_params:,}")

    optimizer = torch.optim.Adam(adapter.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)

    mse_loss = nn.MSELoss()
    cos_loss = nn.CosineEmbeddingLoss()

    # Training loop
    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_cosine": []}

    print(f"\n[3] Training for {args.epochs} epochs ...")
    for epoch in range(1, args.epochs + 1):
        # --- Train ---
        adapter.train()
        epoch_loss = 0
        n_batches = 0
        for pred_batch, real_batch in train_loader:
            pred_batch = pred_batch.to(device)
            real_batch = real_batch.to(device)

            adapted = adapter(pred_batch)

            loss_mse = mse_loss(adapted, real_batch)
            target = torch.ones(len(pred_batch), device=device)
            loss_cos = cos_loss(adapted, real_batch, target)
            loss = args.alpha * loss_mse + args.beta * loss_cos

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_train = epoch_loss / n_batches

        # --- Validate ---
        adapter.eval()
        val_losses = []
        val_cosines = []
        with torch.no_grad():
            for pred_batch, real_batch in val_loader:
                pred_batch = pred_batch.to(device)
                real_batch = real_batch.to(device)
                adapted = adapter(pred_batch)

                loss_mse = mse_loss(adapted, real_batch)
                target = torch.ones(len(pred_batch), device=device)
                loss_cos = cos_loss(adapted, real_batch, target)
                val_losses.append((args.alpha * loss_mse + args.beta * loss_cos).item())

                cos_sim = torch.nn.functional.cosine_similarity(adapted, real_batch).mean()
                val_cosines.append(cos_sim.item())

        avg_val = np.mean(val_losses)
        avg_cos = np.mean(val_cosines)
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["val_cosine"].append(avg_cos)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{args.epochs} | "
                  f"Train: {avg_train:.6f} | Val: {avg_val:.6f} | "
                  f"Val Cos: {avg_cos:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")

        # Early stopping
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            torch.save({
                "adapter_state_dict": adapter.state_dict(),
                "adapter_type": args.adapter_type,
                "dim": dim,
                "epoch": epoch,
                "val_loss": avg_val,
                "val_cosine": avg_cos,
            }, output_path / f"best_adapter_{args.adapter_type}.pt")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Save history
    with open(output_path / f"history_{args.adapter_type}.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n[DONE] Best val loss: {best_val_loss:.6f}")
    print(f"  Saved: {output_path / f'best_adapter_{args.adapter_type}.pt'}")


def main():
    parser = argparse.ArgumentParser(description="Train Domain Adapter")
    parser.add_argument("--cache", type=str, required=True,
                        help="Path to paired_embeddings.npz")
    parser.add_argument("--adapter-type", type=str, default="mlp",
                        choices=["linear", "mlp", "bottleneck"])
    parser.add_argument("--output-dir", type=str, default="./eva/ch4_adapter/models")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--alpha", type=float, default=1.0, help="MSE loss weight")
    parser.add_argument("--beta", type=float, default=0.5, help="Cosine loss weight")
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    train_adapter(args)


if __name__ == "__main__":
    main()
