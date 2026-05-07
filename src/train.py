import argparse
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from dataset import STL10Colorization
from model import UNetColorizer, count_parameters


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ------------------------------------------------------------------ data
    full_dataset = STL10Colorization(root=args.data_dir, split="unlabeled", download=True)

    val_size   = int(len(full_dataset) * 0.05)
    train_size = len(full_dataset) - val_size
    train_set, val_set = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=True)

    print(f"Train: {len(train_set)}  Val: {len(val_set)}")

    # ----------------------------------------------------------------- model
    model = UNetColorizer(base_features=64).to(device)
    print(f"Parameters: {count_parameters(model):,}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}

    # --------------------------------------------------------------- training
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:3d}/{args.epochs}", leave=False, unit="batch")
        for L, ab in pbar:
            L, ab = L.to(device), ab.to(device)
            optimizer.zero_grad()
            pred = model(L)
            loss = criterion(pred, ab)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * L.size(0)
            pbar.set_postfix(loss=f"{loss.item():.5f}")

        train_loss = running_loss / len(train_set)

        # --------------------------------------------------------- validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for L, ab in val_loader:
                L, ab = L.to(device), ab.to(device)
                pred = model(L)
                val_loss += criterion(pred, ab).item() * L.size(0)
        val_loss /= len(val_set)

        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train_loss={train_loss:.5f} | val_loss={val_loss:.5f} | "
              f"{elapsed:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(args.model_dir, "best_model.pth"))

    # save final + history
    torch.save(model.state_dict(), os.path.join(args.model_dir, "final_model.pth"))

    import json
    with open(os.path.join(args.model_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nDone. Best val_loss={best_val_loss:.5f}")
    print(f"Checkpoint saved to {args.model_dir}/best_model.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train U-Net colorizer on STL-10")
    parser.add_argument("--data_dir",   default="../data",   help="Where STL-10 is stored/downloaded")
    parser.add_argument("--model_dir",  default="../models", help="Where to save checkpoints")
    parser.add_argument("--epochs",     type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr",         type=float, default=1e-3)
    # num_workers > 0 quebra no Windows com spawn — forçar 0 automaticamente
    default_workers = 0 if sys.platform == "win32" else 4
    parser.add_argument("--workers",    type=int, default=default_workers)
    args = parser.parse_args()

    os.makedirs(args.model_dir, exist_ok=True)
    train(args)
