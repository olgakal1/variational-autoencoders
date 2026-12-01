import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.optim as optim
#from torch.utils.data import DataLoader
#from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

from model import VAE, CVAE, vae_loss
from data import get_loaders


def get_args():
    parser = argparse.ArgumentParser(
        description="Train VAE, Beta-VAE, or CVAE on MNIST / Fashion-MNIST"
    )

    parser.add_argument("--model", type=str, default="vae", choices=["vae", "cvae"])
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "fashionmnist"])
    parser.add_argument("--latent-dim", type=int, default=20)
    parser.add_argument("--hidden-dim", type=int, default=400)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--saved-models-dir", type=str, default="saved_models")

    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_epoch(model, loader, optimizer, device, beta, is_cvae):
    model.train()

    total_loss_sum = 0.0
    recon_loss_sum = 0.0
    kl_loss_sum = 0.0

    for x, labels in tqdm(loader, desc="Training", leave=False):
        x = x.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        if is_cvae:
            recon_x, mu, log_var = model(x, labels)
        else:
            recon_x, mu, log_var = model(x)

        loss, recon_loss, kl_loss = vae_loss(recon_x, x, mu, log_var, beta=beta)

        loss.backward()
        optimizer.step()

        total_loss_sum += loss.item()
        recon_loss_sum += recon_loss.item()
        kl_loss_sum += kl_loss.item()

    num_batches = len(loader)

    return (
        total_loss_sum / num_batches,
        recon_loss_sum / num_batches,
        kl_loss_sum / num_batches
    )


@torch.no_grad()
def test_epoch(model, loader, device, beta, is_cvae):
    model.eval()

    total_loss_sum = 0.0
    recon_loss_sum = 0.0
    kl_loss_sum = 0.0

    for x, labels in tqdm(loader, desc="Testing", leave=False):
        x = x.to(device)
        labels = labels.to(device)

        if is_cvae:
            recon_x, mu, log_var = model(x, labels)
        else:
            recon_x, mu, log_var = model(x)

        loss, recon_loss, kl_loss = vae_loss(recon_x, x, mu, log_var, beta=beta)

        total_loss_sum += loss.item()
        recon_loss_sum += recon_loss.item()
        kl_loss_sum += kl_loss.item()

    num_batches = len(loader)

    return (
        total_loss_sum / num_batches,
        recon_loss_sum / num_batches,
        kl_loss_sum / num_batches
    )


@torch.no_grad()
def save_reconstructions(model, loader, device, results_dir, epoch, is_cvae, n=16):
    model.eval()

    x, labels = next(iter(loader))
    x = x[:n].to(device)
    labels = labels[:n].to(device)

    if is_cvae:
        recon_x, _, _ = model(x, labels)
    else:
        recon_x, _, _ = model(x)

    recon_x = recon_x.view(n, 1, 28, 28)
    comparison = torch.cat([x, recon_x], dim=0)

    save_path = os.path.join(results_dir, f"reconstruction_epoch_{epoch:03d}.png")
    save_image(comparison, save_path, nrow=n)


@torch.no_grad()
def save_generated_samples(model, device, results_dir, epoch, is_cvae, latent_dim):
    model.eval()

    if is_cvae:
        n_per_class = 10
        num_classes = 10
        total_samples = n_per_class * num_classes

        z = torch.randn(total_samples, latent_dim).to(device)
        labels = torch.arange(num_classes).repeat_interleave(n_per_class).to(device)

        samples = model.decode(z, labels)
        samples = samples.view(total_samples, 1, 28, 28)

        save_path = os.path.join(results_dir, f"conditional_samples_epoch_{epoch:03d}.png")
        save_image(samples, save_path, nrow=n_per_class)

    else:
        total_samples = 64
        z = torch.randn(total_samples, latent_dim).to(device)

        samples = model.decode(z)
        samples = samples.view(total_samples, 1, 28, 28)

        save_path = os.path.join(results_dir, f"generated_samples_epoch_{epoch:03d}.png")
        save_image(samples, save_path, nrow=8)


def save_history_csv(history, results_dir):
    csv_path = os.path.join(results_dir, "loss_history.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_recon",
                "train_kl",
                "test_loss",
                "test_recon",
                "test_kl",
                "epoch_time_sec"
            ]
        )

        writer.writeheader()
        writer.writerows(history)


def save_experiment_summary(
    args,
    run_name,
    results_dir,
    num_parameters,
    total_training_time_sec,
    history
):
    summary_path = os.path.join(results_dir, "experiment_summary.csv")
    final = history[-1]

    row = {
        "run_name": run_name,
        "model": args.model,
        "dataset": args.dataset,
        "latent_dim": args.latent_dim,
        "hidden_dim": args.hidden_dim,
        "beta": args.beta,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": args.seed,
        "num_parameters": num_parameters,
        "total_training_time_sec": total_training_time_sec,
        "avg_epoch_time_sec": total_training_time_sec / args.epochs,
        "final_train_loss": final["train_loss"],
        "final_train_recon": final["train_recon"],
        "final_train_kl": final["train_kl"],
        "final_test_loss": final["test_loss"],
        "final_test_recon": final["test_recon"],
        "final_test_kl": final["test_kl"]
    }

    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)

    return summary_path


def main():
    args = get_args()

    set_seed(args.seed)

    use_cuda = (not args.no_cuda) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    is_cvae = args.model == "cvae"

    run_name = (
        f"{args.dataset}_"
        f"{args.model}_"
        f"z{args.latent_dim}_"
        f"beta{args.beta}_"
        f"ep{args.epochs}_"
        f"seed{args.seed}"
    )

    results_dir = os.path.join(args.results_dir, run_name)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(args.saved_models_dir, exist_ok=True)

    train_loader, test_loader = get_loaders(
        dataset=args.dataset,
        batch_size=args.batch_size
    )

    if is_cvae:
        model = CVAE(
            latent_dim=args.latent_dim,
            hidden_dim=args.hidden_dim,
            num_classes=10
        ).to(device)
    else:
        model = VAE(
            latent_dim=args.latent_dim,
            hidden_dim=args.hidden_dim
        ).to(device)

    num_parameters = count_parameters(model)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    print("=" * 70)
    print("Training configuration")
    print("=" * 70)
    print(f"Model:          {args.model}")
    print(f"Dataset:        {args.dataset}")
    print(f"Latent dim:     {args.latent_dim}")
    print(f"Hidden dim:     {args.hidden_dim}")
    print(f"Beta:           {args.beta}")
    print(f"Epochs:         {args.epochs}")
    print(f"Batch size:     {args.batch_size}")
    print(f"Learning rate:  {args.lr}")
    print(f"Device:         {device}")
    print(f"Parameters:     {num_parameters:,}")
    print(f"Results:        {results_dir}")
    print("=" * 70)

    history = []

    total_start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        epoch_start_time = time.time()

        train_loss, train_recon, train_kl = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            beta=args.beta,
            is_cvae=is_cvae
        )

        test_loss, test_recon, test_kl = test_epoch(
            model=model,
            loader=test_loader,
            device=device,
            beta=args.beta,
            is_cvae=is_cvae
        )

        epoch_time_sec = time.time() - epoch_start_time

        print(
            f"Train Loss: {train_loss:.2f} | "
            f"Recon: {train_recon:.2f} | "
            f"KL: {train_kl:.2f}"
        )

        print(
            f"Test  Loss: {test_loss:.2f} | "
            f"Recon: {test_recon:.2f} | "
            f"KL: {test_kl:.2f}"
        )

        print(f"Epoch time: {epoch_time_sec:.2f} sec")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_recon": train_recon,
            "train_kl": train_kl,
            "test_loss": test_loss,
            "test_recon": test_recon,
            "test_kl": test_kl,
            "epoch_time_sec": epoch_time_sec
        })

        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_reconstructions(
                model=model,
                loader=test_loader,
                device=device,
                results_dir=results_dir,
                epoch=epoch,
                is_cvae=is_cvae
            )

            save_generated_samples(
                model=model,
                device=device,
                results_dir=results_dir,
                epoch=epoch,
                is_cvae=is_cvae,
                latent_dim=args.latent_dim
            )

    total_training_time_sec = time.time() - total_start_time

    save_history_csv(history, results_dir)

    model_path = os.path.join(results_dir, "model.pt")
    torch.save(model.state_dict(), model_path)

    backup_model_path = os.path.join(args.saved_models_dir, f"{run_name}.pt")
    torch.save(model.state_dict(), backup_model_path)

    config_data = vars(args).copy()
    config_data["run_name"] = run_name
    config_data["num_parameters"] = num_parameters
    config_data["total_training_time_sec"] = total_training_time_sec
    config_data["avg_epoch_time_sec"] = total_training_time_sec / args.epochs

    config_path = os.path.join(results_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config_data, f, indent=4)

    summary_path = save_experiment_summary(
        args=args,
        run_name=run_name,
        results_dir=results_dir,
        num_parameters=num_parameters,
        total_training_time_sec=total_training_time_sec,
        history=history
    )

    print("\nTraining finished.")
    print(f"Total training time: {total_training_time_sec:.2f} sec")
    print(f"Average epoch time:  {total_training_time_sec / args.epochs:.2f} sec")
    print(f"Model saved at:      {model_path}")
    print(f"Backup saved at:     {backup_model_path}")
    print(f"Loss history saved:  {os.path.join(results_dir, 'loss_history.csv')}")
    print(f"Summary saved:       {summary_path}")


if __name__ == "__main__":
    main()