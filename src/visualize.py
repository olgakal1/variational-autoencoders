#Creates plots and visualizations for the VAE, Beta-VAE, CVAE 

# loss --> plot train/test loss and loss components
# compare --> compare final test losses across experiments
# interpolate --> latent-space interpolation
# conditional --> CVAE conditional generation 

import argparse
import csv
import os

import matplotlib.pyplot as plt
import torch

from model import VAE, CVAE
from data import class_names

def get_args():
    parser = argparse.ArgumentParser(description="Visualizations for VAE project")

    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["loss", "compare", "interpolate", "conditional"],
        help="Visualization task"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model.pt"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="vae",
        choices=["vae", "cvae"],
        help="Model type"
    )

    parser.add_argument(
        "--latent-dim",
        type=int,
        default=20,
        help="Latent dimension used during training"
    )

    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=400,
        help="Hidden dimension used during training"
    )

    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to loss_history.csv"
    )

    parser.add_argument(
        "--csv-list",
        nargs="+",
        default=None,
        help="List of CSV files for comparison"
    )

    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Labels for comparison plot"
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output image path"
    )

    parser.add_argument(
        "--digit",
        type=int,
        default=7,
        help="Class used for CVAE interpolation"
    )

    parser.add_argument(
        "--no-cuda",
        action="store_true",
        help="Disable CUDA"
    )

    return parser.parse_args()


def get_device(no_cuda):
    use_cuda = (not no_cuda) and torch.cuda.is_available()
    return torch.device("cuda" if use_cuda else "cpu")

def ensure_output_dir(output_path):
    folder = os.path.dirname(output_path)
    if folder:
        os.makedirs(folder, exist_ok=True)

def load_model(checkpoint, model_type, latent_dim, hidden_dim, device):
    if model_type == "cvae":
        model = CVAE(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            num_classes=10
        )
    else:
        model = VAE(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim
        )

    state_dict = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model


def read_history(csv_path):
    history = {
        "epoch": [],
        "train_loss": [],
        "train_recon": [],
        "train_kl": [],
        "test_loss": [],
        "test_recon": [],
        "test_kl": []
    }

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)

        for row in reader:
            for key in history.keys():
                if key == "epoch":
                    history[key].append(int(row[key]))
                else:
                    history[key].append(float(row[key]))

    return history


def plot_loss(csv_path, output_path):
    history = read_history(csv_path)

    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["train_loss"], label="Train loss")
    plt.plot(history["epoch"], history["test_loss"], label="Test loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train and Test Loss")
    plt.legend()
    plt.tight_layout()
    ensure_output_dir(output_path)
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Saved: {output_path}")

    components_path = output_path.replace(".png", "_components.png")

    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["train_recon"], label="Train reconstruction")
    plt.plot(history["epoch"], history["train_kl"], label="Train KL")
    plt.plot(history["epoch"], history["test_recon"], label="Test reconstruction")
    plt.plot(history["epoch"], history["test_kl"], label="Test KL")
    plt.xlabel("Epoch")
    plt.ylabel("Loss component")
    plt.title("Reconstruction and KL Loss")
    plt.legend()
    plt.tight_layout()
    ensure_output_dir(output_path)
    plt.savefig(components_path, dpi=150)
    plt.close()

    print(f"Saved: {components_path}")


def plot_compare(csv_list, labels, output_path):
    final_test_losses = []
    final_recon_losses = []
    final_kl_losses = []

    for csv_path in csv_list:
        history = read_history(csv_path)

        final_test_losses.append(history["test_loss"][-1])
        final_recon_losses.append(history["test_recon"][-1])
        final_kl_losses.append(history["test_kl"][-1])

    x = range(len(labels))

    plt.figure(figsize=(9, 5))
    plt.bar(x, final_test_losses)
    plt.xticks(x, labels, rotation=20)
    plt.ylabel("Final test loss")
    plt.title("Final Test Loss Comparison")
    plt.tight_layout()
    ensure_output_dir(output_path)
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Saved: {output_path}")

    components_path = output_path.replace(".png", "_components.png")

    width = 0.35
    x1 = [i - width / 2 for i in x]
    x2 = [i + width / 2 for i in x]

    plt.figure(figsize=(9, 5))
    plt.bar(x1, final_recon_losses, width=width, label="Reconstruction")
    plt.bar(x2, final_kl_losses, width=width, label="KL")
    plt.xticks(x, labels, rotation=20)
    plt.ylabel("Final test component loss")
    plt.title("Final Reconstruction and KL Comparison")
    plt.legend()
    plt.tight_layout()
    ensure_output_dir(output_path)
    plt.savefig(components_path, dpi=150)
    plt.close()

    print(f"Saved: {components_path}")


@torch.no_grad()
def plot_interpolation(model, model_type, device, output_path, digit=7, steps=10):
    z_start = torch.randn(1, model.latent_dim).to(device)
    z_end = torch.randn(1, model.latent_dim).to(device)

    alphas = torch.linspace(0, 1, steps).to(device)
    images = []

    for alpha in alphas:
        z = (1 - alpha) * z_start + alpha * z_end

        if model_type == "cvae":
            labels = torch.tensor([digit], dtype=torch.long).to(device)
            img = model.decode(z, labels)
        else:
            img = model.decode(z)

        img = img.view(28, 28).cpu()
        images.append(img)

    plt.figure(figsize=(steps * 1.3, 2))

    for i, img in enumerate(images):
        plt.subplot(1, steps, i + 1)
        plt.imshow(img, cmap="gray")
        plt.axis("off")
        plt.title(str(i + 1))

    plt.suptitle("Latent Space Interpolation")
    plt.tight_layout()
    ensure_output_dir(output_path)
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Saved: {output_path}")


@torch.no_grad()
def plot_conditional_generation(model, device, output_path, n_per_class=10):
    total_samples = 10 * n_per_class

    z = torch.randn(total_samples, model.latent_dim).to(device)

    labels = torch.arange(10).repeat_interleave(n_per_class)
    labels = labels.to(device)

    samples = model.decode(z, labels)
    samples = samples.view(total_samples, 28, 28).cpu()

    plt.figure(figsize=(n_per_class * 1.2, 12))

    for i in range(total_samples):
        plt.subplot(10, n_per_class, i + 1)
        plt.imshow(samples[i], cmap="gray")
        plt.axis("off")

        if i % n_per_class == 0:
            digit = i // n_per_class
            plt.ylabel(str(digit), rotation=0, labelpad=12)

    plt.suptitle("CVAE Conditional Generation")
    plt.tight_layout()
    ensure_output_dir(output_path)
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Saved: {output_path}")


def default_output_from_csv(csv_path, filename):
    folder = os.path.dirname(csv_path)
    return os.path.join(folder, filename)


def default_output_from_checkpoint(checkpoint, filename):
    folder = os.path.dirname(checkpoint)
    return os.path.join(folder, filename)


def main():
    args = get_args()
    device = get_device(args.no_cuda)

    if args.task == "loss":
        if args.csv is None:
            raise ValueError("For --task loss you must provide --csv")

        output_path = args.output or default_output_from_csv(
            args.csv,
            "loss_curves.png"
        )

        plot_loss(args.csv, output_path)
        return

    if args.task == "compare":
        if args.csv_list is None or args.labels is None:
            raise ValueError("For --task compare provide --csv-list and --labels")

        if len(args.csv_list) != len(args.labels):
            raise ValueError("csv-list and labels must have the same length")

        output_path = args.output or "results/comparison_final_test_loss.png"

        plot_compare(args.csv_list, args.labels, output_path)
        return

    if args.checkpoint is None:
        raise ValueError("For this task you must provide --checkpoint")

    model = load_model(
        checkpoint=args.checkpoint,
        model_type=args.model,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        device=device
    )

    if args.task == "interpolate":
        output_path = args.output or default_output_from_checkpoint(
            args.checkpoint,
            "interpolation.png"
        )

        plot_interpolation(
            model=model,
            model_type=args.model,
            device=device,
            output_path=output_path,
            digit=args.digit
        )

    elif args.task == "conditional":
        if args.model != "cvae":
            raise ValueError("Conditional generation requires --model cvae")

        output_path = args.output or default_output_from_checkpoint(
            args.checkpoint,
            "conditional_generation.png"
        )

        plot_conditional_generation(
            model=model,
            device=device,
            output_path=output_path
        )


if __name__ == "__main__":
    main()