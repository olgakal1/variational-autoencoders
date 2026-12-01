#1 final_test_loss_summary.png
#2 reconstruction_kl_summary.png
#3 runtime_summary.png
#4 parameters_summary.png

import argparse
import csv
import os

import matplotlib.pyplot as plt


def get_args():
    parser = argparse.ArgumentParser(description="Plot experiment summary results")

    parser.add_argument(
        "--csv",
        type=str,
        required=True,
        help="Path to all_experiments_summary_ep30.csv"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/summary_plots",
        help="Directory to save summary plots"
    )

    return parser.parse_args()


def read_summary(csv_path):
    rows = []

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)

        for row in reader:
            clean = {
                "run_name": row["run_name"],
                "model": row["model"],
                "dataset": row["dataset"],
                "beta": float(row["beta"]),
                "epochs": int(float(row["epochs"])),
                "latent_dim": int(float(row["latent_dim"])),
                "num_parameters": int(float(row["num_parameters"])),
                "total_training_time_sec": float(row["total_training_time_sec"]),
                "avg_epoch_time_sec": float(row["avg_epoch_time_sec"]),
                "final_test_loss": float(row["final_test_loss"]),
                "final_test_recon": float(row["final_test_recon"]),
                "final_test_kl": float(row["final_test_kl"])
            }

            rows.append(clean)

    return rows


def make_label(row):
    dataset = row["dataset"]

    if row["model"] == "cvae":
        model_name = "CVAE"
    else:
        if row["beta"] == 1.0:
            model_name = "VAE β=1"
        else:
            model_name = f"β-VAE β={row['beta']:g}"

    return f"{dataset}\n{model_name}\nz={row['latent_dim']}"


def save_bar_plot(labels, values, ylabel, title, output_path):
    plt.figure(figsize=(9, 5))

    bars = plt.bar(labels, values)

    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=20)
    plt.tight_layout()

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8
        )

    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Saved: {output_path}")


def plot_final_test_loss(rows, output_dir):
    labels = [make_label(row) for row in rows]
    values = [row["final_test_loss"] for row in rows]

    output_path = os.path.join(output_dir, "final_test_loss_summary.png")

    save_bar_plot(
        labels=labels,
        values=values,
        ylabel="Final test objective",
        title="Final Test Objective Comparison",
        output_path=output_path
    )


def plot_reconstruction_kl(rows, output_dir):
    labels = [make_label(row) for row in rows]
    recon_values = [row["final_test_recon"] for row in rows]
    kl_values = [row["final_test_kl"] for row in rows]

    x = list(range(len(labels)))
    width = 0.35

    plt.figure(figsize=(9, 5))

    bars1 = plt.bar(
        [i - width / 2 for i in x],
        recon_values,
        width=width,
        label="Reconstruction"
    )

    bars2 = plt.bar(
        [i + width / 2 for i in x],
        kl_values,
        width=width,
        label="KL"
    )

    plt.xticks(x, labels, rotation=20)
    plt.ylabel("Final test component")
    plt.title("Reconstruction–KL Trade-off")
    plt.legend()
    plt.tight_layout()

    for bar, value in zip(bars1, recon_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8
        )

    for bar, value in zip(bars2, kl_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8
        )

    output_path = os.path.join(output_dir, "reconstruction_kl_summary.png")
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Saved: {output_path}")


def plot_runtime(rows, output_dir):
    labels = [make_label(row) for row in rows]
    values = [row["total_training_time_sec"] / 60.0 for row in rows]

    output_path = os.path.join(output_dir, "runtime_summary.png")

    save_bar_plot(
        labels=labels,
        values=values,
        ylabel="Training time (minutes)",
        title="Total Training Time",
        output_path=output_path
    )


def plot_parameters(rows, output_dir):
    labels = [make_label(row) for row in rows]
    values = [row["num_parameters"] / 1000.0 for row in rows]

    output_path = os.path.join(output_dir, "parameters_summary.png")

    save_bar_plot(
        labels=labels,
        values=values,
        ylabel="Trainable parameters (thousands)",
        title="Model Size Comparison",
        output_path=output_path
    )

def plot_latent_dimension(rows, output_dir):
    latent_rows = [
        row for row in rows
        if row["dataset"] == "mnist"
        and row["model"] == "vae"
        and row["beta"] == 1.0
        and row["latent_dim"] in [2, 10, 20]
    ]

    latent_rows = sorted(latent_rows, key=lambda r: r["latent_dim"])

    if len(latent_rows) == 0:
        print("No latent dimension rows found. Skipping latent dimension plot.")
        return

    labels = [f"z={row['latent_dim']}" for row in latent_rows]
    values = [row["final_test_loss"] for row in latent_rows]

    output_path = os.path.join(output_dir, "latent_dimension_summary.png")

    save_bar_plot(
        labels=labels,
        values=values,
        ylabel="Final test objective",
        title="Effect of Latent Dimension on MNIST VAE",
        output_path=output_path
    )
    
    
def main():
    args = get_args()

    os.makedirs(args.output_dir, exist_ok=True)

    rows = read_summary(args.csv)

    # Sort results VAE beta=1, beta=4, beta=10, CVAE
    rows = sorted(
        rows,
        key=lambda r: (
            r["dataset"],
            1 if r["model"] == "cvae" else 0,
            r["beta"]
        )
    )

    main_rows = [row for row in rows if row["latent_dim"] == 20]
    
    plot_final_test_loss(main_rows, args.output_dir)
    plot_reconstruction_kl(main_rows, args.output_dir)
    plot_runtime(main_rows, args.output_dir)
    plot_parameters(main_rows, args.output_dir)
    plot_latent_dimension(rows, args.output_dir)


if __name__ == "__main__":
    main()