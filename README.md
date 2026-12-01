### Controlled Image Generation with VAE, β-VAE and CVAE ###


## Project Summary

This project implements and evaluates VAE-based generative models for image generation on MNIST and Fashion-MNIST.

We compare:

    1. Vanilla Variational Autoencoder (VAE)
    2. β-VAE, using different KL-divergence weights
    3. Conditional VAE (CVAE), which enables class-conditioned image generation

The models are trained from scratch using PyTorch. No pre-trained generative model is used.

The project evaluates reconstruction quality, generated samples, conditional generation, latent interpolation, model size, and training time.


## External Libraries

The project uses the following external Python libraries:

    - PyTorch
    - Torchvision
    - Matplotlib
    - NumPy
    - tqdm
    - scikit-learn

These libraries are installed through `requirements.txt`.


## External Code / References

The implementation is inspired by the standard Variational Autoencoder formulation and the official PyTorch VAE example.

References:

    - Kingma, D. P., and Welling, M. Auto-Encoding Variational Bayes.
    - Higgins et al. β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework.
    - PyTorch official examples: VAE example.
    - PyTorch and Torchvision documentation.


## How to Run the Code

1. Activate the virtual environment: `python -m venv .venv` 
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
    `.\.venv\Scripts\Activate.ps1`

2. Install all required external libraries using: `pip install -r requirements.txt`

3. Quick Test Using the Provided Trained Models

The trained model checkpoints are included in the `saved_models/` folder.   These files allow the code to be executed without retraining the models.

First, create an output folder: `mkdir results\test_outputs`

Generate class-conditional MNIST samples using the trained CVAE model:

`python src\visualize.py --task conditional --checkpoint saved_models\mnist_cvae_z20_beta1.0_ep30_seed42.pt --model cvae --latent-dim 20 --output results\test_outputs\mnist_cvae_conditional.png`

Generate class-conditional Fashion-MNIST samples using the trained CVAE model:

`python src\visualize.py --task conditional --checkpoint saved_models\fashionmnist_cvae_z20_beta1.0_ep30_seed42.pt --model cvae --latent-dim 20 --output results\test_outputs\fashionmnist_cvae_conditional.png`

Generate a latent-space interpolation using the trained MNIST VAE model:

`python src\visualize.py --task interpolate --checkpoint saved_models\mnist_vae_z20_beta1.0_ep30_seed42.pt --model vae --latent-dim 20 --output results\test_outputs\mnist_vae_interpolation.png`

4. Quick Training Test

To verify that the training pipeline works, run a short 1-epoch experiment:

`python src\train.py --model vae --dataset mnist --beta 1 --epochs 1 --save-every 1`

This command automatically downloads MNIST through Torchvision if it is not already available.

5. Full Training Experiments

To reproduce the main MNIST experiments:
`python src\train.py --model vae --dataset mnist --beta 1 --latent-dim 20 --epochs 30 --save-every 10`
`python src\train.py --model vae --dataset mnist --beta 4 --latent-dim 20 --epochs 30 --save-every 10`
`python src\train.py --model vae --dataset mnist --beta 10 --latent-dim 20 --epochs 30 --save-every 10`
`python src\train.py --model cvae --dataset mnist --beta 1 --latent-dim 20 --epochs 30 --save-every 10`

To reproduce the main Fashion-MNIST experiments:
`python src\train.py --model vae --dataset fashionmnist --beta 1 --latent-dim 20 --epochs 30 --save-every 10`
`python src\train.py --model vae --dataset fashionmnist --beta 4 --latent-dim 20 --epochs 30 --save-every 10`
`python src\train.py --model vae --dataset fashionmnist --beta 10 --latent-dim 20 --epochs 30 --save-every 10`
`python src\train.py --model cvae --dataset fashionmnist --beta 1 --latent-dim 20 --epochs 30 --save-every 10`

Each training run saves its outputs inside a separate folder under results/.

6. Latent Dimension exp
`python src\train.py --model vae --dataset mnist --beta 1 --latent-dim 2 --epochs 30 --save-every 10`
`python src\train.py --model vae --dataset mnist --beta 1 --latent-dim 10 --epochs 30 --save-every 10`

6. Generate Loss Curves

Loss curves can be generated from the loss_history.csv file of each experiment.

Example for MNIST VAE:

`python src\visualize.py --task loss --csv results\mnist_vae_z20_beta1.0_ep30_seed42\loss_history.csv`

Example for Fashion-MNIST CVAE:

`python src\visualize.py --task loss --csv results\fashionmnist_cvae_z20_beta1.0_ep30_seed42\loss_history.csv`

7. Generate Qualitative Results

Generate latent interpolation for MNIST VAE:

`python src\visualize.py --task interpolate --checkpoint results\mnist_vae_z20_beta1.0_ep30_seed42\model.pt --model vae --latent-dim 20 --output results\final_figures\mnist_vae_interpolation.png`

Generate conditional samples for MNIST CVAE:

`python src\visualize.py --task conditional --checkpoint results\mnist_cvae_z20_beta1.0_ep30_seed42\model.pt --model cvae --latent-dim 20 --output results\final_figures\mnist_cvae_conditional.png`

Generate conditional samples for Fashion-MNIST CVAE:

`python src\visualize.py --task conditional --checkpoint results\fashionmnist_cvae_z20_beta1.0_ep30_seed42\model.pt --model cvae --latent-dim 20 --output results\final_figures\fashionmnist_cvae_conditional.png`

These commands create qualitative figures such as latent interpolations and class-conditioned generated samples.

8. Generate Experiment Summary Plots

First, collect all experiment summaries into one CSV file:

`Get-ChildItem -Recurse results -Filter experiment_summary.csv | ForEach-Object { Import-Csv $_.FullName } | Export-Csv results\all_experiments_summary.csv -NoTypeInformation`

Then keep only the 30-epoch experiments:

`Import-Csv results\all_experiments_summary.csv | Where-Object { $_.epochs -eq "30" } | Export-Csv results\all_experiments_summary_ep30.csv -NoTypeInformation`

Finally, generate the summary plots:

`python src\plot_summary.py --csv results\all_experiments_summary_ep30.csv --output-dir results\summary_plots_all_ep30`

**The datasets are not included in the submission .zip file MNIST and Fashion-MNIST are automatically downloaded by Torchvision when running the training scripts**