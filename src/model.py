"""
model.py

Architectures for:
1. Vanilla VAE
2. Beta-VAE
3. Conditional VAE

The Beta-VAE does not need a separate class. It is obtained by using
a beta coefficient in the VAE loss:

    loss = reconstruction_loss + beta * KL_loss

For beta = 1, the model is a standard VAE.
For beta > 1, the model behaves as a Beta-VAE.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):

    def __init__(self, latent_dim: int = 20, hidden_dim: int = 400):
        super().__init__()

        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        # Encoder
        self.fc1 = nn.Linear(784, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder
        self.fc2 = nn.Linear(latent_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 784)

    def encode(self, x: torch.Tensor):
        #encodes an input image into the latent distribution parameters.
        
        h = F.relu(self.fc1(x))
        mu = self.fc_mu(h)
        log_var = self.fc_logvar(h)
        return mu, log_var

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor):
        #z = mu + std * epsilon
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z

    def decode(self, z: torch.Tensor):
        #decodes a latent vector z back to an image
        h = F.relu(self.fc2(z))
        x_recon = torch.sigmoid(self.fc3(h))
        return x_recon

    def forward(self, x: torch.Tensor):
        
        x_flat = x.view(x.size(0), -1)

        mu, log_var = self.encode(x_flat)
        z = self.reparameterize(mu, log_var)
        recon_x = self.decode(z)

        return recon_x, mu, log_var


class CVAE(nn.Module):
    
    def __init__(
        self,
        latent_dim: int = 20,
        hidden_dim: int = 400,
        num_classes: int = 10
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # Encoder receives image + one-hot label
        self.fc1 = nn.Linear(784 + num_classes, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder receives latent vector + one-hot label
        self.fc2 = nn.Linear(latent_dim + num_classes, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 784)

    def label_to_onehot(self, labels: torch.Tensor):
        
        return F.one_hot(labels, num_classes=self.num_classes).float()

    def encode(self, x: torch.Tensor, labels: torch.Tensor):
        
        c = self.label_to_onehot(labels)
        x_cond = torch.cat([x, c], dim=1)

        h = F.relu(self.fc1(x_cond))
        mu = self.fc_mu(h)
        log_var = self.fc_logvar(h)

        return mu, log_var

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor):
        
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z

    def decode(self, z: torch.Tensor, labels: torch.Tensor):
        
        c = self.label_to_onehot(labels)
        z_cond = torch.cat([z, c], dim=1)

        h = F.relu(self.fc2(z_cond))
        x_recon = torch.sigmoid(self.fc3(h))

        return x_recon

    def forward(self, x: torch.Tensor, labels: torch.Tensor):
       
        x_flat = x.view(x.size(0), -1)

        mu, log_var = self.encode(x_flat, labels)
        z = self.reparameterize(mu, log_var)
        recon_x = self.decode(z, labels)

        return recon_x, mu, log_var


def vae_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    beta: float = 1.0
):
    """
    Total loss=reconstruction_loss + beta * KL_loss
    reconstruction_loss=Binary Cross Entropy between original and reconstructed image
    KL_loss=KL divergence between q(z|x) and N(0, I).
    β = 1 gives standard VAE.
    β > 1 gives β-VAE.
    """
    x_flat = x.view(x.size(0), -1)

    reconstruction_loss = F.binary_cross_entropy(
        recon_x,
        x_flat,
        reduction="sum"
    ) / x.size(0)

    kl_loss = -0.5 * torch.sum(
        1 + log_var - mu.pow(2) - log_var.exp()
    ) / x.size(0)

    total_loss = reconstruction_loss + beta * kl_loss

    return total_loss, reconstruction_loss, kl_loss