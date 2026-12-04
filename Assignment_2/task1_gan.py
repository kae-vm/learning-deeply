# -*- coding: utf-8 -*-
"""
# Task 1 GAN

Structure:
1. Load libraries, seed, device
2. Dataset and Pre-Processing
3. Helper functions
4. Training function
5. GAN architectures and experiments
   - 5.1 Architecture A (baseline notebook): V1
   - 5.2 Architecture B (DCGAN kernel 4x4, BatchNorm): V2 (25 ep), V3 (50 ep), V4 (+ label smoothing)
   - 5.3 Architecture C (DCGAN kernel 4x4, BatchNorm, label smoothing, depth generator): V5
   - 5.4 Architecture D (DCGAN kernel 4x4, BatchNorm, label smoothing, channels): V6, V7 (+ smaller lr for discriminator), V8 (+ data agumentation)
   - 5.5 Final model choice
6. Latent space exploration
"""

"""
###############################################################
# 1. Load Libraries, Seed and Device (Google Colab)
###############################################################
"""

###############################################################
# Importing necessary libraries
###############################################################
import os
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import kagglehub
import random
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image, make_grid

# Setting a seed for reproducibility
random.seed(99)
np.random.seed(99)
torch.manual_seed(99)

# Set device (use GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Results folder for all GAN figures and weights:
# - If on Google Colab: mount Google Drive and save there (Colab files are deleted when the runtime stops)
# - If on PC: save in a local folder next to the notebook
try:
    from google.colab import drive
    drive.mount('/content/drive')
    SAVE_DIR = "/content/drive/MyDrive/results_gan"
except ImportError:
    SAVE_DIR = "results_gan"
os.makedirs(SAVE_DIR, exist_ok=True)
print(f"Results are saved in: {os.path.abspath(SAVE_DIR)}")


"""
###############################################################
# 2. Dataset and Pre-Processing
###############################################################
"""

###############################################################
# Getting the data
###############################################################

# Download the dataset from Kaggle
path = kagglehub.dataset_download("gpiosenka/butterfly-images40-species")

# This dataset contains: 12594 train, 500 test, 500 validation images 224 X 224 X 3 jpg format

# Inspect the raw data
train_raw = datasets.ImageFolder(root=os.path.join(path, "train"))
valid_raw = datasets.ImageFolder(root=os.path.join(path, "valid"))
test_raw = datasets.ImageFolder(root=os.path.join(path, "test"))

print(f"Number of training samples: {len(train_raw)}, Number of valid samples: {len(valid_raw)}, Number of test samples: {len(test_raw)}")
print(f"Number of species (classes): {len(train_raw.classes)}")

# Inspect one image (just to check)
img, label = train_raw[99]
print(f"Check one image: Type: {type(img)}, size (width, height): {img.size}, mode: {img.mode}, species: {train_raw.classes[label]}")

###############################################################
# Exploring the data
###############################################################

# Printing 8 random images from the training set (in their original resolution)
random_indices = random.sample(range(len(train_raw)), 8)
fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for ax, i in zip(axes.flat, random_indices):
    img, label = train_raw[i]
    ax.imshow(img)
    ax.set_title(train_raw.classes[label], fontsize=8)
    ax.axis('off')

plt.suptitle("Butterfly dataset")
plt.tight_layout()
plt.show()

###############################################################
# Resize to 64x64, normalize to [-1, 1], and DataLoader
###############################################################

# Resize the images to 64x64, convert them to PyTorch tensors and scale them to [-1, 1]
transform = transforms.Compose([
    transforms.Resize((64, 64)), #resize from 224x224 to 64x64
    transforms.ToTensor(), #convert them to tensors
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)), #normalise from [0, 1] to [-1, 1] (to match tanh)
])


# GAN only needs train set (doesn't use validation and test set)
train = datasets.ImageFolder(root=os.path.join(path, "train"), transform=transform)

# Set up the dataloader for training
batch_size = 64  #same as notebook for GAN

train_loader = DataLoader(train, batch_size=batch_size,
                          shuffle=True, #reorder
                          drop_last=True, #drop the last incomplete batch (same as notebook)
                          pin_memory=True) #transfer batches from CPU to GPU (faster)

print("Dataset loaded successfully.")

"""# 3. Helper functions

- `grid_plot`: plotting function from the notebook (used during training).
- `plot_training_history`: plot losses and discriminator outputs over the epochs (used during training).
- `show_grid`: plot grid of generated images (used for the latent space exploration).
- `save_version`: save weights, losses, and discriminator outputs to results_gan folder.

"""

###############################################################
# Plotting function (from notebook)
###############################################################
def grid_plot(images, epoch='', name='', n=3, save=False, scale=False, filename='generated_plot.png'):
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().numpy()

    #Transpose back from (N, C, H, W) to (N, H, W, C) for matplotlib
    if images.ndim == 4 and images.shape[1] in [1, 3]:
        images = np.transpose(images, (0, 2, 3, 1))

    if scale:
        #Rescale from [-1, 1] to [0, 1] for plotting
        images = (images + 1.0) / 2.0
    images = np.clip(images, 0.0, 1.0)

    fig, axes = plt.subplots(n, n, figsize=(6, 6))
    for index, ax in enumerate(axes.flat):
        if index < len(images):
            ax.imshow(images[index])
        ax.axis('off')
    fig.suptitle(f"{name} {epoch}", fontsize=14)
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(SAVE_DIR, filename), dpi=300) #save in SAVE_DIR
    plt.show()

###############################################################
# Plot the Loss function and the Mean Discriminator Output over the epochs
###############################################################
def plot_training_history(d_loss_history, g_loss_history, d_real_history, d_fake_history, version='v1'):
    epochs_range = range(1, len(d_loss_history) + 1)

    # Plot the Discriminator and Generator Losses over the epochs
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, d_loss_history, marker='o', label='Discriminator loss')
    plt.plot(epochs_range, g_loss_history, marker='o', label='Generator loss')
    plt.xlabel("Epoch")
    plt.ylabel("BCE Loss")
    plt.title(f"GAN Training Loss ({version})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"gan_{version}_training_loss.png"), dpi=300)
    plt.show()

    # Plot the Discriminator average output over the epochs
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, d_real_history, marker='o', label='D(x): real images')
    plt.plot(epochs_range, d_fake_history, marker='o', label='D(G(z)): generated images')
    plt.axhline(0.5, linestyle='--', color='grey', label='Equilibrium (0.5)')
    plt.xlabel("Epoch")
    plt.ylabel("Mean discriminator output")
    plt.title(f"GAN Discriminator Outputs ({version})")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"gan_{version}_discriminator_outputs.png"), dpi=300)
    plt.show()

###############################################################
# Plot a batch of images in a grid (for latent space exploration)
###############################################################

def show_grid(images, nrow, title, filename, cell_size=1.2):
    images = images.detach().cpu()
    images = ((images + 1.0) / 2.0).clamp(0.0, 1.0) #Rescale from [-1, 1] back to [0, 1]
    grid = make_grid(images, nrow=nrow, padding=2, pad_value=1.0) #(3, H, W) image
    n_rows = int(np.ceil(len(images) / nrow))
    plt.figure(figsize=(nrow * cell_size, n_rows * cell_size + 0.6))
    plt.imshow(grid.permute(1, 2, 0).numpy()) #Transpose (C, H, W) to (H, W, C) for matplotlib
    plt.axis('off')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, filename), dpi=300, bbox_inches='tight')
    plt.show()

###############################################################
# Save the weights and the training history
###############################################################

def save_version(version, generator, discriminator, history):
    weights_dir = os.path.join(SAVE_DIR, "weights")
    history_dir = os.path.join(SAVE_DIR, "histories")
    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(history_dir, exist_ok=True)

    # Weights
    torch.save(generator.state_dict(), os.path.join(weights_dir, f"gan_{version}_generator.pt"))
    torch.save(discriminator.state_dict(), os.path.join(weights_dir, f"gan_{version}_discriminator.pt"))

    # Training history
    d_loss, g_loss, d_real, d_fake = history
    np.savez(os.path.join(history_dir, f"gan_{version}_history.npz"),
             d_loss=np.array(d_loss), g_loss=np.array(g_loss), d_real=np.array(d_real), d_fake=np.array(d_fake))

"""
###############################################################
# 4. Training Function
############################################################### 
"""

###############################################################
# Training function for GANs (slightly different from notebook)
###############################################################
def train_gan(generator, discriminator, train_loader, latent_dim, n_epochs=25, lr=0.0002, beta_1=0.5,
              plot_every=5, #plot after the first epoch and every plot_every epochs
              real_label=1.0, #if 1.0 no label smoothing; if < 1.0 (e.g. 0.9) one-sided label smoothing
              version='v1', #save experiment version
              lr_d=None): #learning rate of the discriminator (for V7) (if None = same as the generator)

    # Learning rate of the discriminator
    if lr_d is None:
        lr_d = lr

    # Optimizers: two different optimizers, one for each network
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr_d, betas=(beta_1, 0.999)) #lr_d: learning rate of the discriminator
    optimizer_g = optim.Adam(generator.parameters(), lr=lr, betas=(beta_1, 0.999))

    # Loss function: Binary Cross-Entropy
    criterion = nn.BCELoss()

    # Save the averages of each epoch (to be able to plot them)
    d_loss_history = []
    g_loss_history = []
    d_real_history = []
    d_fake_history = []

    # Use the same 9 latent vectors every epoch (better comparison)
    rng = torch.Generator().manual_seed(0)
    fixed_noise = torch.randn(9, latent_dim, generator=rng).to(device)

    for epoch in range(n_epochs):
        total_d_loss, total_g_loss, prob_d_real, prob_d_fake = 0.0, 0.0, 0.0, 0.0

        for real_images, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}"): #species labels are ignored
            current_batch_size = real_images.size(0)
            real_images = real_images.to(device)

            # Initialise the labels
            real_labels = torch.ones(current_batch_size, 1, device=device) #prediction = 1 (real)
            real_labels_d = torch.full((current_batch_size, 1), real_label, device=device) #smoothed label if real_label < 1
            fake_labels = torch.zeros(current_batch_size, 1, device=device) #prediction = 0 (fake)

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()

            # Loss on real images
            outputs_real = discriminator(real_images)
            d_loss_real = criterion(outputs_real, real_labels_d)

            # Loss on fake images
            z = torch.randn(current_batch_size, latent_dim, device=device)
            fake_images = generator(z)
            outputs_fake = discriminator(fake_images.detach())
            d_loss_fake = criterion(outputs_fake, fake_labels)

            # Total loss
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_d.step()

            # -----------------
            #  Train Generator
            # -----------------
            optimizer_g.zero_grad()
            outputs = discriminator(fake_images)
            g_loss = criterion(outputs, real_labels) #the generator wants the discriminator to output 1 (real)
            g_loss.backward()
            optimizer_g.step()

            # -----------------
            #  Summary measures of the training (every batch)
            # -----------------
            total_d_loss += d_loss.item() #discriminator loss
            total_g_loss += g_loss.item() #generator loss
            prob_d_real += outputs_real.mean().item() #average probability that real images are real, according to D
            prob_d_fake += outputs_fake.mean().item() #average probability that fake images are real, according to D

        # Save training history
        n_batches = len(train_loader)
        d_loss_history.append(total_d_loss / n_batches)
        g_loss_history.append(total_g_loss / n_batches)
        d_real_history.append(prob_d_real / n_batches)
        d_fake_history.append(prob_d_fake / n_batches)
        print(f"Epoch {epoch+1}/{n_epochs} - D Loss: {d_loss_history[-1]:.4f} - G Loss: {g_loss_history[-1]:.4f} - "
              f"D(x): {d_real_history[-1]:.3f} - D(G(z)): {d_fake_history[-1]:.3f}")

        # Generate and visualize
        if epoch == 0 or (epoch + 1) % plot_every == 0:
            generator.eval()
            with torch.no_grad():
                generated_images = generator(fixed_noise) #NB. same 9 latent vectors every time
                grid_plot(generated_images, epoch+1, name=f'Generated images ({version}), epoch', n=3, scale=True,
                          save=True, filename=f"gan_{version}_e{epoch+1:03d}.png") #saved with version + epoch
            generator.train()

    return d_loss_history, g_loss_history, d_real_history, d_fake_history

###############################################################
# Settings for all training versions
###############################################################

latent_dim = 256
num_filters = 128

"""
###############################################################
# 5. GAN Architectures and Experiments
###############################################################

| Section | Version | GAN | Architecture | Epochs | Label smoothing |
|---|---|---|---|---|---|
| 5.1 | V1 | A | Baseline (notebook) | 25 | no |
| 5.2 | V2 | B | DCGAN (kernel 4, BatchNorm) | 25 | no |
| 5.2 | V3 | B | DCGAN (kernel 4, BatchNorm) | 50 | no |
| 5.2 | V4 | B | DCGAN (kernel 4, BatchNorm) | 50 | yes (real label 0.9) |
| 5.3 | V5 | C | DCGAN + depth generator | 50 | yes (real label 0.9) |
| 5.4 | V6 | D | DCGAN + channel dimensions | 50 | yes (real label 0.9) |
| 5.4 | V8 | D | DCGAN + data agumentation | 50 | yes (real label 0.9) |
| 5.5 | V8 | D | Final model selection |   |  |
"""

"""
###############################################################
## 5.1 GAN A (baseline notebook): V1
###############################################################
"""

###############################################################
# Decoder (from notebook): 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64
###############################################################
class ConvDecoder(nn.Module):
    """
    Build a deconvolutional network for decoding/upscaling latent vectors in PyTorch
    """
    def __init__(self, latent_dim=512, out_channels=3, filters=128, n_upsampling_layers=4, activation_out='sigmoid'):
        super().__init__()
        self.filters = filters
        self.fc = nn.Linear(latent_dim, filters * 4 * 4) #Fully connected layer
        layers = []
        for _ in range(n_upsampling_layers): #Up-sampling layers
            layers.append(nn.ConvTranspose2d(filters, filters, kernel_size=3, stride=2, padding=1, output_padding=1))
            layers.append(nn.ReLU(inplace=True))
        self.deconv_net = nn.Sequential(*layers)
        self.conv_out = nn.Conv2d(filters, out_channels, kernel_size=3, stride=1, padding=1) #128 channels down to 3 colour channels
        self.activation_out = activation_out

    def forward(self, z):
        h = F.relu(self.fc(z))
        h = h.view(-1, self.filters, 4, 4) #Reshape the 2048 numbers into a tiny image of 128 channels and 4x4 pixels
        h = self.deconv_net(h)
        out = self.conv_out(h)
        if self.activation_out == 'sigmoid':
            return torch.sigmoid(out)
        elif self.activation_out == 'tanh':
            return torch.tanh(out)
        return out

###############################################################
# GAN Discriminator (from notebook)
###############################################################
class Discriminator(nn.Module):
    """
    Discriminator CNN in PyTorch for 64x64 RGB images
    """
    def __init__(self, in_channels=3, filters=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(filters * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

###############################################################
# GAN Generator (from notebook)
###############################################################
class Generator(nn.Module):
    """
    Generator deconvolutional network with Tanh output activation in [-1, 1]
    """
    def __init__(self, latent_dim=256, out_channels=3, filters=128):
        super().__init__()
        self.decoder = ConvDecoder(latent_dim=latent_dim, out_channels=out_channels, filters=filters, activation_out='tanh')

    def forward(self, z):
        return self.decoder(z)

###############################################################
# Train the GAN model (Version 1)
###############################################################

torch.manual_seed(99)

# Initialise Generator and Discriminator
generator_v1 = Generator(latent_dim=latent_dim, out_channels=3, filters=num_filters).to(device)
discriminator_v1 = Discriminator(in_channels=3, filters=num_filters).to(device)

# Train the GAN
d_loss_v1, g_loss_v1, d_real_v1, d_fake_v1 = train_gan(generator_v1, discriminator_v1, train_loader,
                                                       latent_dim=latent_dim, n_epochs=25, version='v1')

# Plot Losses and Average Discriminator Outputs
plot_training_history(d_loss_v1, g_loss_v1, d_real_v1, d_fake_v1, version='v1')

# Save weights and training history
save_version('v1', generator_v1, discriminator_v1, (d_loss_v1, g_loss_v1, d_real_v1, d_fake_v1))

# Train V1 (notebook architecture, 25 epochs)
# - Training is unstable: the generator loss fluctuates a lot in the first 10 epochs.
# - Severe mode collapse: at epochs 10-20 the images are still almost identical
# - The images don't show butterflies yet: good colours but no shape. Noticeable checkerboard pattern.
# - Training time: about 47 s per epoch.

# Improvements:
# - Kernel size 4 instead of 3: with stride 2, a kernel size divisible by the stride removes the checkerboard pattern.
# - Add BatchNorm layer: keeps the values flowing through the network in a good range (as in DCGAN).

"""
###############################################################
## 5.2 GAN B (kernel 4x4, BatchNorm): V2 (25 ep), V3 (50 ep), V4 (+ label smoothing)
############################################################### 
"""

###############################################################
# Decoder (kernel = 4x4, add layer = BatchNorm)
###############################################################
class ConvDecoderDCGAN(nn.Module):
    """
    Deconvolutional network for decoding/upscaling latent vectors, with kernel_size=4 and BatchNorm
    """
    def __init__(self, latent_dim=512, out_channels=3, filters=128, n_upsampling_layers=4, activation_out='sigmoid'):
        super().__init__()
        self.filters = filters
        self.fc = nn.Linear(latent_dim, filters * 4 * 4)
        self.bn_fc = nn.BatchNorm1d(filters * 4 * 4) #NB. BatchNorm after the linear layer
        layers = []
        for _ in range(n_upsampling_layers):
            layers.append(nn.ConvTranspose2d(filters, filters, kernel_size=4, stride=2, padding=1)) #NB. kernel 3 -> 4
            layers.append(nn.BatchNorm2d(filters)) #NB. BatchNorm after each upsampling layer
            layers.append(nn.ReLU(inplace=True))
        self.deconv_net = nn.Sequential(*layers)
        self.conv_out = nn.Conv2d(filters, out_channels, kernel_size=3, stride=1, padding=1)
        self.activation_out = activation_out

    def forward(self, z):
        h = F.relu(self.bn_fc(self.fc(z)))
        h = h.view(-1, self.filters, 4, 4)
        h = self.deconv_net(h)
        out = self.conv_out(h)
        if self.activation_out == 'sigmoid':
            return torch.sigmoid(out)
        elif self.activation_out == 'tanh':
            return torch.tanh(out)
        return out

###############################################################
# GAN Generator (kernel = 4x4, add layer = BatchNorm)
###############################################################
class GeneratorDCGAN(nn.Module):
    """
    Generator with kernel_size=4 and BatchNorm, Tanh output activation in [-1, 1]
    """
    def __init__(self, latent_dim=256, out_channels=3, filters=128):
        super().__init__()
        self.decoder = ConvDecoderDCGAN(latent_dim=latent_dim, out_channels=out_channels, filters=filters, activation_out='tanh')

    def forward(self, z):
        return self.decoder(z)

###############################################################
# GAN Discriminator (kernel = 4x4, add layer = BatchNorm)
###############################################################
class DiscriminatorDCGAN(nn.Module):
    """
    Discriminator with kernel_size = 4 and BatchNorm (not after the first layer)
    """
    def __init__(self, in_channels=3, filters=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, filters, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(filters),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(filters),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(filters),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(filters * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

###############################################################
# Training V2 (kernel = 4x4, add layer = BatchNorm) (25 epochs)
###############################################################

torch.manual_seed(99)

# Initialise the Generator and the Discriminator
generator_v2 = GeneratorDCGAN(latent_dim=latent_dim, out_channels=3, filters=num_filters).to(device)
discriminator_v2 = DiscriminatorDCGAN(in_channels=3, filters=num_filters).to(device)

# Train GAN
d_loss_v2, g_loss_v2, d_real_v2, d_fake_v2 = train_gan(
    generator_v2, discriminator_v2, train_loader, latent_dim=latent_dim, n_epochs=25, version='v2')

# Plot Losses and Average Discriminator Outputs
plot_training_history(d_loss_v2, g_loss_v2, d_real_v2, d_fake_v2, version='v2')

# Save weights and training history
save_version('v2', generator_v2, discriminator_v2, (d_loss_v2, g_loss_v2, d_real_v2, d_fake_v2))

# Train V2 (kernel 4x4, BatchNorm, 25 epochs)
# - Training is stable now
# - The checkerboard pattern is gone, and the images started showing the wings outline, different colours and shapes.
# - The images don't look similar anymore: no signs of mode collapse.
# - The losses look worse than V1: BatchNorm made both networks stronger. The discriminator is better at finding fake images,
#   which pushes the generator’s loss up. But a stronger discriminator also gives more informative feedback to the generator.
# - NB. The GAN Loss functions measure the balance of the minimax game between Generator and Discriminator, not the image quality.
# - Training time: about 47 s per epoch.

# Improvements:
# - Training is stable, check if more epochs improve the images (50 instead of 25).

###############################################################
# Training V3 (kernel = 4x4, add layer = BatchNorm) (50 epochs)
###############################################################

torch.manual_seed(99)

# Initialise the Generator and the Discriminator
generator_v3 = GeneratorDCGAN(latent_dim=latent_dim, out_channels=3, filters=num_filters).to(device)
discriminator_v3 = DiscriminatorDCGAN(in_channels=3, filters=num_filters).to(device)

# Train GAN
d_loss_v3, g_loss_v3, d_real_v3, d_fake_v3 = train_gan(
    generator_v3, discriminator_v3, train_loader, latent_dim=latent_dim, n_epochs=50, version='v3') #NB. n_epochs=50

# Plot Losses and Average Discriminator Outputs
plot_training_history(d_loss_v3, g_loss_v3, d_real_v3, d_fake_v3, version='v3')

# Save weights and training history
save_version('v3', generator_v3, discriminator_v3, (d_loss_v3, g_loss_v3, d_real_v3, d_fake_v3))

# Train V3 (architecture V2, 50 epochs)
# - More epochs improved the images: 1-10 epochs results are still pixels; 15-25 epochs shapes; 30-40 good images; 45-50 not significant.
# - Some images have a reasonable butterfly shape, some not at all (background still too confusing?)
# - The images don't look similar: again no signs of mode collapse.
# - The losses confirm what we saw in V2: the discriminator is still winning (overconfident), and the training is stable (too much stable?).
# - The discriminator becomes increasingly confident: D(x) rises, D(G(z)) falls, and the G loss rises.

# Improvements:
# - Label smoothing: instead of a hard (0;1) label, we accept softer values (0; 0.9). Helps with overconfident discriminator.
# - We keep 50 epochs (more than VAE and CAE, GAN is an harder task)

###############################################################
# Training V4 (V2 architecture, 50 epochs, label smoothing)
###############################################################

torch.manual_seed(99)

# Initialise the Generator and the Discriminator
generator_v4 = GeneratorDCGAN(latent_dim=latent_dim, out_channels=3, filters=num_filters).to(device)
discriminator_v4 = DiscriminatorDCGAN(in_channels=3, filters=num_filters).to(device)

# Train GAN
d_loss_v4, g_loss_v4, d_real_v4, d_fake_v4 = train_gan(
    generator_v4, discriminator_v4, train_loader, latent_dim=latent_dim,
    n_epochs=50, real_label=0.9, version='v4') #NB. change real_label=0.9

# Plot Losses and Average Discriminator Outputs
plot_training_history(d_loss_v4, g_loss_v4, d_real_v4, d_fake_v4, version='v4')

# Save weights and training history
save_version('v4', generator_v4, discriminator_v4, (d_loss_v4, g_loss_v4, d_real_v4, d_fake_v4))

# Train V4: V3 + label smoothing
# - Images look worse than V3 (Nb. but in one of the previous run they looked significantly better (check out reproducibility section))
# - Label smoothing worked on the discriminator: we keep it from now on. However, the losses are a bit unstable and the discriminator
# is still winning (D(G(z)) keeps falling): label smoothing diminished this trend but it did not remove it.

# Improvements:
# - To try and tackle the fact that the discriminator keeps winning, we try to give more depth to the generator in V5.
# - For both V5, V6, and V7 we keep the V4 training settings (50 epochs, label smoothing 0.9), so that only the architecture changes.

"""
###############################################################
## 5.3 GAN C (kernel 4x4, BatchNorm, label smoothing + extra depth): V5
############################################################### 
"""

###############################################################
# Decoder (kernel = 4x4, BatchNorm, extra 3x3 convolution after each upsampling layer)
###############################################################
class ConvDecoderDeep(nn.Module):
    """
    Deconvolutional network for decoding/upscaling latent vectors, with extra 3x3 convolution after each upsampling layer
    """
    def __init__(self, latent_dim=512, out_channels=3, filters=128, n_upsampling_layers=4, activation_out='sigmoid'):
        super().__init__()
        self.filters = filters
        self.fc = nn.Linear(latent_dim, filters * 4 * 4)
        self.bn_fc = nn.BatchNorm1d(filters * 4 * 4)
        layers = []
        for _ in range(n_upsampling_layers):
            layers.append(nn.ConvTranspose2d(filters, filters, kernel_size=4, stride=2, padding=1)) #upsampling (resolution x2)
            layers.append(nn.BatchNorm2d(filters))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Conv2d(filters, filters, kernel_size=3, stride=1, padding=1)) #NB. extra layer (same resolution)
            layers.append(nn.BatchNorm2d(filters))
            layers.append(nn.ReLU(inplace=True))
        self.deconv_net = nn.Sequential(*layers)
        self.conv_out = nn.Conv2d(filters, out_channels, kernel_size=3, stride=1, padding=1)
        self.activation_out = activation_out

    def forward(self, z):
        h = F.relu(self.bn_fc(self.fc(z)))
        h = h.view(-1, self.filters, 4, 4)
        h = self.deconv_net(h)
        out = self.conv_out(h)
        if self.activation_out == 'sigmoid':
            return torch.sigmoid(out)
        elif self.activation_out == 'tanh':
            return torch.tanh(out)
        return out

###############################################################
# GAN Generator (kernel = 4x4, BatchNorm, extra depth)
###############################################################
class GeneratorDeep(nn.Module):
    """
    Generator with kernel_size = 4, BatchNorm, extra 3x3 convolution after each upsampling layer, Tanh output in [-1, 1]
    """
    def __init__(self, latent_dim=256, out_channels=3, filters=128):
        super().__init__()
        self.decoder = ConvDecoderDeep(latent_dim=latent_dim, out_channels=out_channels, filters=filters, activation_out='tanh')

    def forward(self, z):
        return self.decoder(z)

###############################################################
# GAN Discriminator (kernel = 4x4, BatchNorm, extra depth)
###############################################################

# We added an extra layer only in the generator! So we will use V4's discriminator.

###############################################################
# Training V5 (V4 + depth only in the generator, 50 epochs, label smoothing)
###############################################################

torch.manual_seed(99)

# Initialise the Generator and the Discriminator
generator_v5 = GeneratorDeep(latent_dim=latent_dim, out_channels=3, filters=num_filters).to(device) #NB. only change compared to V4
discriminator_v5 = DiscriminatorDCGAN(in_channels=3, filters=num_filters).to(device) #NB. same discriminator as V4!!!

# Train GAN
d_loss_v5, g_loss_v5, d_real_v5, d_fake_v5 = train_gan(
    generator_v5, discriminator_v5, train_loader, latent_dim=latent_dim,
    n_epochs=50, real_label=0.9, version='v5') #same settings as V4

# Plot Losses and Average Discriminator Outputs
plot_training_history(d_loss_v5, g_loss_v5, d_real_v5, d_fake_v5, version='v5')

# Save weights and training history
save_version('v5', generator_v5, discriminator_v5, (d_loss_v5, g_loss_v5, d_real_v5, d_fake_v5))

# Train V5: V4 + extra 3x3 convolution after each upsampling layer in the generator, 50 epochs, label smoothing
# - Severe model collapse: the images look almost identical.
# - The images look very bad: no distinguishable shape or colors.
# - The losses look very bad: the generator's loss is extremely high and growing, the training is extremely unstable.
# - The algorithm is also much slower

# Improvements:
# - Change strategy: change the channel dimensions instead of the depth (V6).

"""
###############################################################
## 5.4 GAN D (kernel 4x4, BatchNorm, label smoothing + changing channels dimension): V6, V8 (data agumentation)
V7 has been removed, but we kept the last version as V8 to avoid re-training just to change the experiment's label.
###############################################################
"""

###############################################################
# Decoder with channel dimensions (kernel = 4x4, BatchNorm, channels 512 -> 256 -> 128 -> 64 -> 32)
###############################################################
class ConvDecoderChannel(nn.Module):
    """
    Deconvolutional network for decoding/upscaling latent vectors, with kernel_size=4 and BatchNorm,
    with changing channel dimensions: the number of channels halves at every upsampling step instead of
    staying at 128 (as in DCGAN) (many channels at low resolution, global shape) (few at high resolution, local details)
    """
    def __init__(self, latent_dim=512, out_channels=3, activation_out='sigmoid'):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 512 * 4 * 4) #latent vector -> 512 channels x 4x4
        self.bn_fc = nn.BatchNorm1d(512 * 4 * 4)
        self.deconv_net = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1), #4x4 -> 8x8
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), #8x8 -> 16x16
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), #16x16 -> 32x32
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), #32x32 -> 64x64
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.conv_out = nn.Conv2d(32, out_channels, kernel_size=3, stride=1, padding=1) #32 channels -> 3 colour channels
        self.activation_out = activation_out

    def forward(self, z):
        h = F.relu(self.bn_fc(self.fc(z)))
        h = h.view(-1, 512, 4, 4)
        h = self.deconv_net(h)
        out = self.conv_out(h)
        if self.activation_out == 'sigmoid':
            return torch.sigmoid(out)
        elif self.activation_out == 'tanh':
            return torch.tanh(out)
        return out

###############################################################
# GAN Generator with channel dimensions
###############################################################
class GeneratorChannel(nn.Module):
    """
    Generator, kernel_size=4, BatchNorm, with changing channel dimensions (512 -> 32), Tanh output activation in [-1, 1]
    """
    def __init__(self, latent_dim=256, out_channels=3):
        super().__init__()
        self.decoder = ConvDecoderChannel(latent_dim=latent_dim, out_channels=out_channels, activation_out='tanh')

    def forward(self, z):
        return self.decoder(z)

###############################################################
# GAN Discriminator with channel dimensions (3 -> 64 -> 128 -> 256 -> 512)
###############################################################
class DiscriminatorChannel(nn.Module):
    """
    Discriminator with kernel_size = 4, BatchNorm, with changing channel dimensions,
    but the number of channels doubles at every downsampling step (as in DCGAN)
    """
    def __init__(self, in_channels=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1), #64x64 -> 32x32
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), #32x32 -> 16x16
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), #16x16 -> 8x8
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1), #8x8 -> 4x4
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(512 * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

###############################################################
# Training V6 (V4 + channel dimensions in G and D, 50 epochs, label smoothing)
###############################################################

torch.manual_seed(99)

# Initialise the Generator and the Discriminator
generator_v6 = GeneratorChannel(latent_dim=latent_dim, out_channels=3).to(device) #NB. only the channels change compared to V4
discriminator_v6 = DiscriminatorChannel(in_channels=3).to(device)

# Train GAN
d_loss_v6, g_loss_v6, d_real_v6, d_fake_v6 = train_gan(
    generator_v6, discriminator_v6, train_loader, latent_dim=latent_dim,
    n_epochs=50, real_label=0.9, version='v6') #same settings as V4

# Plot Losses and Average Discriminator Outputs
plot_training_history(d_loss_v6, g_loss_v6, d_real_v6, d_fake_v6, version='v6')

# Save weights and training history
save_version('v6', generator_v6, discriminator_v6, (d_loss_v6, g_loss_v6, d_real_v6, d_fake_v6))

# Train V6: V4 + channel dimensions in G (512 -> 32) and D (64 -> 512), 50 epochs, label smoothing
# - Best images so far together with V3: they are blurred, but we can see the butterflies' outlines and colors.
# - Mode collapse: the images are very similar (blue butterfly, brown butterfly, tiger butterfly).
# - The discriminator is stronger than in V4: it is expected from its larger number of channels.
# - Faster than V4 despite more parameters, because the high-resolution layers are narrower.

# Improvements:
# - The discriminator still keeps winning but fixing this problem would require a lot more experimenting.
# - We can address the mode collapse problem: one standard procedure is data agumentation. 12,594 images is
#   not such a big dataset for training a GAN from scratch, so data agumentation might help.

###############################################################
# DataLoader with Data Agumentation (only used in V8)
###############################################################

"""
Add a random horizontal flip to the butterly images.
"""

# Same transformations as before, plus a random horizontal flip
transform_flip = transforms.Compose([
    transforms.Resize((64, 64)), #resize from 224x224 to 64x64
    transforms.RandomHorizontalFlip(p=0.5), #NB. mirror each image left-right with probability 0.5
    transforms.ToTensor(), #convert them to tensors
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)), #normalise from [0, 1] to [-1, 1] (to match tanh)
])

# Same training images, with the new transformations
train_flip = datasets.ImageFolder(root=os.path.join(path, "train"), transform=transform_flip)

train_loader_flip = DataLoader(train_flip, batch_size=batch_size,
                               shuffle=True, #reorder
                               drop_last=True, #drop the last incomplete batch (same as notebook)
                               pin_memory=True) #transfer batches from CPU to GPU (faster)

###############################################################
# Training V8 (V6 + random horizontal flip of the training images, 50 epochs, label smoothing)
###############################################################

torch.manual_seed(99)

# Initialise the Generator and the Discriminator (same architecture as V6)
generator_v8 = GeneratorChannel(latent_dim=latent_dim, out_channels=3).to(device)
discriminator_v8 = DiscriminatorChannel(in_channels=3).to(device)

# Train GAN
d_loss_v8, g_loss_v8, d_real_v8, d_fake_v8 = train_gan(
    generator_v8, discriminator_v8, train_loader_flip, latent_dim=latent_dim, #NB. only change compared to V6: train_loader_flip
    n_epochs=50, real_label=0.9, version='v8') #same settings as V6 (normal learning rate for D)

# Plot Losses and Average Discriminator Outputs
plot_training_history(d_loss_v8, g_loss_v8, d_real_v8, d_fake_v8, version='v8')

# Save weights and training history
save_version('v8', generator_v8, discriminator_v8, (d_loss_v8, g_loss_v8, d_real_v8, d_fake_v8))

# Train V8: V6 + random horizontal flip of the training images, 50 epochs, label smoothing
# - Mode collapse is reduced with respect to V6.
# - Losses and discriminator outputs look similar but slightly better than V6. They are not optimal but stable.
# - Images look good: about 3 clear butterflies of 9 (blue, orange, striped)

"""
###############################################################
## 5.5 Choose best architecture


| Section | Version | GAN | Architecture | Epochs | Label smoothing |
|---|---|---|---|---|---|
| 5.1 | V1 | A | Baseline (notebook) | 25 | no |
| 5.2 | V2 | B | DCGAN (kernel 4, BatchNorm) | 25 | no |
| 5.2 | V3 | B | DCGAN (kernel 4, BatchNorm) | 50 | no |
| 5.2 | V4 | B | DCGAN (kernel 4, BatchNorm) | 50 | yes (real label 0.9) |
| 5.3 | V5 | C | DCGAN + depth generator | 50 | yes (real label 0.9) |
| 5.4 | V6 | D | DCGAN + channel dimensions | 50 | yes (real label 0.9) |
| 5.4 | V8 | D | DCGAN + data agumentation | 50 | yes (real label 0.9) |
###############################################################
"""

###############################################################
# Final generator used for the latent space exploration
###############################################################

#We decided to proceed with V8 because it seems to produce better images and stable loss functions.
#We don't re-train the GAN, we load the weights loaded from the results folder (in Drive)

best_version = 'v8'
best_G = GeneratorChannel(latent_dim=latent_dim, out_channels=3).to(device)
best_G.load_state_dict(torch.load(os.path.join(SAVE_DIR, "weights", f"gan_{best_version}_generator.pt"), map_location=device))
best_G.eval()
print(f"Using generator {best_version} for the latent space exploration")

"""
###############################################################
# 6. Implement latent-space interpolation
###############################################################
"""

"""
###############################################################
## 6.1 Randomly sample latent vectors from the prior N(0, I)
###############################################################
"""

###############################################################
# Generate novel images from random latent vectors z ~ N(0, I)
###############################################################

torch.manual_seed(42) #we use a different seed from one used for training
n_samples = 64

# Draw 64 new latent vectors from the prior N(0, I)
z = torch.randn(n_samples, latent_dim, device=device)
with torch.no_grad():
    samples = best_G(z)

# Show generated images
show_grid(samples, nrow=8, title=f"GAN {best_version}: 64 random samples from N(0, I)",
          filename=f"gan_{best_version}_latent_random_samples.png")

# Observations:
# - Images look quite good: they are blurry, but we can see the wings outline, the colours, the different orientations,
#   and some well visible butterlies. We could have tried to improve the results even more, but this is fine enough (we hope)
# - There are still signs of mode collapse (brown images) but there are also several different images.
# - One caveat: it seems like the image that gets generated best is the butterly completely frontal with both wings open.
#   This might happen because the generator learns more on some examples that fool very well the discriminator, and also
#   because it's a relatively easy image compared to the others, but it's important to notice that data agumentation can
#   worsen this imbalance, by providing even more examples.

"""
###############################################################
## 6.3 Latent space interpolation
###############################################################
"""

###############################################################
# Linear interpolation between two latent points
###############################################################

def interpolate(G, z1, z2, n_steps=10):
    alphas = torch.linspace(0, 1, n_steps, device=z1.device).unsqueeze(1) #alpha (0, 0.11, ..., 1)
    z_path = (1 - alphas) * z1 + alphas * z2
    with torch.no_grad():
        return G(z_path)

torch.manual_seed(7)
n_pairs, n_steps = 4, 10

rows = []
for _ in range(n_pairs):
    z1 = torch.randn(1, latent_dim, device=device)
    z2 = torch.randn(1, latent_dim, device=device)
    rows.append(interpolate(best_G, z1, z2, n_steps))

show_grid(torch.cat(rows), nrow=n_steps,
          title=f"GAN ({best_version}): latent interpolation, alpha = 0 (left) to 1 (right)",
          filename=f"gan_{best_version}_latent_interpolation.png", cell_size=1.3)

# Observations:
# - The transitions look smooth: no signs of abrupt jumps, gradual transformation (smooth latent space)
# - Some of the images look realistic, others don't.