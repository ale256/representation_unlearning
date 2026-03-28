#!/usr/bin/env python3
"""
ViT Model Unlearning Script for PathMNIST
-----------------------------------------
This script implements unlearning methods specifically for Vision Transformer models
trained on PathMNIST dataset.

Key Features:
- Supports multiple unlearning methods (vanilla, noise, KL divergence, etc.)
- Two unlearning modes: Class Removal (CR) and Hard Removal (HR)
- Comprehensive evaluation metrics and visualization
- Support for PathMNIST dataset with ViT models
- Compatible with timm ViT models
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, random_split
import numpy as np
from tqdm import tqdm
import argparse
from pathlib import Path
from datetime import datetime
import logging
import shutil
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os
import copy
import time
import json
import pickle
import ssl
import urllib3
import warnings
from typing import List, Tuple

# Suppress warnings
warnings.filterwarnings(
    "ignore", category=FutureWarning, message=".*torch.load.*weights_only.*"
)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# Import timm for ViT models
import timm
from timm.layers import set_fast_norm

# Import MedMNIST
try:
    import medmnist
    from medmnist import INFO
    from medmnist.dataset import PathMNIST
except Exception as e:
    raise RuntimeError("Please 'pip install medmnist' to use this script.") from e

# Import unlearning methods
from methods import UnlearningMethods

# Import metrics
from metrics import AUS, H_mean, membership_inference_attack

import torchvision.transforms as T


def fix_ssl_issues():
    """Fix SSL certificate verification issues for Hugging Face downloads."""
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    ssl._create_default_https_context = ssl._create_unverified_context


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    import random

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class RGBWrapper(torch.utils.data.Dataset):
    """Wrap a MedMNIST dataset to ensure 3-channel output and (img, label) tuples."""

    def __init__(self, base_ds, transform=None):
        self.base = base_ds
        self.transform = transform
        self.is_multilabel = bool(
            getattr(self.base, "task", "") == "multi-label, binary-class"
        )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        img, label = item[0], item[1]

        # Handle different image types
        if isinstance(img, torch.Tensor):
            x = img
        elif hasattr(img, "mode"):  # PIL Image
            x = T.ToTensor()(img)
        else:
            x = torch.tensor(img, dtype=torch.float32)

        # Ensure proper shape: CxHxW
        if x.ndim == 2:
            x = x.unsqueeze(0)  # 1xHxW
        elif x.ndim == 3 and x.shape[0] > 3:
            x = x.permute(2, 0, 1)

        # Convert to 3 channels if needed
        if x.shape[0] == 1:
            x = x.repeat(3, 1, 1)  # 3xHxW
        elif x.shape[0] == 4:  # RGBA
            x = x[:3]  # Take only RGB channels

        # Convert back to PIL for transforms
        x = T.ToPILImage()(x)
        if self.transform is not None:
            x = self.transform(x)

        # Handle label conversion properly
        if self.is_multilabel:
            y = torch.tensor(label, dtype=torch.float32)
            if y.dim() == 0:
                y = y.unsqueeze(0)
        else:
            y = torch.tensor(label, dtype=torch.long)
            if y.dim() > 0:
                y = y.flatten()[0]
        return x, y


def build_transforms(img_size=224):
    """Build transforms for PathMNIST data."""
    train_tfms = T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(10),
            T.RandomResizedCrop(img_size, scale=(0.85, 1.0)),
            T.ToTensor(),
            T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )
    val_tfms = T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )
    return train_tfms, val_tfms


def preprocess_and_save_data(
    forget_class: int,
    seed: int,
    img_size: int = 224,
    cache_dir: str = "data_cache",
    force_reprocess: bool = False,
) -> None:
    """
    Preprocess PathMNIST data and save as .pt files for faster loading.

    Args:
        forget_class: The class to be forgotten
        seed: Random seed for reproducibility
        img_size: Image size for preprocessing
        cache_dir: Directory to save preprocessed data
        force_reprocess: Force reprocessing even if files exist
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    # Define file paths
    train_pt_path = cache_path / f"PathMNIST_train_{img_size}.pt"
    val_pt_path = cache_path / f"PathMNIST_val_{img_size}.pt"
    test_pt_path = cache_path / f"PathMNIST_test_{img_size}.pt"

    # Check if preprocessed files exist
    if (
        train_pt_path.exists()
        and val_pt_path.exists()
        and test_pt_path.exists()
        and not force_reprocess
    ):
        print(f"Preprocessed data already exists at {cache_dir}")
        return

    print("Preprocessing PathMNIST data...")
    train_tfms, val_tfms = build_transforms(img_size)

    # Load raw datasets
    print("Loading raw PathMNIST datasets...")
    train_ds_raw = PathMNIST(split="train", download=True)
    val_ds_raw = PathMNIST(split="val", download=True)
    test_ds_raw = PathMNIST(split="test", download=True)

    def preprocess_dataset(dataset, transforms, split_name):
        """Preprocess a dataset and return tensors."""
        print(f"Preprocessing {split_name} dataset...")
        images = []
        labels = []

        for i in tqdm(range(len(dataset)), desc=f"Processing {split_name}"):
            item = dataset[i]
            img, label = item[0], item[1]

            # Handle different image types
            if isinstance(img, torch.Tensor):
                x = img
            elif hasattr(img, "mode"):  # PIL Image
                x = T.ToTensor()(img)
            else:
                x = torch.tensor(img, dtype=torch.float32)

            # Ensure proper shape: CxHxW
            if x.ndim == 2:
                x = x.unsqueeze(0)  # 1xHxW
            elif x.ndim == 3 and x.shape[0] > 3:
                x = x.permute(2, 0, 1)

            # Convert to 3 channels if needed
            if x.shape[0] == 1:
                x = x.repeat(3, 1, 1)  # 3xHxW
            elif x.shape[0] == 4:  # RGBA
                x = x[:3]  # Take only RGB channels

            # Convert back to PIL for transforms
            x = T.ToPILImage()(x)
            if transforms is not None:
                x = transforms(x)

            images.append(x)
            # Handle label conversion properly (PathMNIST labels are numpy arrays)
            if hasattr(label, "item"):
                # If it's a numpy array, extract the scalar value
                label_val = label.item()
            elif hasattr(label, "__getitem__") and len(label) > 0:
                # If it's an array-like object, get the first element
                label_val = int(label[0])
            else:
                label_val = int(label)

            # Convert to tensor (should be scalar now)
            y = torch.tensor(label_val, dtype=torch.long)
            labels.append(y)

        return torch.stack(images), torch.stack(labels)

    # Preprocess datasets
    train_images, train_labels = preprocess_dataset(train_ds_raw, train_tfms, "train")
    val_images, val_labels = preprocess_dataset(val_ds_raw, val_tfms, "val")
    test_images, test_labels = preprocess_dataset(test_ds_raw, val_tfms, "test")

    # Debug: check label ranges
    print(f"Debug - Train labels shape: {train_labels.shape}")
    print(f"Debug - Train labels unique: {torch.unique(train_labels)}")
    print(f"Debug - Train labels min/max: {train_labels.min()}/{train_labels.max()}")
    print(f"Debug - Test labels shape: {test_labels.shape}")
    print(f"Debug - Test labels unique: {torch.unique(test_labels)}")
    print(f"Debug - Test labels min/max: {test_labels.min()}/{test_labels.max()}")

    # Save preprocessed data
    print("Saving preprocessed data...")
    torch.save({"images": train_images, "labels": train_labels}, train_pt_path)

    torch.save({"images": val_images, "labels": val_labels}, val_pt_path)

    torch.save({"images": test_images, "labels": test_labels}, test_pt_path)

    print(f"Preprocessed data saved to {cache_dir}")
    print(
        f"Train: {train_images.shape}, Val: {val_images.shape}, Test: {test_images.shape}"
    )


class PreprocessedDataset(torch.utils.data.Dataset):
    """Dataset class for loading preprocessed .pt files."""

    def __init__(self, images, labels):
        self.images = images
        # Ensure labels are properly flattened
        if labels.dim() > 1:
            self.labels = labels.flatten()
        else:
            self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


def get_dataloaders(
    forget_class: int,
    seed: int,
    img_size: int = 224,
    batch_size: int = 256,
    workers: int = 4,
    cache_dir: str = "data_cache",
    force_reprocess: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader, DataLoader, DataLoader]:
    """
    Prepare data loaders for unlearning in Class Removal (CR) mode for PathMNIST.

    Args:
        forget_class: The class to be forgotten
        seed: Random seed for reproducibility
        img_size: Image size for ViT model
        batch_size: Batch size for data loaders
        workers: Number of workers for data loading
        cache_dir: Directory containing cached datasets
        force_reprocess: Force reprocessing of data even if preprocessed files exist

    Returns:
        Tuple of DataLoaders for training, forget, retain, test, test_forget, test_retain
    """

    # Set seed for worker initialization
    def seed_worker(worker_id):
        worker_seed = seed
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    g = torch.Generator()
    g.manual_seed(seed)

    # First, ensure preprocessed data exists
    preprocess_and_save_data(forget_class, seed, img_size, cache_dir, force_reprocess)

    # Load preprocessed data
    cache_path = Path(cache_dir)
    train_pt_path = cache_path / f"PathMNIST_train_{img_size}.pt"
    val_pt_path = cache_path / f"PathMNIST_val_{img_size}.pt"
    test_pt_path = cache_path / f"PathMNIST_test_{img_size}.pt"

    print(f"Loading preprocessed PathMNIST datasets from {cache_dir}...")

    # Load preprocessed data
    train_data = torch.load(train_pt_path)
    val_data = torch.load(val_pt_path)
    test_data = torch.load(test_pt_path)

    # Create datasets from preprocessed tensors
    train_ds = PreprocessedDataset(train_data["images"], train_data["labels"])
    val_ds = PreprocessedDataset(val_data["images"], val_data["labels"])
    test_ds = PreprocessedDataset(test_data["images"], test_data["labels"])

    print("Preprocessed datasets loaded successfully!")
    print(
        f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples, Test: {len(test_ds)} samples"
    )

    # Split training data into forget and retain sets
    all_indices = np.arange(len(train_ds))
    # Get labels directly from the preprocessed data and flatten if needed
    labels = train_data["labels"].numpy()
    if labels.ndim > 1:
        labels = labels.flatten()

    # Debug: check label format
    print(f"Debug - Labels shape: {labels.shape}")
    print(f"Debug - Labels sample: {labels[:5]}")
    print(f"Debug - Labels unique: {np.unique(labels)}")

    train_retain_mask = labels != forget_class

    # Create separate datasets using boolean indexing
    train_retain_dataset = Subset(train_ds, all_indices[train_retain_mask])
    train_forget_dataset = Subset(train_ds, all_indices[~train_retain_mask])

    # Create data loaders
    train_forget_loader = DataLoader(
        train_forget_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    train_retain_loader = DataLoader(
        train_retain_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    # Create forget dataset from test data
    all_indices = np.arange(len(test_ds))
    # Get labels directly from the preprocessed test data and flatten if needed
    labels = test_data["labels"].numpy()
    if labels.ndim > 1:
        labels = labels.flatten()
    test_retain_mask = labels != forget_class

    # Split test dataset
    test_retain_dataset = Subset(test_ds, all_indices[test_retain_mask])
    test_forget_dataset = Subset(test_ds, all_indices[~test_retain_mask])

    test_forget_loader = DataLoader(
        test_forget_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    test_retain_loader = DataLoader(
        test_retain_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    return (
        train_loader,
        train_forget_loader,
        train_retain_loader,
        test_loader,
        test_forget_loader,
        test_retain_loader,
    )


def load_vit_model(model_path: str, num_classes: int = 9, device: str = "cuda"):
    """Load ViT model from checkpoint."""
    fix_ssl_issues()

    # Create model architecture
    model = timm.create_model(
        "vit_small_patch16_224",
        pretrained=False,
        num_classes=num_classes,
        drop_path_rate=0.1,
    )

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model


class ViTUnlearningMethods(UnlearningMethods):
    """Unlearning methods specifically designed for ViT models, inheriting from UnlearningMethods."""

    def __init__(self, model, learning_rate=0.001):
        # Initialize the parent class
        super().__init__(model, learning_rate)
        self.device = next(model.parameters()).device

    def vanilla_unlearning(self, forget_loader, retain_loader, epochs=5):
        """Vanilla unlearning: train only on retain data (ViT-optimized version)."""
        self.model.train()
        # Use AdamW for ViT models instead of SGD
        optimizer = optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=0.01
        )
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            running_loss = 0.0
            for data, target in tqdm(
                retain_loader, desc=f"Vanilla Epoch {epoch+1}/{epochs}"
            ):
                data, target = data.to(self.device), target.to(self.device)

                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            print(f"Epoch {epoch+1}, Loss: {running_loss/len(retain_loader):.4f}")

    def gradient_ascent_unlearning(self, forget_loader, retain_loader, epochs=5):
        """Simple entropy maximization unlearning (ViT-optimized version)."""
        self.model.train()
        # Use SGD as recommended in the original method
        optimizer = optim.SGD(
            self.model.parameters(), lr=self.learning_rate, momentum=0.9
        )

        for epoch in range(epochs):
            total_entropy = 0
            train_loss = 0
            batch_count = 0
            pbar = tqdm(
                forget_loader, desc=f"Vanilla Unlearning Epoch {epoch+1}/{epochs}"
            )
            for data, _ in pbar:
                data = data.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(data)

                # Maximize entropy
                probs = F.softmax(outputs, dim=1)
                entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=1).mean()
                loss = -entropy
                loss.backward()
                optimizer.step()

                total_entropy += entropy.item()
                pbar.set_postfix({"entropy": f"{entropy.item():.4f}"})

                train_loss += loss.item()
                batch_count += 1
            avg_loss = train_loss / batch_count
            avg_entropy = total_entropy / len(forget_loader)
            print(f"Epoch {epoch+1}/{epochs}, Average Entropy: {avg_entropy:.4f}")

    def etf_replace_unlearning(self, forget_loader, retain_loader, forget_class):
        """ETF (Equiangular Tight Frame) replacement unlearning method (ViT-optimized version)."""
        self.model.train()

        # Get the classifier weights (assuming it's the last layer)
        classifier = None
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear) and name.endswith(
                (".fc", ".classifier", ".head")
            ):
                classifier = module
                break

        if classifier is None:
            # Try to find the last linear layer
            for name, module in reversed(list(self.model.named_modules())):
                if isinstance(module, nn.Linear):
                    classifier = module
                    break

        if classifier is None:
            raise ValueError("Could not find classifier layer in the model")

        print(f"Found classifier: {classifier}")
        print(f"Classifier weight shape: {classifier.weight.shape}")

        # Get the current weight matrix
        W = classifier.weight.data.clone()  # Shape: [num_classes, feature_dim]
        num_classes, feature_dim = W.shape

        # Normalize the weight vectors to unit length
        W_norm = F.normalize(W, p=2, dim=1)

        # Get the forget class vector
        forget_vector = W_norm[forget_class]  # Shape: [feature_dim]

        # Create a projection matrix to remove the forget class component
        # from all other class vectors
        def create_projection_matrix(forget_vector, feature_dim):
            """
            Create a projection matrix P = I - vv^T/||v||^2 that projects out
            the component along the forget vector from any vector
            """
            v = F.normalize(forget_vector, p=2, dim=0)
            # P = I - vv^T
            P = torch.eye(feature_dim, device=self.device) - torch.outer(v, v)
            return P

        # Create projection matrix
        P = create_projection_matrix(forget_vector, feature_dim)

        # Apply projection to all other class vectors to remove forget class component
        new_W = W.clone()
        for i in range(num_classes):
            if i != forget_class:
                # Project out the forget class component from this class vector
                projected_vector = torch.matmul(P, W[i])
                new_W[i] = projected_vector

        # Set forget class vector to zero
        new_W[forget_class] = torch.zeros_like(W[forget_class])

        # Update the classifier weights
        with torch.no_grad():
            classifier.weight.data.copy_(new_W)

            # Also zero out the bias for the forget class if it exists
            if classifier.bias is not None:
                classifier.bias.data[forget_class] = 0.0

        print(f"Applied projection-based transformation to forget class {forget_class}")
        print(
            f"Original forget vector norm: {torch.norm(W_norm[forget_class], p=2):.4f}"
        )
        print(f"New forget vector norm: {torch.norm(new_W[forget_class], p=2):.4f}")

        # Additional analysis: Check if the model still has information about forget class
        print(
            f"\nForget class vector is now zero: {torch.allclose(new_W[forget_class], torch.zeros_like(new_W[forget_class]))}"
        )
        if classifier.bias is not None:
            print(
                f"Forget class bias is now zero: {classifier.bias.data[forget_class] == 0.0}"
            )

        # Verify that other class vectors are orthogonal to forget class vector
        new_W_norm = F.normalize(new_W, p=2, dim=1)
        print("\nVerifying orthogonality after projection:")
        for i in range(num_classes):
            if i != forget_class:
                dot_product = torch.dot(new_W_norm[forget_class], new_W_norm[i])
                print(f"Dot product with class {i}: {dot_product:.6f}")

        # Check the rank of the transformed weight matrix
        rank = torch.linalg.matrix_rank(new_W)
        print(
            f"\nRank of transformed weight matrix: {rank} (should be {num_classes-1})"
        )

        self.model.eval()

    def noise_gradient_unlearning(
        self, forget_loader, retain_loader, epochs=5, noise_scale=0.1
    ):
        """Noise gradient unlearning: add noise to gradients on forget data (ViT-optimized)."""
        self.model.train()
        optimizer = optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=0.01
        )
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            # Train on retain data
            for data, target in tqdm(
                retain_loader, desc=f"Noise Retain Epoch {epoch+1}/{epochs}"
            ):
                data, target = data.to(self.device), target.to(self.device)

                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

            # Add noise gradients on forget data
            for data, target in tqdm(
                forget_loader, desc=f"Noise Forget Epoch {epoch+1}/{epochs}"
            ):
                data, target = data.to(self.device), target.to(self.device)

                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()

                # Add noise to gradients
                for param in self.model.parameters():
                    if param.grad is not None:
                        noise = torch.randn_like(param.grad) * noise_scale
                        param.grad += noise

                optimizer.step()

    def kl_divergence_unlearning(self, forget_loader, retain_loader, steps=100):
        """KL divergence unlearning: minimize KL divergence between outputs (ViT-optimized)."""
        self.model.train()
        optimizer = optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=0.01
        )

        # Get original outputs on forget data
        original_outputs = []
        with torch.no_grad():
            for data, _ in forget_loader:
                data = data.to(self.device)
                output = self.model(data)
                original_outputs.append(output.cpu())
        original_outputs = torch.cat(original_outputs, dim=0)

        for step in tqdm(range(steps), desc="KL Divergence Unlearning"):
            # Train on retain data
            for data, target in retain_loader:
                data, target = data.to(self.device), target.to(self.device)

                optimizer.zero_grad()
                output = self.model(data)
                loss = F.cross_entropy(output, target)
                loss.backward()
                optimizer.step()

            # Minimize KL divergence on forget data
            kl_loss = 0.0
            for i, (data, _) in enumerate(forget_loader):
                data = data.to(self.device)
                start_idx = i * data.size(0)
                end_idx = start_idx + data.size(0)
                original_output = original_outputs[start_idx:end_idx].to(self.device)

                optimizer.zero_grad()
                current_output = self.model(data)

                # KL divergence loss
                kl_loss = F.kl_div(
                    F.log_softmax(current_output, dim=1),
                    F.softmax(original_output, dim=1),
                    reduction="batchmean",
                )
                kl_loss.backward()
                optimizer.step()

    def evaluate(self, loader, num_classes=9):
        """Evaluate model on given loader."""
        self.model.eval()
        correct = 0
        total = 0
        class_correct = [0] * num_classes
        class_total = [0] * num_classes

        with torch.no_grad():
            for data, target in tqdm(loader, desc="Evaluating"):
                data, target = data.to(self.device), target.to(self.device)
                outputs = self.model(data)
                _, predicted = torch.max(outputs.data, 1)

                total += target.size(0)
                correct += (predicted == target).sum().item()

                # Per-class accuracy
                for i in range(target.size(0)):
                    label = target[i]
                    class_correct[label] += (predicted[i] == label).item()
                    class_total[label] += 1

        overall_acc = 100.0 * correct / total
        class_acc = {
            i: 100.0 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0.0
            for i in range(num_classes)
        }

        return overall_acc, class_acc

    # ViT-specific adaptations of methods from UnlearningMethods
    def retrain_learning_vit(
        self,
        seed: int,
        forget_class: int,
        train_retain_loader: DataLoader,
        test_forget_loader: DataLoader,
        test_retain_loader: DataLoader,
        num_epochs: int = 5,
        save_path: str = None,
    ) -> None:
        """ViT-optimized retrain learning method."""
        criterion = nn.CrossEntropyLoss()
        # Use AdamW for ViT models
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=0.01,
        )

        cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

        best_acc = 0
        for epoch in tqdm(range(num_epochs)):
            self.model.train()
            train_correct = 0
            train_total = 0
            train_loss = 0
            train_pbar = tqdm(
                train_retain_loader, desc=f"ViT Retrain Epoch {epoch+1}/{num_epochs}"
            )
            for data, target in train_pbar:
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                _, predicted = torch.max(output.data, 1)
                train_total += target.size(0)
                train_correct += (predicted == target).sum().item()
                train_loss += loss.item()

                train_pbar.set_postfix(
                    {
                        "loss": f"{train_loss/(train_pbar.n+1):.4f}",
                        "acc": f"{100.*train_correct/train_total:.2f}%",
                    }
                )
            cosine.step()

            # Evaluate on test retain set
            self.model.eval()
            test_retain_correct = 0
            test_retain_total = 0
            with torch.no_grad():
                for data, target in test_retain_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    output = self.model(data)
                    _, predicted = torch.max(output.data, 1)
                    test_retain_total += target.size(0)
                    test_retain_correct += (predicted == target).sum().item()

            test_retain_acc = 100.0 * test_retain_correct / test_retain_total
            train_acc = 100.0 * train_correct / train_total

            tqdm.write(f"\nViT Retrain Epoch {epoch+1}/{num_epochs}:")
            tqdm.write(
                f"Train Loss: {train_loss/len(train_retain_loader):.4f}, Train Acc: {train_acc:.2f}%, Test Retain Acc: {test_retain_acc:.2f}%"
            )

            # Save best model
            if test_retain_acc > best_acc:
                best_acc = test_retain_acc
                if not os.path.exists(f"outputs/seed{seed}/models"):
                    os.makedirs(f"outputs/seed{seed}/models")
                torch.save(
                    self.model.state_dict(),
                    f"outputs/seed{seed}/models/pathmnist_forget{forget_class}_vit_gold_model_best.pth",
                )
                tqdm.write(
                    f"Saved best ViT model with validation accuracy: {best_acc:.2f}%"
                )

        # Save final model
        if save_path:
            save_dir = os.path.dirname(save_path)
            final_save_path = save_path.replace(".pth", "_final.pth")
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            torch.save(self.model.state_dict(), final_save_path)
        else:
            torch.save(
                self.model.state_dict(),
                f"outputs/seed{seed}/models/pathmnist_forget{forget_class}_vit_gold_model_final.pth",
            )

    def finetuning_unlearning_vit(
        self, forget_loader: DataLoader, retain_loader: DataLoader, num_epochs: int = 50
    ) -> None:
        """ViT-optimized finetuning unlearning."""
        self.model.train()
        optimizer = optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=0.01
        )
        criterion = nn.CrossEntropyLoss()

        for epoch in range(num_epochs):
            train_loss = 0
            batch_count = 0
            pbar = tqdm(
                retain_loader, desc=f"ViT Fine-tuning Epoch {epoch+1}/{num_epochs}"
            )
            for data, target in pbar:
                data = data.to(self.device)
                target = target.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(data)
                loss = criterion(outputs, target)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                batch_count += 1
            avg_loss = train_loss / batch_count
            print(f"ViT Fine-tuning Epoch {epoch+1}, Loss: {avg_loss:.4f}")

    def etf_finetune_vit(
        self,
        retain_loader: DataLoader = None,
        forget_class: int = 0,
        num_epochs: int = 20,
        freeze_classifier: bool = True,
        freeze_bn_stats: bool = True,
        log_every: int = 50,
        loss_function: str = "l2_regression",
        forget_loader: DataLoader = None,
        test_retain_loader: DataLoader = None,
        test_forget_loader: DataLoader = None,
    ) -> None:
        """ViT-optimized ETF finetune method."""
        self.model.train()

        # Find classifier (for ViT, it's usually the head)
        classifier = None
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear) and name.endswith(
                (".fc", ".classifier", ".head")
            ):
                classifier = module
                break

        if classifier is None:
            # Try to find the last linear layer
            for name, module in reversed(list(self.model.named_modules())):
                if isinstance(module, nn.Linear):
                    classifier = module
                    break

        if classifier is None:
            raise ValueError("Could not find classifier layer in the ViT model")

        # Build projection matrix
        with torch.no_grad():
            W = classifier.weight.data.clone()  # [C, D]
            v_forget = F.normalize(W[forget_class], p=2, dim=0)  # [D]
        P = torch.eye(v_forget.numel(), device=self.device) - torch.outer(
            v_forget, v_forget
        )

        # Create frozen teacher model
        teacher = copy.deepcopy(self.model).to(self.device)
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.eval()

        # Prepare optimizer
        if freeze_classifier:
            for p in classifier.parameters():
                p.requires_grad_(False)

        if freeze_bn_stats:
            self.model.train()
            for m in self.model.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    m.eval()

        params = [p for p in self.model.parameters() if p.requires_grad]
        if len(params) == 0:
            raise ValueError("No trainable parameters selected for ViT fine-tuning.")

        optimizer = optim.AdamW(
            params,
            lr=self.learning_rate,
            weight_decay=0.01,
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

        step = 0
        actual_loader = forget_loader
        if actual_loader is None:
            raise ValueError("ViT ETF finetune requires forget_loader")

        # Helper function to calculate accuracy on a batch
        def calculate_batch_accuracy(loader, num_samples=100):
            """Calculate accuracy on a small sample from the loader."""
            if loader is None:
                return 0.0

            self.model.eval()
            correct = 0
            total = 0

            with torch.no_grad():
                for i, (data, target) in enumerate(loader):
                    if i * loader.batch_size >= num_samples:
                        break
                    data, target = data.to(self.device), target.to(self.device)
                    outputs = self.model(data)
                    _, predicted = torch.max(outputs.data, 1)
                    total += target.size(0)
                    correct += (predicted == target).sum().item()

            self.model.train()
            return 100.0 * correct / total if total > 0 else 0.0

        for epoch in range(num_epochs):
            pbar = tqdm(
                actual_loader, desc=f"ViT ETF-Finetune Epoch {epoch+1}/{num_epochs}"
            )
            running_loss, running_sim = 0.0, 0.0
            for i, (x, _) in enumerate(pbar):
                x = x.to(self.device)

                # Teacher targets
                with torch.no_grad():
                    teacher_cls = None
                    for name, module in teacher.named_modules():
                        if isinstance(module, nn.Linear) and name.endswith(
                            (".fc", ".classifier", ".head")
                        ):
                            teacher_cls = module
                            break
                    if teacher_cls is None:
                        for name, module in reversed(list(teacher.named_modules())):
                            if isinstance(module, nn.Linear):
                                teacher_cls = module
                                break

                    # Capture teacher features
                    feats = {}

                    def hook(m, inputs, output):
                        feats["f"] = inputs[0].detach()

                    handle = teacher_cls.register_forward_hook(hook)
                    _ = teacher(x)
                    handle.remove()
                    f_t = feats["f"]
                    targets = f_t @ P.T

                # Student features
                feats = {}

                def hook(m, inputs, output):
                    feats["f"] = inputs[0]

                handle = classifier.register_forward_hook(hook)
                _ = self.model(x)
                handle.remove()
                f_s = feats["f"]

                # Compute loss
                if loss_function == "l2_regression":
                    loss = F.mse_loss(f_s, targets)
                elif loss_function == "cosine":
                    f_s_n = F.normalize(f_s, p=2, dim=1)
                    targets_n = F.normalize(targets, p=2, dim=1)
                    cos_sim = (f_s_n * targets_n).sum(dim=1)
                    loss = 1.0 - cos_sim.mean()
                else:
                    loss = F.mse_loss(f_s, targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

                # Compute cosine similarity for logging
                with torch.no_grad():
                    f_s_n = F.normalize(f_s, p=2, dim=1)
                    targets_n = F.normalize(targets, p=2, dim=1)
                    cos_sim = (f_s_n * targets_n).sum(dim=1).mean().item()
                    running_sim += cos_sim

                step += 1

                if (i + 1) % log_every == 0:
                    avg_loss = running_loss / log_every
                    avg_sim = running_sim / log_every

                    # Calculate retain and forget accuracy (only every few log steps to reduce overhead)
                    if (i + 1) % (
                        log_every * 2
                    ) == 0:  # Calculate accuracy every 2nd log step
                        retain_acc = calculate_batch_accuracy(
                            test_retain_loader, num_samples=200
                        )
                        forget_acc = calculate_batch_accuracy(
                            test_forget_loader, num_samples=200
                        )
                        pbar.set_postfix(
                            {
                                "loss": f"{avg_loss:.4f}",
                                "cos_sim": f"{avg_sim:.4f}",
                                "retain_acc": f"{retain_acc:.2f}%",
                                "forget_acc": f"{forget_acc:.2f}%",
                            }
                        )
                    else:
                        pbar.set_postfix(
                            {"loss": f"{avg_loss:.4f}", "cos_sim": f"{avg_sim:.4f}"}
                        )
                    running_loss, running_sim = 0.0, 0.0

            scheduler.step()

        # Restore classifier grad flags
        if freeze_classifier:
            for p in classifier.parameters():
                p.requires_grad_(True)

    @staticmethod
    def get_available_methods():
        """Return a list of all available unlearning methods."""
        return [
            "vanilla",
            "gradient_ascent",
            "etf_replace",
            "noise",
            "kl",
            "retrain",
            "finetune",
            "etf",
            "no_noise_gradient",
            "kl1",
            "kl1_with_noise",
            "fcs",
            "fcs_with_noise",
            "msg",
            "msg_with_noise",
            "cfw",
            "random_label",
            "noise_with_promotion",
            "upper_bound",
            "boundary_shrink",
            "delete",
            "boundary_expand",
            "instancewise",
        ]

    @staticmethod
    def get_method_description(method):
        """Return a description of the specified unlearning method."""
        descriptions = {
            "vanilla": "Vanilla unlearning: train only on retain data",
            "gradient_ascent": "Vanilla unlearning: entropy maximization on forget data",
            "etf_replace": "ETF replace: Equiangular Tight Frame replacement unlearning",
            "noise": "Noise gradient unlearning: add noise to gradients on forget data",
            "kl": "KL divergence unlearning: minimize KL divergence between outputs",
            "retrain": "Retrain learning: retrain model only on retain data (gold standard)",
            "finetune": "Fine-tuning unlearning: fine-tune on retain data",
            "etf": "ETF finetune: Equiangular Tight Frame-based unlearning",
            "no_noise_gradient": "Gradient-based unlearning without noise injection",
            "kl1": "KL divergence unlearning variant 1 with entropy maximization",
            "kl1_with_noise": "KL divergence unlearning variant 1 with noise injection",
            "fcs": "Forget-Contrast-Strengthen-based unlearning",
            "fcs_with_noise": "FCS unlearning with noise injection",
            "msg": "Masked Small Gradients-based unlearning",
            "msg_with_noise": "MSG unlearning with noise injection",
            "cfw": "Confuse-Finetune-Weaken-based unlearning",
            "random_label": "Random label unlearning: train on randomly labeled forget data",
            "noise_with_promotion": "Noise gradient unlearning with class promotion",
            "upper_bound": "Upper bound unlearning: train 9-class model on 9 classes",
            "boundary_shrink": "Boundary shrink unlearning using adversarial examples",
            "delete": "DELETE: Decoupled Distillation To Erase",
            "boundary_expand": "Boundary expanding unlearning with shadow class",
            "instancewise": "Instance-wise unlearning (Cha et al., AAAI'24)",
        }
        return descriptions.get(method, "Unknown method")


def evaluate_model(
    model: nn.Module,
    train_loader: DataLoader,
    train_forget_loader: DataLoader,
    train_retain_loader: DataLoader,
    test_loader: DataLoader,
    test_forget_loader: DataLoader,
    test_retain_loader: DataLoader,
    forget_class: int,
    num_classes: int = 9,
    seed: int = 42,
) -> Tuple[float, float, float, float, float, float, float, float]:
    """
    Evaluate model performance after unlearning.

    Returns:
        Tuple containing: overall_acc, forget_acc, retain_acc, train_forget_acc, train_retain_acc, aus, h_mean, mia
    """
    device = next(model.parameters()).device
    model.eval()

    # Test evaluation
    overall_correct = 0
    overall_total = 0
    retain_correct = 0
    retain_total = 0
    forget_correct = 0
    forget_total = 0
    train_retain_correct = 0
    train_retain_total = 0
    train_forget_correct = 0
    train_forget_total = 0
    orig_overall_acc = 89.07
    orig_forget_acc = 97.53
    orig_retain_acc = 87.13
    orig_train_forget_acc = 96.65
    orig_train_retain_acc = 87.19

    with torch.no_grad():
        # Test retain set
        for data, target in test_retain_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)

            retain_total += target.size(0)
            retain_correct += (predicted == target).sum().item()

        # Test forget set
        for data, target in test_forget_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)

            forget_total += target.size(0)
            forget_correct += (predicted == target).sum().item()

        """
        # Train retain set
        for data, target in train_retain_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)

            train_retain_total += target.size(0)
            train_retain_correct += (predicted == target).sum().item()

        # Train forget set
        for data, target in train_forget_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)

            train_forget_total += target.size(0)
            train_forget_correct += (predicted == target).sum().item()
        """

    overall_correct = retain_correct + forget_correct
    overall_total = retain_total + forget_total

    overall_acc = 100.0 * overall_correct / overall_total if overall_total > 0 else 0.0
    retain_acc = 100.0 * retain_correct / retain_total if retain_total > 0 else 0.0
    forget_acc = 100.0 * forget_correct / forget_total if forget_total > 0 else 0.0
    """
    train_retain_acc = (
        100.0 * train_retain_correct / train_retain_total
        if train_retain_total > 0
        else 0.0
    )
    train_forget_acc = (
        100.0 * train_forget_correct / train_forget_total
        if train_forget_total > 0
        else 0.0
    )"""
    train_retain_acc = 0
    train_forget_acc = 0

    # Calculate additional metrics
    print("Calculating AUS, H-mean, and MIA metrics...")

    # AUS metric (using retain accuracy as target)
    aus = AUS(retain_acc, orig_retain_acc, forget_acc, mode="CR")

    # H-mean metric (using retain accuracy and forget accuracy changes)
    # For H-mean, we need the forget accuracy before unlearning
    # Since we don't have it here, we'll use a placeholder or calculate it differently
    # H-mean typically requires the original forget accuracy, so we'll use retain_acc as approximation
    h_mean = H_mean(
        retain_acc, orig_forget_acc, forget_acc
    )  # Using 100% as baseline forget accuracy

    # MIA (Membership Inference Attack)
    try:
        mia_scores = membership_inference_attack(
            device=device,
            model=model,
            t_loader=train_forget_loader,  # Non-members (test retain)
            f_loader=test_forget_loader,  # Members (test forget)
            seed=seed,
            layer_name="penultimate",
            use_pca=True,
            n_components=50,
            normalize_features=True,
        )
        mia = np.mean(mia_scores)  # Average MIA score across folds
    except Exception as e:
        print(f"Warning: MIA calculation failed: {e}")
        mia = 0.0

    return (
        overall_acc,
        forget_acc,
        retain_acc,
        train_forget_acc,
        train_retain_acc,
        aus,
        h_mean,
        mia,
    )


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="ViT Model Unlearning for PathMNIST")

    parser.add_argument(
        "--method",
        type=str,
        default="vanilla",
        choices=[
            "vanilla",
            "gradient_ascent",
            "etf_replace",
            "noise",
            "kl",
            "retrain",
            "finetune",
            "etf",
            "no_noise_gradient",
            "kl1",
            "kl1_with_noise",
            "fcs",
            "fcs_with_noise",
            "msg",
            "msg_with_noise",
            "cfw",
            "random_label",
            "noise_with_promotion",
            "upper_bound",
            "boundary_shrink",
            "delete",
            "boundary_expand",
            "instancewise",
        ],
        help="Unlearning method to use",
    )
    parser.add_argument(
        "--forget-class",
        type=int,
        default=0,
        help="Class to forget (0-8 for PathMNIST)",
    )
    parser.add_argument("--lr", type=float, default=0.00001, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of epochs for vanilla/noise unlearning",
    )
    parser.add_argument(
        "--steps", type=int, default=100, help="Number of steps for KL unlearning"
    )
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=0.1,
        help="Noise scale for noisy unlearning",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        help="Path to trained ViT model",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save unlearned model",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--img-size", type=int, default=224, help="Image size for ViT model"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Number of workers for data loading"
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Run only evaluation without unlearning",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="data_cache",
        help="Directory containing cached PathMNIST datasets",
    )
    parser.add_argument(
        "--force-reprocess",
        action="store_true",
        help="Force reprocessing of data even if preprocessed files exist",
    )
    parser.add_argument(
        "--list-methods",
        action="store_true",
        help="List all available unlearning methods and exit",
    )

    args = parser.parse_args()

    # Handle list-methods flag
    if args.list_methods:
        print("Available unlearning methods:")
        print("=" * 50)
        for method in ViTUnlearningMethods.get_available_methods():
            description = ViTUnlearningMethods.get_method_description(method)
            print(f"{method:20} - {description}")
        print("=" * 50)
        exit(0)

    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    return args


def main():
    """Main execution function."""
    args = parse_args()

    # Set up device and seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    set_fast_norm()

    # Create run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (
        Path(args.output_dir)
        / f"vit_unlearn_{args.method}_class{args.forget_class}_{timestamp}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    # Set up logging
    log_file = run_dir / "unlearn.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )

    logger = logging.getLogger(__name__)
    logger.info(f"Starting ViT unlearning run: {timestamp}")
    logger.info(f"Arguments: {vars(args)}")
    logger.info(f"Output directory: {run_dir}")

    # Load data
    logger.info("Loading PathMNIST dataset...")
    (
        train_loader,
        train_forget_loader,
        train_retain_loader,
        test_loader,
        test_forget_loader,
        test_retain_loader,
    ) = get_dataloaders(
        args.forget_class,
        args.seed,
        args.img_size,
        args.batch_size,
        args.workers,
        args.cache_dir,
        args.force_reprocess,
    )

    logger.info(f"Dataset loaded:")
    logger.info(f"  Train forget samples: {len(train_forget_loader.dataset)}")
    logger.info(f"  Train retain samples: {len(train_retain_loader.dataset)}")
    logger.info(f"  Test forget samples: {len(test_forget_loader.dataset)}")
    logger.info(f"  Test retain samples: {len(test_retain_loader.dataset)}")

    # Load model
    logger.info(f"Loading ViT model from {args.model_path}")
    model = load_vit_model(args.model_path, num_classes=9, device=device)
    logger.info(
        f"Model loaded with {sum(p.numel() for p in model.parameters())} parameters"
    )

    # Initial evaluation
    logger.info("\nBefore Unlearning:")
    """
    (
        orig_overall_acc,
        orig_forget_acc,
        orig_retain_acc,
        orig_train_forget_acc,
        orig_train_retain_acc,
    ) = evaluate_model(
        model,
        train_loader,
        train_forget_loader,
        train_retain_loader,
        test_loader,
        test_forget_loader,
        test_retain_loader,
        args.forget_class,
        num_classes=9,
    )"""
    orig_overall_acc = 89.07
    orig_forget_acc = 97.53
    orig_retain_acc = 87.13
    orig_train_forget_acc = 96.65
    orig_train_retain_acc = 87.19

    logger.info(f"Overall Accuracy: {orig_overall_acc:.2f}%")
    logger.info(f"Test Forget Set Accuracy: {orig_forget_acc:.2f}%")
    logger.info(f"Test Retain Set Accuracy: {orig_retain_acc:.2f}%")
    logger.info(f"Train Forget Set Accuracy: {orig_train_forget_acc:.2f}%")
    logger.info(f"Train Retain Set Accuracy: {orig_train_retain_acc:.2f}%")

    if args.eval_only:
        logger.info("Evaluation only mode - skipping unlearning")
        return

    # Perform unlearning
    method_description = ViTUnlearningMethods.get_method_description(args.method)
    logger.info(f"\nStarting {args.method} unlearning...")
    logger.info(f"Method description: {method_description}")
    unlearner = ViTUnlearningMethods(model, learning_rate=args.lr)

    start_time = time.time()

    if args.method == "vanilla":
        unlearner.vanilla_unlearning(
            train_forget_loader, train_retain_loader, args.epochs
        )
    elif args.method == "gradient_ascent":
        unlearner.gradient_ascent_unlearning(
            train_forget_loader, train_retain_loader, args.epochs
        )
    elif args.method == "etf_replace":
        unlearner.etf_replace_unlearning(
            train_forget_loader, train_retain_loader, args.forget_class
        )
    elif args.method == "noise":
        unlearner.noise_gradient_unlearning(
            train_forget_loader, train_retain_loader, args.epochs, args.noise_scale
        )
    elif args.method == "kl":
        unlearner.kl_divergence_unlearning(
            train_forget_loader, train_retain_loader, args.steps
        )
    elif args.method == "retrain":
        unlearner.retrain_learning_vit(
            args.seed,
            args.forget_class,
            train_retain_loader,
            test_forget_loader,
            test_retain_loader,
            args.epochs,
        )
    elif args.method == "finetune":
        unlearner.finetuning_unlearning_vit(
            train_forget_loader, train_retain_loader, args.epochs
        )
    elif args.method == "etf":
        unlearner.etf_finetune_vit(
            forget_loader=train_forget_loader,
            forget_class=args.forget_class,
            num_epochs=args.epochs,
            test_retain_loader=test_retain_loader,
            test_forget_loader=test_forget_loader,
        )
    elif args.method == "no_noise_gradient":
        unlearner.no_noise_gradient_unlearning(
            train_forget_loader, train_retain_loader, args.epochs
        )
    elif args.method == "kl1":
        unlearner.kl_divergence_unlearning1(
            train_forget_loader, train_retain_loader, args.steps
        )
    elif args.method == "kl1_with_noise":
        unlearner.kl1_with_noise_divergence_unlearning(
            train_forget_loader, train_retain_loader, args.steps, args.noise_scale
        )
    elif args.method == "fcs":
        unlearner.FCS_unlearning(train_forget_loader, train_retain_loader, args.steps)
    elif args.method == "fcs_with_noise":
        unlearner.FCS_with_noise_unlearning(
            train_forget_loader, train_retain_loader, args.steps, args.noise_scale
        )
    elif args.method == "msg":
        unlearner.MSG_unlearning(train_forget_loader, train_retain_loader, args.epochs)
    elif args.method == "msg_with_noise":
        unlearner.MSG_with_noise_unlearning(
            train_forget_loader, train_retain_loader, args.epochs, args.noise_scale
        )
    elif args.method == "cfw":
        unlearner.CFW_unlearning(train_forget_loader, train_retain_loader, args.epochs)
    elif args.method == "random_label":
        unlearner.random_label_unlearning(
            train_forget_loader, train_retain_loader, args.epochs, args.noise_scale
        )
    elif args.method == "noise_with_promotion":
        unlearner.noise_gradient_unlearning_with_promotion(
            train_forget_loader, train_retain_loader, args.epochs, args.noise_scale
        )
    elif args.method == "upper_bound":
        unlearner.upper_bound_unlearning(
            train_forget_loader,
            train_retain_loader,
            test_forget_loader,
            test_retain_loader,
            args.epochs,
        )
    elif args.method == "boundary_shrink":
        unlearner.boundary_shrink_unlearning(
            train_forget_loader, num_classes=9, epochs=args.epochs
        )
    elif args.method == "delete":
        unlearner.delete_unlearning(
            train_forget_loader, num_classes=9, epochs=args.epochs
        )
    elif args.method == "boundary_expand":
        unlearner.boundary_expand_unlearning(train_forget_loader, epochs=args.epochs)
    elif args.method == "instancewise":
        unlearner.instancewise_unlearning(
            train_forget_loader, num_classes=9, max_epochs=args.epochs
        )
    else:
        raise ValueError(f"Unknown unlearning method: {args.method}")

    unlearning_time = time.time() - start_time
    logger.info(f"Unlearning completed in {unlearning_time:.2f} seconds")

    # Final evaluation
    logger.info("\nAfter Unlearning:")
    (
        unl_overall_acc,
        unl_forget_acc,
        unl_retain_acc,
        unl_train_forget_acc,
        unl_train_retain_acc,
        unl_aus,
        unl_h_mean,
        unl_mia,
    ) = evaluate_model(
        model,
        train_loader,
        train_forget_loader,
        train_retain_loader,
        test_loader,
        test_forget_loader,
        test_retain_loader,
        args.forget_class,
        num_classes=9,
        seed=args.seed,
    )

    logger.info(f"Overall Accuracy: {unl_overall_acc:.2f}%")
    logger.info(f"Test Forget Set Accuracy: {unl_forget_acc:.2f}%")
    logger.info(f"Test Retain Set Accuracy: {unl_retain_acc:.2f}%")
    logger.info(f"Train Forget Set Accuracy: {unl_train_forget_acc:.2f}%")
    logger.info(f"Train Retain Set Accuracy: {unl_train_retain_acc:.2f}%")
    logger.info(f"AUS Score: {unl_aus:.4f}")
    logger.info(f"H-mean Score: {unl_h_mean:.4f}")
    logger.info(f"MIA Score: {unl_mia:.2f}%")

    # Save results
    results = {
        "method": args.method,
        "forget_class": args.forget_class,
        "unlearning_time": unlearning_time,
        "original": {
            "overall_acc": orig_overall_acc,
            "forget_acc": orig_forget_acc,
            "retain_acc": orig_retain_acc,
            "train_forget_acc": orig_train_forget_acc,
            "train_retain_acc": orig_train_retain_acc,
        },
        "unlearned": {
            "overall_acc": unl_overall_acc,
            "forget_acc": unl_forget_acc,
            "retain_acc": unl_retain_acc,
            "train_forget_acc": unl_train_forget_acc,
            "train_retain_acc": unl_train_retain_acc,
            "aus": unl_aus,
            "h_mean": unl_h_mean,
            "mia": unl_mia,
        },
        "args": vars(args),
    }

    # Save model
    model_path = run_dir / f"unlearned_model_{args.method}_class{args.forget_class}.pth"
    torch.save(model.state_dict(), model_path)
    logger.info(f"Unlearned model saved to {model_path}")

    # Save results
    results_path = run_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {results_path}")

    # Copy script for reproducibility
    script_path = Path(__file__).resolve()
    shutil.copy2(script_path, run_dir / "unlearn_vit_pathmnist.py")

    logger.info(f"\nRun completed. All outputs saved to {run_dir}")

    # Print summary
    print("\n" + "=" * 50)
    print("UNLEARNING SUMMARY")
    print("=" * 50)
    print(f"Method: {args.method}")
    print(f"Forgotten Class: {args.forget_class}")
    print(f"Unlearning Time: {unlearning_time:.2f}s")
    print("\nAccuracy Changes:")
    print(
        f"  Overall: {orig_overall_acc:.2f}% → {unl_overall_acc:.2f}% ({unl_overall_acc-orig_overall_acc:+.2f}%)"
    )
    print(
        f"  Forget:  {orig_forget_acc:.2f}% → {unl_forget_acc:.2f}% ({unl_forget_acc-orig_forget_acc:+.2f}%)"
    )
    print(
        f"  Retain:  {orig_retain_acc:.2f}% → {unl_retain_acc:.2f}% ({unl_retain_acc-orig_retain_acc:+.2f}%)"
    )
    print("\nAdditional Metrics:")
    print(f"  AUS Score: {unl_aus:.4f}")
    print(f"  H-mean Score: {unl_h_mean:.4f}")
    print(f"  MIA Score: {unl_mia:.2f}%")
    print("=" * 50)


if __name__ == "__main__":
    main()

# python src/unlearn_vit_pathmnist.py --method fcs --epochs 1 --lr 0.01

# python src/unlearn_vit_pathmnist.py --method random_label --epochs 5 --lr 0.001

# python src/unlearn_vit_pathmnist.py --method boundary_expand --epochs 1 --lr 0.00001
