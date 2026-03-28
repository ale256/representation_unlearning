import os
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from metrics import (
    membership_inference_attack,
    # membership_inference_attack_features,
    membership_inference_attack_features_ensemble,
)
from utils import load_model


# =====================
# Configuration (edit here)
# =====================
# Path to trained model checkpoint (state_dict)
MODEL_PATH = ""

# Dataset: "cifar10" or "cifar100"
DATASET = "cifar10"

# Class id to treat as members (train forget)
FORGET_CLASS = 0

# Random seed
SEED = 0

# Data settings
BATCH_SIZE = 256
NUM_WORKERS = 8
DATA_ROOT = "./data"


def detect_num_classes_from_checkpoint(checkpoint_path: str, default: int = 10) -> int:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(checkpoint, dict):
            if "fc.weight" in checkpoint:
                return checkpoint["fc.weight"].shape[0]
            if "fc.bias" in checkpoint:
                return checkpoint["fc.bias"].shape[0]
            if "state_dict" in checkpoint:
                sd = checkpoint["state_dict"]
                if "fc.weight" in sd:
                    return sd["fc.weight"].shape[0]
                if "fc.bias" in sd:
                    return sd["fc.bias"].shape[0]
    except Exception:
        pass
    return default


def get_cifar_loaders_no_aug(
    dataset: str, forget_class: int, batch_size: int, num_workers: int, data_root: str
):
    mean = {"cifar10": (0.4914, 0.4822, 0.4465), "cifar100": (0.5071, 0.4867, 0.4408)}
    std = {"cifar10": (0.2023, 0.1994, 0.2010), "cifar100": (0.2675, 0.2565, 0.2761)}

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean[dataset], std[dataset])]
    )

    if dataset == "cifar10":
        train_ds = datasets.CIFAR10(
            root=data_root, train=True, transform=transform, download=True
        )
        test_ds = datasets.CIFAR10(
            root=data_root, train=False, transform=transform, download=True
        )
        num_classes = 10
    elif dataset == "cifar100":
        train_ds = datasets.CIFAR100(
            root=data_root, train=True, transform=transform, download=True
        )
        test_ds = datasets.CIFAR100(
            root=data_root, train=False, transform=transform, download=True
        )
        num_classes = 100
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    targets = np.array(train_ds.targets)
    forget_idx = np.where(targets == forget_class)[0]
    retain_idx = np.where(targets != forget_class)[0]

    train_forget_ds = Subset(train_ds, forget_idx)
    train_retain_ds = Subset(train_ds, retain_idx)

    train_forget_loader = DataLoader(
        train_forget_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    train_retain_loader = DataLoader(
        train_retain_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_retain_loader, train_forget_loader, test_loader, num_classes


def main():
    # Set random seeds
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build data loaders (no augmentation)
    retain_loader, forget_loader, test_loader, expected_classes = (
        get_cifar_loaders_no_aug(
            DATASET, FORGET_CLASS, BATCH_SIZE, NUM_WORKERS, DATA_ROOT
        )
    )

    # Load model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")
    detected = detect_num_classes_from_checkpoint(MODEL_PATH, default=expected_classes)
    model = load_model(MODEL_PATH, num_classes=detected).to(device)
    model.eval()

    # In our MIA, members=forget train subset, non-members=test set
    scores = membership_inference_attack(
        device, model, test_loader, forget_loader, SEED
    )
    # scores is array of per-fold accuracies already multiplied by 100
    mean_score = float(np.mean(scores))
    std_score = float(np.std(scores))

    print(f"MIA accuracy per fold (%): {np.round(scores, 2).tolist()}")
    print(f"MIA accuracy mean ± std (%): {mean_score:.2f} ± {std_score:.2f}")

    # Run feature-based MIA methods
    print("\n=== Feature-based MIA Results ===")

    # Feature-based MIA with penultimate layer
    try:
        print("\n1. Feature-based MIA (penultimate layer):")
        feature_scores_penultimate = membership_inference_attack_features(
            device=device,
            model=model,
            t_loader=test_loader,
            f_loader=forget_loader,
            seed=SEED,
            layer_name="penultimate",
            use_pca=True,
            n_components=50,
            normalize_features=True,
        )
        print(f"Feature-based MIA (penultimate): {feature_scores_penultimate:.2f}%")
    except Exception as e:
        print(f"Error in penultimate layer MIA: {e}")

    # Feature-based MIA with all layers
    try:
        print("\n2. Feature-based MIA (all layers):")
        feature_scores_all = membership_inference_attack_features(
            device=device,
            model=model,
            t_loader=test_loader,
            f_loader=forget_loader,
            seed=SEED,
            layer_name="all_layers",
            use_pca=True,
            n_components=100,
            normalize_features=True,
        )
        print(f"Feature-based MIA (all layers): {feature_scores_all:.2f}%")
    except Exception as e:
        print(f"Error in all layers MIA: {e}")

    # Ensemble feature-based MIA
    try:
        print("\n3. Feature-based MIA (ensemble):")
        feature_scores_ensemble = membership_inference_attack_features_ensemble(
            device=device,
            model=model,
            t_loader=test_loader,
            f_loader=forget_loader,
            seed=SEED,
            layer_names=["penultimate", "all_layers"],
            use_pca=True,
            n_components=50,
        )
        print(f"Feature-based MIA (ensemble): {feature_scores_ensemble:.2f}%")
    except Exception as e:
        print(f"Error in ensemble MIA: {e}")


if __name__ == "__main__":
    main()
