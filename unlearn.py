"""
Machine Learning Model Unlearning Script
--------------------------------------
This script implements various methods for making a trained model "forget" certain data,
either entire classes (CR mode) or specific samples (HR mode).

Key Features:
- Supports multiple unlearning methods (vanilla, noise, KL divergence, etc.)
- Two unlearning modes: Class Removal (CR) and Hard Removal (HR)
- Comprehensive evaluation metrics and visualization
- Support for CIFAR10 dataset
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm
import models
from typing import Tuple, Dict, List
import argparse
from pathlib import Path
from datetime import datetime
import logging
import shutil
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from methods import UnlearningMethods
from utils import (
    set_random_seed,
    create_run_dir,
    setup_logging,
    plot_accuracy_comparison,
    plot_confusion_matrix,
    find_model_path,
    load_model,
    calculate_differences,
)
from collections import defaultdict
from metrics import (
    membership_inference_attack,
    ain,
    calculate_rt,
    compute_weight_distance,
    analyze_prediction_distribution,
    AUS,
    H_mean,
)
import torchvision
import os
import copy
import time


def get_dataloaders(
    forget_class: int, seed: int, dataset: str = "cifar10"
) -> Tuple[DataLoader, DataLoader]:
    """
    Prepare data loaders for unlearning in Class Removal (CR) mode

    Args:
        forget_class: The class to be forgotten
        seed: Random seed for reproducibility
        dataset: Dataset name ('cifar10' or 'cifar100')

    Returns:
        Tuple of DataLoaders for:
        - Training data
        - Data to forget
        - Data to retain
        - Test data
        - Test data for forgotten class
        - Test data for retained classes
    """

    # Set seed for worker initialization for reproducibility
    def seed_worker(worker_id):
        worker_seed = seed
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    g = torch.Generator()
    g.manual_seed(seed)

    # Dataset-specific normalization
    mean = {
        "cifar10": (0.4914, 0.4822, 0.4465),
        "cifar100": (0.5071, 0.4867, 0.4408),
    }
    std = {
        "cifar10": (0.2023, 0.1994, 0.2010),
        "cifar100": (0.2675, 0.2565, 0.2761),
    }

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean[dataset], std[dataset]),
        ]
    )

    if dataset == "cifar10":
        train_dataset = datasets.CIFAR10(
            root="../data", train=True, transform=transform, download=True
        )
        test_dataset = datasets.CIFAR10(
            root="../data", train=False, transform=transform, download=True
        )
    elif dataset == "cifar100":
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean[dataset], std[dataset]),
            ]
        )

        train_dataset = datasets.CIFAR100(
            root="../data", train=True, transform=transform, download=True
        )
        train_dataset_no_aug = datasets.CIFAR100(
            root="../data", train=True, transform=transform, download=True
        )
        test_dataset = datasets.CIFAR100(
            root="../data", train=False, transform=transform, download=True
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    # Split training data into forget and retain sets
    all_indices = np.arange(len(train_dataset))
    labels = np.array([label for _, label in train_dataset])
    train_retain_mask = labels != forget_class

    # Create separate datasets
    train_retain_dataset = Subset(train_dataset, all_indices[train_retain_mask])
    train_forget_dataset = Subset(train_dataset, all_indices[~train_retain_mask])

    # Create data loaders with appropriate settings
    train_forget_loader = DataLoader(
        train_forget_dataset,
        batch_size=512,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    train_retain_loader = DataLoader(
        train_retain_dataset,
        batch_size=512,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=512,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    # Create forget dataset from testng data
    # 生成全量索引数组
    all_indices = np.arange(len(test_dataset))

    # 生成布尔掩码
    labels = np.array([label for _, label in test_dataset])
    test_retain_mask = labels != forget_class

    # 分割数据集
    test_retain_dataset = Subset(test_dataset, all_indices[test_retain_mask])
    test_forget_dataset = Subset(test_dataset, all_indices[~test_retain_mask])
    # 检查总样本数是否一致
    assert len(test_forget_dataset) + len(test_retain_dataset) == len(test_dataset)

    test_forget_loader = DataLoader(
        test_forget_dataset,
        batch_size=512,
        shuffle=False,
        worker_init_fn=seed_worker,
        generator=g,
    )

    test_retain_loader = DataLoader(
        test_retain_dataset,
        batch_size=512,
        shuffle=False,
        worker_init_fn=seed_worker,
        generator=g,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1024,
        shuffle=False,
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


def get_dsets(dataset, file_fgt=None):
    """
    Prepare datasets for Hard Removal (HR) mode

    Args:
        dataset: Name of the dataset (e.g., 'cifar10')
        file_fgt: Path to file containing indices of samples to forget

    Returns:
        DataLoaders for training, testing, forgetting, and retaining
    """
    mean = {
        "cifar10": (0.4914, 0.4822, 0.4465),
        "cifar100": (0.5071, 0.4867, 0.4408),
        "tinyImagenet": (0.485, 0.456, 0.406),
    }

    std = {
        "cifar10": (0.2023, 0.1994, 0.2010),
        "cifar100": (0.2675, 0.2565, 0.2761),
        "tinyImagenet": (0.229, 0.224, 0.225),
    }

    transform_list = [
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean[dataset], std[dataset]),
    ]

    transform_list_test = [
        transforms.ToTensor(),
        transforms.Normalize(mean[dataset], std[dataset]),
    ]

    # if args.model =='ViT':
    #    transform_list.insert(0, transforms.RandomCrop(224, padding=28))
    #    transform_list.insert(0, transforms.Resize(224, antialias=True))
    #    transform_list_test.insert(0, transforms.Resize(224, antialias=True))
    # else:
    #    transform_list.insert(0,transforms.RandomCrop(64, padding=8) if args.dataset == 'tinyImagenet' else transforms.RandomCrop(32, padding=4))
    transform_list.insert(0, transforms.RandomCrop(32, padding=4))

    transform_dset = transforms.Compose(transform_list)
    transform_test = transforms.Compose(transform_list_test)

    if dataset == "cifar10":
        train_set = torchvision.datasets.CIFAR10(
            root="../", train=True, download=True, transform=transform_test
        )
        held_out = torchvision.datasets.CIFAR10(
            root="../", train=False, download=True, transform=transform_test
        )
        if file_fgt is None:
            forget_idx = np.loadtxt(
                "data/forget_id_files/forget_idx_5000_cifar10.txt"
            ).astype(np.int64)
        else:
            forget_idx = np.loadtxt(file_fgt).astype(np.int64)

    train_loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=8)

    ### get held out dataset for generating test and validation
    test_set, val_set = random_split(held_out, [0.5, 0.5])
    test_loader = DataLoader(
        test_set, batch_size=1024, drop_last=True, shuffle=False, num_workers=8
    )
    val_loader = DataLoader(
        val_set, batch_size=64, drop_last=True, shuffle=False, num_workers=8
    )

    # construct indices of retain from those of the forget set
    forget_mask = np.zeros(len(train_set.targets), dtype=bool)
    forget_mask[forget_idx] = True
    retain_idx = np.arange(forget_mask.size)[~forget_mask]
    train_set_clone = copy.deepcopy(train_set)
    train_set_clone.transform = transform_test
    forget_set = Subset(train_set_clone, forget_idx)
    retain_set = Subset(train_set, retain_idx)

    train_forget_loader = DataLoader(
        forget_set, batch_size=64, drop_last=False, shuffle=False, num_workers=8
    )
    train_retain_loader = DataLoader(
        retain_set, batch_size=64, drop_last=False, shuffle=True, num_workers=8
    )

    return train_loader, test_loader, train_forget_loader, train_retain_loader


def get_surrogate(args, device, original_model=None):
    mean = {
        "subset_tiny": (0.485, 0.456, 0.406),
        "subset_Imagenet": (0.4914, 0.4822, 0.4465),
        "subset_rnd_img": (0.5969, 0.5444, 0.4877),
        "subset_COCO": (0.4717, 0.4486, 0.4089),
        "subset_gaussian_noise": (0, 0, 0),
    }

    std = {
        "subset_tiny": (0.229, 0.224, 0.225),
        "subset_Imagenet": (0.229, 0.224, 0.225),
        "subset_rnd_img": (0.3366, 0.3260, 0.3411),
        "subset_COCO": (0.2754, 0.2708, 0.2852),
        "subset_gaussian_noise": (1, 1, 1),
    }

    transform_list = [
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean[args.surrogate_dataset], std[args.surrogate_dataset]),
    ]

    transform_list_test = [
        transforms.ToTensor(),
        transforms.Normalize(mean[args.surrogate_dataset], std[args.surrogate_dataset]),
    ]

    # if args.model =='ViT':
    #    transform_list.insert(0,transforms.RandomCrop(224, padding=28))
    #    transform_list.insert(0,transforms.Resize(224, antialias=True))
    #    transform_list_test.insert(0,transforms.Resize(224, antialias=True))
    # else:
    #    transform_list.insert(0,transforms.RandomCrop(64, padding=8)
    #                          if args.dataset == 'tinyImagenet' else transforms.RandomCrop(32, padding=4))
    transform_list.insert(transforms.RandomCrop(32, padding=4))

    transform_dset = transforms.Compose(transform_list)
    transform_test = transforms.Compose(transform_list_test)

    if args.surrogate_dataset != "subset_gaussian_noise":
        if args.mode == "CR":
            set = torchvision.datasets.ImageFolder(
                root=os.path.join(
                    opt.data_path, "surrogate_data/", opt.surrogate_dataset + "_split"
                ),
                transform=transform_dset,
            )
        else:
            set = torchvision.datasets.ImageFolder(
                root=os.path.join(
                    opt.data_path, "surrogate_data/", opt.surrogate_dataset + "_split"
                ),
                transform=transform_test,
            )
        if args.surrogate_quantity == -1:
            subset = set
        else:
            class_list = [
                i for i in range(min(opt.surrogate_quantity, len(set.classes)))
            ]
            idx = [i for i in range(len(set)) if set.imgs[i][1] in class_list]
            # build the appropriate subset
            subset = torch.utils.data.Subset(set, idx)
    else:
        # dataset from pt tensor
        subset = []
        if opt.surrogate_quantity == -1:
            opt.surrogate_quantity = 10

        for i in range(opt.surrogate_quantity):
            fname = f"{opt.data_path}/surrogate_data/{opt.surrogate_dataset}_split/{i}/gaussian_noise_{i}.pt"
            print(fname)
            imgs = torch.load(fname)
            labels = torch.zeros(imgs.shape[0])
            subset.append(torch.utils.data.TensorDataset(imgs, labels))
        subset = torch.utils.data.ConcatDataset(subset)

    loader_surrogate = DataLoader(
        subset, batch_size=opt.batch_size, shuffle=True, num_workers=opt.num_workers
    )
    if args.mode == "HR":
        bbone = torch.nn.Sequential(
            *(list(original_model.children())[:-1] + [torch.nn.Flatten()])
        )
        fc = original_model.fc
        bbone.eval()
        # forward pass into the original model
        logits = []
        dset = []
        labels = []
        features_sur = []
        for img, lb in loader_surrogate:
            with torch.no_grad():
                output = original_model(img.to(device))
                logits.append(output.detach().cpu())
                lb = torch.argmax(output, dim=1).detach().cpu()
                dset.append(img)
                labels.append(lb)
                features_sur.append(bbone(img.to(device)).detach().cpu())

        logits = torch.cat(logits)
        dset = torch.cat(dset)
        labels = torch.cat(labels)
        features_sur = torch.cat(features_sur)

        clean_logits = []
        clean_labels = []
        clean_dset = []

        dataset_wlogits = custom_Dset_surrogate(dset, labels, logits)
        print("LEN surrogate", dataset_wlogits.__len__())

        class_sample_count = torch.zeros_like(labels)
        for i in range(opt.num_classes):
            class_sample_count[labels == i] = len(torch.where(labels == i)[0])
        # correct for undersampled output
        class_sample_count[class_sample_count < 3] = 5

        weights = 1 / torch.Tensor(class_sample_count)

        sampler = torch.utils.data.sampler.WeightedRandomSampler(
            weights, num_samples=dataset_wlogits.__len__(), replacement=True
        )
        loader_surrogate = DataLoader(
            dataset_wlogits,
            batch_size=opt.batch_size,
            num_workers=opt.num_workers,
            sampler=sampler,
        )  #

    return loader_surrogate


def parse_args():
    """
    Parse command line arguments for the unlearning process

    Arguments include:
    - method: Which unlearning method to use
    - forget-class: Which class to forget (for CR mode)
    - lr: Learning rate
    - batch-size: Batch size for training
    - epochs: Number of training epochs
    - model-path: Path to pre-trained model
    - output-dir: Where to save results
    - seed: Random seed
    - mode: CR or HR
    - dataset: Which dataset to use
    """
    parser = argparse.ArgumentParser(description="Model Unlearning for MNIST")

    parser.add_argument(
        "--method",
        type=int,
        default=16,
        help="Unlearning method to use (0=gold, 1=FT, 2=vanilla, 3=noise, 4=kl, 5=kl1, 6=FCS, 7=MSG, 8=CFW, 9=FCS_with_noise, 10=MSG_with_noise, 11=kl1_with_noise, 12=no_noise, 13=random_label, 14=noise_gradient_with_promotion, 15=ETF_replace, 16=noisy_with_fixed_classifier, 17=upper_bound, 18=boundary_shrink, 19=DELETE, 20=boundary_expand, 21=approx_data_deletion, 22=instancewise_unlearning, 23=etf_finetune, 24=etf_projection_self_finetune)",
    )
    parser.add_argument(
        "--forget-class", type=int, default=0, help="Class to forget (default: 0)"
    )
    parser.add_argument(
        "--lr", type=float, default=0.01, help="Learning rate (default: 0.0005)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=512, help="Batch size (default: 256)"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Number of steps for KL unlearning (default: 100)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of epochs for vanilla/noise unlearning (default: 5)",
    )
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=0,
        help="Noise scale for noisy unlearning (default: 0.1)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        help="Path to trained model",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save unlearned model",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 42)")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Run only evaluation without unlearning",
    )
    parser.add_argument("--surrogate_dataset", type=str, default="subset_Imagenet")
    parser.add_argument("--mode", type=str, default="CR")
    parser.add_argument(
        "--dataset", type=str, default="cifar10", choices=["cifar10", "cifar100"]
    )

    args = parser.parse_args()

    # Create base output directory if it doesn't exist
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    return args


def evaluate_model(
    *,
    seed: int = None,
    mode: str = "CR",
    model: nn.Module,
    train_loader: DataLoader = None,
    train_forget_loader: DataLoader = None,
    train_retain_loader: DataLoader = None,
    test_loader: DataLoader = None,
    test_forget_loader: DataLoader = None,
    test_retain_loader: DataLoader = None,
    class_to_check: int = None,
    runtime: float = 0.0,
    num_classes: int = 100,
) -> Tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    List[float],
    np.ndarray,
    float,
]:
    """
    Evaluate model performance after unlearning

    Returns:
        Tuple containing:
        - overall_acc: Overall test accuracy
        - forget_acc: Test forget set accuracy (test set samples from forgotten class)
        - retain_acc: Test retain set accuracy (test set samples from retained classes)
        - train_forget_acc: Train forget set accuracy (training samples from forgotten class)
        - train_retain_acc: Train retain set accuracy (training samples from retained classes)
        - aus: Area Under Sensitivity curve
        - MIA: Membership Inference Attack success rate
        - AIN: Anytime Inference Number
        - epoch: RT (Retraining Time) metric
        - distance: Weight distance from gold model
        - h_mean: Harmonic mean of retain accuracy and forget accuracy drop
        - class_accuracies: Per-class accuracy list
        - cm: Confusion matrix
        - runtime: Runtime in seconds
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if next(model.parameters()).device != device:
        model = model.to(device)

    model.eval()
    original_total = 0
    original_correct = 0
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
    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    all_preds = []
    all_targets = []

    if mode == "CR":
        with torch.no_grad():
            for data, target in test_retain_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)

                retain_total += target.size(0)
                retain_correct += (predicted == target).sum().item()

                # Collect predictions and targets for confusion matrix
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())

                # Calculate per-class accuracy
                for i in range(len(target)):
                    label = target[i]
                    class_total[label] += 1
                    if predicted[i] == label:
                        class_correct[label] += 1
            for data, target in test_forget_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)

                forget_total += target.size(0)
                forget_correct += (predicted == target).sum().item()

                # Collect predictions and targets for confusion matrix
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())

                # Calculate per-class accuracy
                for i in range(len(target)):
                    label = target[i]
                    class_total[label] += 1
                    if predicted[i] == label:
                        class_correct[label] += 1

            # Evaluate on train retain set
            for data, target in train_retain_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)

                train_retain_total += target.size(0)
                train_retain_correct += (predicted == target).sum().item()

            # Evaluate on train forget set
            for data, target in train_forget_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)

                train_forget_total += target.size(0)
                train_forget_correct += (predicted == target).sum().item()

        overall_correct = retain_correct + forget_correct
        overall_total = retain_total + forget_total
        overall_acc = 100.0 * overall_correct / overall_total
        retain_acc = 100.0 * retain_correct / retain_total
        forget_acc = 100.0 * forget_correct / forget_total
        train_retain_acc = (
            100.0 * train_retain_correct / train_retain_total
            if train_retain_total > 0
            else 0.0
        )
        train_forget_acc = (
            100.0 * train_forget_correct / train_forget_total
            if train_forget_total > 0
            else 0.0
        )

        # Calculate per-class accuracies
        class_accuracies = [
            100 * correct / total if total > 0 else 0
            for correct, total in zip(class_correct, class_total)
        ]

        """times"""
        # Load full model for comparison (original model before unlearning)
        try:

            full_model = load_model(full_model_path, num_classes).to(device)
            full_model.eval()
        except Exception as e:
            logging.warning(f"Could not load full model: {e}")
            full_model = None

        # Try to load gold model if it exists
        gold_model_path = f"outputs/seed{seed}/models/cifar{num_classes}_forget{class_to_check}_gold_model_best.pth"
        if os.path.exists(gold_model_path):
            gold_model = load_model(gold_model_path, num_classes).to(device)
            gold_model.eval()
        else:
            # Use full model as fallback if gold model doesn't exist
            logging.warning(
                f"Gold model not found at {gold_model_path}, using full model as fallback"
            )
            gold_model = full_model

        # Calculate AccForget using full_model (original model performance on forget set)
        # full_forget_correct = 0
        # full_forget_total = 0
        # with torch.no_grad():
        #     for data, target in test_forget_loader:
        #         data, target = data.to(device), target.to(device)
        #         outputs = full_model(data)
        #         _, predicted = torch.max(outputs.data, 1)

        #         full_forget_total += target.size(0)
        #         full_forget_correct += (predicted == target).sum().item()
        # AccForget = 100 * full_forget_correct / full_forget_total
        # print("AccForget", AccForget)
        # AIN = ain(
        #     device,
        #     model,
        #     gold_model,
        #     train_loader,
        #     test_forget_loader,
        #     AccForget,
        #     batch_size=64,
        #     error_range=0.1,
        #     lr=0.001,
        # )
        print("Warning: AIN is not implemented")
        AIN = 0
        # epoch = calculate_rt(device, model, train_loader, test_forget_loader, AccForget)
        print("Warning: epoch is not implemented")
        epoch = 0

        # compute weight distances between unlearn and gold model
        if gold_model is not None:
            distance = compute_weight_distance(model, gold_model, verbose=True)
            print(f"Weight Distance: {distance:.6f}")
        else:
            distance = 0.0
            print("Weight Distance: 0.0 (gold model not available)")

        """AUS"""
        # Calculate original model performance on full test set
        original_total = 0
        original_correct = 0
        if full_model is not None:
            with torch.no_grad():
                for data, target in test_retain_loader:
                    data, target = data.to(device), target.to(device)
                    outputs = full_model(data)
                    _, predicted = torch.max(outputs.data, 1)

                    original_total += target.size(0)
                    original_correct += (predicted == target).sum().item()
                original_retain_acc = (
                    100.0 * original_correct / original_total
                    if original_total > 0
                    else 0.0
                )
        else:
            original_retain_acc = 0.0
        print("==============")
        print("overall_acc", overall_acc)
        print("retain_acc", retain_acc)
        print("original_retain_acc", original_retain_acc)
        print("forget_acc", forget_acc)
        print("==============")
        # aus = AUS(overall_acc, original_acc, forget_acc, mode)
        print("Using modified AUS (on retain_acc)")
        aus = AUS(retain_acc, original_retain_acc, forget_acc, mode)

        # Calculate H_mean (harmonic mean of retain accuracy and forget accuracy drop)
        # We need the original forget accuracy for H_mean calculation
        original_forget_correct = 0
        original_forget_total = 0
        if full_model is not None:
            with torch.no_grad():
                for data, target in test_forget_loader:
                    data, target = data.to(device), target.to(device)
                    outputs = full_model(data)
                    _, predicted = torch.max(outputs.data, 1)
                    original_forget_total += target.size(0)
                    original_forget_correct += (predicted == target).sum().item()
            original_forget_acc = (
                100.0 * original_forget_correct / original_forget_total
                if original_forget_total > 0
                else 0.0
            )
        else:
            original_forget_acc = 0.0

        h_mean = H_mean(retain_acc, original_forget_acc, forget_acc)
        print(f"H_mean: {h_mean:.4f}")

        """attack"""
        MIA = membership_inference_attack(
            device, model, test_forget_loader, train_forget_loader, seed
        )

    elif mode == "HR":
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)

            overall_total += target.size(0)
            overall_correct += (predicted == target).sum().item()

            # Collect predictions and targets for confusion matrix
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

        for data, target in train_retain_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)

            train_retain_total += target.size(0)
            train_retain_correct += (predicted == target).sum().item()

        for data, target in train_forget_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)

            train_forget_total += target.size(0)
            train_forget_correct += (predicted == target).sum().item()

        overall_acc = 100.0 * overall_correct / overall_total
        retain_acc = (
            100.0 * retain_correct / retain_total
        )  # This will be 0 for HR mode since retain_correct is not set
        forget_acc = (
            100.0 * forget_correct / forget_total
        )  # This will be 0 for HR mode since forget_correct is not set
        train_retain_acc = (
            100.0 * train_retain_correct / train_retain_total
            if train_retain_total > 0
            else 0.0
        )
        train_forget_acc = (
            100.0 * train_forget_correct / train_forget_total
            if train_forget_total > 0
            else 0.0
        )

        """AUS"""
        # Load full model for comparison (original model before unlearning)
        try:
            if num_classes == 100:
                full_model_path = f"outputs/seed{seed}/cifar100_model_best.pth"
                            else:
                full_model_path = f"outputs/seed{seed}/cifar10_model_best.pth"
                
            full_model = load_model(full_model_path, num_classes).to(device)
            full_model.eval()
        except Exception as e:
            logging.warning(f"Could not load full model: {e}")
            full_model = None

        # Try to load gold model if it exists
        gold_model_path = f"outputs/seed{seed}/models/cifar{num_classes}_forget{class_to_check}_gold_model_best.pth"
        if os.path.exists(gold_model_path):
            gold_model = load_model(gold_model_path, num_classes).to(device)
            gold_model.eval()
        else:
            # Use full model as fallback if gold model doesn't exist
            logging.warning(
                f"Gold model not found at {gold_model_path}, using full model as fallback"
            )
            gold_model = full_model

        # Calculate original model performance on full test set
        original_total = 0
        original_correct = 0
        if full_model is not None:
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(device), target.to(device)
                    outputs = full_model(data)
                    _, predicted = torch.max(outputs.data, 1)

                    original_total += target.size(0)
                    original_correct += (predicted == target).sum().item()
                original_acc = (
                    100.0 * original_correct / original_total
                    if original_total > 0
                    else 0.0
                )
        else:
            original_acc = 0.0
        aus = AUS(overall_acc, original_acc, forget_acc, mode)

        # Calculate H_mean for HR mode
        # For HR mode, we use overall_acc as retain_acc and calculate original forget accuracy
        original_forget_correct = 0
        original_forget_total = 0
        if full_model is not None:
            with torch.no_grad():
                for data, target in train_forget_loader:
                    data, target = data.to(device), target.to(device)
                    outputs = full_model(data)
                    _, predicted = torch.max(outputs.data, 1)
                    original_forget_total += target.size(0)
                    original_forget_correct += (predicted == target).sum().item()
            original_forget_acc = (
                100.0 * original_forget_correct / original_forget_total
                if original_forget_total > 0
                else 0.0
            )
        else:
            original_forget_acc = 0.0

        h_mean = H_mean(overall_acc, original_forget_acc, train_forget_acc)
        print(f"H_mean: {h_mean:.4f}")

        """attack"""
        # MIA = membership_inference_attack(device, model, test_loader, train_forget_loader, seed)
        MIA = 0
        """times"""
        # print("AccForget", AccForget)
        # epoch = calculate_rt(device, model, train_loader, test_loader, original_acc)
        epoch = 0
        # compute weight distances between unlearn and gold model
        if gold_model is not None:
            distance = compute_weight_distance(model, gold_model, verbose=True)
            print(f"Weight Distance: {distance:.6f}")
        else:
            distance = 0.0
            print("Weight Distance: 0.0 (gold model not available)")
        AIN = 0
        class_accuracies = [0.0] * num_classes

    # analyze the distribution of the prediction
    # distribution = analyze_prediction_distribution(device, model, test_retain_loader)

    # Create confusion matrix
    cm = confusion_matrix(all_targets, all_preds)

    return (
        overall_acc,
        forget_acc,
        retain_acc,
        train_forget_acc,
        train_retain_acc,
        aus,
        MIA,
        AIN,
        epoch,
        distance,
        h_mean,
        class_accuracies,
        cm,
        runtime,
    )


def main():
    """
    Main execution function

    Flow:
    1. Parse arguments
    2. Set up logging and directories
    3. Load data and model
    4. Perform unlearning based on specified method
    5. Evaluate results
    6. Save model and metrics
    """
    # Parse arguments
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Map method numbers to names
    method_names = {
        0: "gold",
        1: "FT",
        2: "vanilla",
        3: "noise",
        # 4: "kl",
        # 5: "kl1",
        6: "FCS",
        7: "MSG",
        8: "CFW",
        # 9: "FCS_with_noise",
        # 10: "MSG_with_noise",
        # 11: "kl1_with_noise",
        # 12: "no_noise",
        13: "random_label",
        14: "noise_gradient_with_promotion",
        15: "ETF_replace",
        16: "noisy_with_fixed_classifier",
        17: "upper_bound",
        18: "boundary_shrink",
        19: "DELETE",
        20: "boundary_expand",
        21: "approx_data_deletion",
        22: "instancewise_unlearning",
        23: "etf_finetune",
        24: "etf_projection_self_finetune",
    }

    # Create run directory
    run_dir = create_run_dir(args, method_names)

    # Set up logging
    log_file = run_dir / "logs/run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="a"),  # 设置为追加模式
            logging.StreamHandler(),
        ],
    )

    logging.info(f"Starting run in directory: {run_dir}")
    logging.info(f"Arguments: {vars(args)}")

    # Set random seed for all operations
    set_random_seed(args.seed)

    if args.mode == "HR":
        if args.dataset == "cifar10":
            num = 5000
        file_fgt = (
            f"data/forget_id_files/forget_idx_{num}_{args.dataset}_seed_{args.seed}.txt"
        )
        train_loader, test_loader, train_forget_loader, train_retain_loader = get_dsets(
            args.dataset, file_fgt=file_fgt
        )
    # Prepare data with seed
    elif args.mode == "CR":
        (
            train_loader,
            train_forget_loader,
            train_retain_loader,
            test_loader,
            test_forget_loader,
            test_retain_loader,
        ) = get_dataloaders(args.forget_class, args.seed, args.dataset)

    # """
    # Initialize model
    # model = models.SimpleConvNet()
    num_classes = 100 if args.dataset == "cifar100" else 10
    model = load_model(args.model_path, num_classes)
    model.eval()

    if args.eval_only:
        logging.info("\nRunning Evaluation Only:")
        logging.info(f"Model path: {args.model_path}")
        (
            orig_overall_acc,
            orig_forget_acc,
            orig_retain_acc,
            orig_train_forget_acc,
            orig_train_retain_acc,
            orig_AUS,
            orig_MIA,
            orig_AIN,
            orig_epoch,
            orig_distance,
            orig_h_mean,
            orig_class_acc,
            orig_cm,
            orig_runtime,
        ) = evaluate_model(
            seed=args.seed,
            mode=args.mode,
            model=model,
            train_loader=train_loader,
            train_forget_loader=train_forget_loader,
            train_retain_loader=train_retain_loader,
            test_forget_loader=test_forget_loader,
            test_retain_loader=test_retain_loader,
            test_loader=test_loader,
            class_to_check=args.forget_class,
            runtime=0.0,
            num_classes=num_classes,
        )
        logging.info("\nModel Performance:")
        logging.info(f"Overall Accuracy: {orig_overall_acc:.2f}%")
        logging.info(f"Forgotten Class Accuracy: {orig_forget_acc:.2f}%")
        return

    # Generate output paths
    method_name = method_names[args.method]
    model_name = Path(args.model_path).stem

    # Path for unlearned model
    if args.mode == "CR":
        output_filename = f"{model_name}_{method_name}_forget{args.forget_class}.pth"
    elif args.mode == "HR":
        output_filename = f"{model_name}_{method_name}.pth"

    output_path = os.path.join(run_dir, "models", output_filename)

    # Path for verification results
    verify_output = run_dir / "logs" / "verification_results.txt"
    # """
    # Initialize unlearning
    if method_name == "gold":
        model = models.ResNet18()
        model.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        model.fc = torch.nn.Linear(512, num_classes)
        unlearner = UnlearningMethods(model, learning_rate=args.lr)
        # gold model
        unlearner.retrain_learning(
            args.seed,
            args.forget_class,
            train_retain_loader,
            test_forget_loader,
            test_retain_loader,
            args.epochs,
            save_path=output_path,
        )
    elif method_name == "upper_bound":
        # Solution 1: Create a proper 9-class model for training on 9 classes
        # First, we need to relabel the data so that after removing the forgotten class,
        # the remaining classes are mapped to [0, 8] instead of [1, 9]

        # Create relabeled datasets
        class RelabeledDataset(torch.utils.data.Dataset):
            def __init__(self, dataset, forget_class, num_classes):
                self.dataset = dataset
                self.forget_class = forget_class
                self.num_classes = num_classes

                # Create mapping: old_label -> new_label
                # Skip the forgotten class and map remaining classes to 0, 1, 2, ...
                self.label_mapping = {}
                new_label = 0
                for old_label in range(
                    num_classes
                ):  # Dynamic number of classes based on dataset
                    if old_label != forget_class:
                        self.label_mapping[old_label] = new_label
                        new_label += 1

            def __len__(self):
                return len(self.dataset)

            def __getitem__(self, idx):
                data, label = self.dataset[idx]
                if label in self.label_mapping:
                    return data, self.label_mapping[label]
                else:
                    # This shouldn't happen if the dataset is properly filtered
                    raise ValueError(
                        f"Label {label} not in mapping for forget_class {self.forget_class}"
                    )

        # Relabel the retain datasets
        train_retain_dataset_relabeled = RelabeledDataset(
            train_retain_loader.dataset, args.forget_class, num_classes
        )
        test_retain_dataset_relabeled = RelabeledDataset(
            test_retain_loader.dataset, args.forget_class, num_classes
        )

        # Create new data loaders with relabeled data
        train_retain_loader_relabeled = DataLoader(
            train_retain_dataset_relabeled,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=8,
        )
        test_retain_loader_relabeled = DataLoader(
            test_retain_dataset_relabeled,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=8,
        )

        model = models.ResNet18()
        model.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        # Fix: Use num_classes-1 classes instead of num_classes for proper training
        model.fc = torch.nn.Linear(512, num_classes - 1)
        unlearner = UnlearningMethods(model, learning_rate=args.lr)
        # upper_bound model - train on 9 classes with 9-class output
        unlearner.upper_bound_unlearning(
            train_forget_loader,
            train_retain_loader_relabeled,
            test_forget_loader,
            test_retain_loader_relabeled,
            args.epochs,
        )
    else:
        unlearner = UnlearningMethods(model, learning_rate=args.lr)

    # """
    # Initial evaluation
    logging.info("\nBefore Unlearning:")
    logging.info(f"Number of samples in forget set: {len(train_forget_loader.dataset)}")
    if args.mode == "CR":
        if args.method == 17:  # upper_bound method
            # For upper_bound method, we need to use relabeled data for evaluation
            overall_forget_acc, forget_class_acc, forget_pred_dist = unlearner.evaluate(
                test_forget_loader,
                num_classes - 1,  # num_classes-1 classes for upper_bound model
            )
            overall_retain_acc, retain_class_acc, retain_pred_dist = unlearner.evaluate(
                test_retain_loader_relabeled,
                num_classes - 1,  # Use relabeled data with num_classes-1 classes
            )
        else:
            overall_forget_acc, forget_class_acc, forget_pred_dist = unlearner.evaluate(
                test_forget_loader, num_classes
            )
            overall_retain_acc, retain_class_acc, retain_pred_dist = unlearner.evaluate(
                test_retain_loader, num_classes
            )
        logging.info("\nPer-class accuracy:")
        logging.info(f"overall_forget_acc: {overall_forget_acc:.2f}%")
        logging.info(f"overall_retain_acc: {overall_retain_acc:.2f}%")
        logging.info("\nPer-class accuracy:")
        for class_idx, acc in forget_class_acc.items():
            logging.info(f"Class {class_idx}: {acc:.2f}%")
        for class_idx, acc in retain_class_acc.items():
            logging.info(f"Class {class_idx}: {acc:.2f}%")
    elif args.mode == "HR":
        overall_acc, class_acc, pred_dist = unlearner.evaluate(test_loader, num_classes)
        logging.info("\nPer-class accuracy:")
        logging.info(f"overall_acc: {overall_acc:.2f}%")
        logging.info("\nPer-class accuracy:")
        for class_idx, acc in class_acc.items():
            logging.info(f"Class {class_idx}: {acc:.2f}%")

    # Map methods to functions
    methods = {
        0: None,
        1: (unlearner.finetuning_unlearning, 50),
        2: (unlearner.vanilla_unlearning, args.epochs),
        3: (unlearner.noise_gradient_unlearning, args.epochs),
        4: (unlearner.kl_divergence_unlearning, args.steps),
        5: (unlearner.kl_divergence_unlearning1, args.steps),
        6: (unlearner.FCS_unlearning, 1),
        7: (unlearner.MSG_unlearning, args.epochs),
        8: (unlearner.CFW_unlearning, args.epochs),
        9: (unlearner.FCS_with_noise_unlearning, 1),
        10: (unlearner.MSG_with_noise_unlearning, args.epochs),
        11: (unlearner.kl1_with_noise_divergence_unlearning, args.steps),
        12: (unlearner.no_noise_gradient_unlearning, args.epochs),
        13: (unlearner.random_label_unlearning, args.epochs),
        14: (unlearner.noise_gradient_unlearning_with_promotion, args.epochs),
        15: (unlearner.ETF_replace, 1),  # ETF_replace is a single-step method
        16: (
            unlearner.noisy_with_fixed_classifier,
            args.epochs,
        ),  # noisy_with_fixed_classifier uses steps
        17: (unlearner.upper_bound_unlearning, 50),
        18: (
            unlearner.boundary_shrink_unlearning,
            args.epochs,
        ),  # boundary_shrink_unlearning
        19: (
            unlearner.delete_unlearning,
            args.epochs,
        ),  # DELETE unlearning
        20: (
            unlearner.boundary_expand_unlearning,
            args.epochs,
        ),  # boundary_expand_unlearning
        21: (
            unlearner.approx_data_deletion_head,
            1,
        ),  # approx_data_deletion_head (single-step method)
        22: (
            unlearner.instancewise_unlearning,
            1,
        ),  # instancewise_unlearning (Cha et al., AAAI'24)
        23: (
            unlearner.etf_finetune,
            args.epochs,
        ),  # etf_finetune (ETF-based fine-tuning)
        24: (
            unlearner.etf_projection_self_finetune,
            args.epochs,
        ),  # etf_projection_self_finetune (ETF self-projection fine-tuning)
    }

    # Run unlearning with timing
    method_func, num_iterations = methods[args.method]
    logging.info(f"\nUsing {method_name} unlearning...")

    # Start timing
    start_time = time.time()

    if args.method in ["SCAR", "SCAR_self"] and args.surrogate_dataset != "":
        train_surrogate_loader = get_surrogate(args, device, model)
        method_func(
            train_forget_loader,
            train_retain_loader,
            train_surrogate_loader,
            num_iterations,
        )
    elif args.method in [3, 9, 10, 11]:
        method_func(
            train_forget_loader, train_retain_loader, num_iterations, args.noise_scale
        )
    elif args.method == 15:  # ETF_replace
        method_func(train_forget_loader, train_retain_loader, args.forget_class)
    elif args.method == 16:  # noisy_with_fixed_classifier
        method_func(
            train_forget_loader, train_retain_loader, num_iterations, args.noise_scale
        )
    elif args.method == 17:  # upper_bound
        pass
    elif args.method == 18:  # boundary_shrink
        method_func(train_forget_loader, num_classes, epochs=num_iterations)
    elif args.method == 19:  # DELETE
        method_func(train_forget_loader, num_classes, epochs=num_iterations)
    elif args.method == 20:  # boundary_expand
        method_func(train_forget_loader, epochs=num_iterations)
    elif args.method == 21:  # approx_data_deletion_head
        # For Izzo method, use test_retain_loader as hessian_loader (small subset for Hessian estimation)
        method_func(train_forget_loader, test_retain_loader)
    elif args.method == 22:  # instancewise_unlearning
        # For Cha et al. method, use misclassify mode by default
        method_func(train_forget_loader, num_classes, mode="misclassify")
    elif args.method == 23:  # etf_finetune
        # ETF fine-tuning must use ONLY the forget data
        method_func(
            forget_loader=train_forget_loader,
            forget_class=args.forget_class,
            num_epochs=num_iterations,
        )
    elif args.method == 24:  # etf_projection_self_finetune
        # For ETF self-projection fine-tuning method, use retain_loader and forget_class
        method_func(train_retain_loader, args.forget_class, num_iterations)
    else:
        method_func(train_forget_loader, train_retain_loader, num_iterations)

    # End timing
    end_time = time.time()
    unlearning_runtime = end_time - start_time
    logging.info(f"Unlearning completed in {unlearning_runtime:.2f} seconds")

    # Final evaluation and verification
    logging.info("\nAfter Unlearning:")
    if args.mode == "CR":
        if args.method == 17:  # upper_bound method
            # For upper_bound method, we need to use relabeled data for evaluation
            overall_forget_acc, forget_class_acc, forget_pred_dist = unlearner.evaluate(
                test_forget_loader,
                num_classes - 1,  # num_classes-1 classes for upper_bound model
            )
            overall_retain_acc, retain_class_acc, retain_pred_dist = unlearner.evaluate(
                test_retain_loader_relabeled,
                num_classes - 1,  # Use relabeled data with num_classes-1 classes
            )
        else:
            overall_forget_acc, forget_class_acc, forget_pred_dist = unlearner.evaluate(
                test_forget_loader, num_classes
            )
            overall_retain_acc, retain_class_acc, retain_pred_dist = unlearner.evaluate(
                test_retain_loader, num_classes
            )
        logging.info("\nPer-class accuracy:")
        logging.info(f"overall_forget_acc: {overall_forget_acc:.2f}%")
        logging.info(f"overall_retain_acc: {overall_retain_acc:.2f}%")
        logging.info("\nPer-class accuracy:")
        for class_idx, acc in forget_class_acc.items():
            logging.info(f"Class {class_idx}: {acc:.2f}%")
        for class_idx, acc in retain_class_acc.items():
            logging.info(f"Class {class_idx}: {acc:.2f}%")
    elif args.mode == "HR":
        overall_acc, class_acc, pred_dist = unlearner.evaluate(test_loader, num_classes)
        logging.info("\nPer-class accuracy:")
        logging.info(f"overall_acc: {overall_acc:.2f}%")
        logging.info("\nPer-class accuracy:")
        for class_idx, acc in class_acc.items():
            logging.info(f"Class {class_idx}: {acc:.2f}%")

    # Save result
    torch.save(model.state_dict(), output_path)
    logging.info(f"\nSaved unlearned model to {output_path}")

    # Save verification results and create visualizations
    with open(verify_output, "w") as f:
        # Load original model for comparison
        # original_model = models.SimpleConvNet()
        original_model = load_model(args.model_path, num_classes)
        original_model.eval()

        # Evaluate original model
        f.write("\nOriginal Model Performance:\n")
        (
            orig_overall_acc,
            orig_forget_acc,
            orig_retain_acc,
            orig_train_forget_acc,
            orig_train_retain_acc,
            orig_AUS,
            orig_MIA,
            orig_AIN,
            orig_epoch,
            orig_distance,
            orig_h_mean,
            orig_class_acc,
            orig_cm,
            orig_runtime,
        ) = evaluate_model(
            seed=args.seed,
            mode=args.mode,
            model=original_model,
            train_loader=train_loader,
            train_forget_loader=train_forget_loader,
            train_retain_loader=train_retain_loader,
            test_forget_loader=test_forget_loader,
            test_retain_loader=test_retain_loader,
            test_loader=test_loader,
            class_to_check=args.forget_class,
            runtime=0.0,
            num_classes=num_classes,
        )

        f.write(f"Overall Accuracy: {orig_overall_acc:.2f}%\n")
        f.write(f"Test Forget Set Accuracy: {orig_forget_acc:.2f}%\n")
        f.write(f"Test Retain Set Accuracy: {orig_retain_acc:.2f}%\n")
        f.write(f"Train Forget Set Accuracy: {orig_train_forget_acc:.2f}%\n")
        f.write(f"Train Retain Set Accuracy: {orig_train_retain_acc:.2f}%\n")
        f.write(f"AUS: {orig_AUS:.4f}\n")
        f.write(f"MIA: {orig_MIA:.4f}\n")
        f.write(f"AIN: {orig_AIN:.4f}\n")
        f.write(f"H_mean: {orig_h_mean:.4f}\n")
        f.write(f"Runtime: {orig_runtime:.2f} seconds\n")

        # Print to console via logging
        logging.info("\nOriginal Model Performance:")
        logging.info(f"Overall Accuracy: {orig_overall_acc:.2f}%")
        logging.info(f"Test Forget Set Accuracy: {orig_forget_acc:.2f}%")
        logging.info(f"Test Retain Set Accuracy: {orig_retain_acc:.2f}%")
        logging.info(f"Train Forget Set Accuracy: {orig_train_forget_acc:.2f}%")
        logging.info(f"Train Retain Set Accuracy: {orig_train_retain_acc:.2f}%")
        logging.info(f"AUS: {orig_AUS:.4f}")
        logging.info(f"MIA: {orig_MIA:.4f}")
        logging.info(f"AIN: {orig_AIN:.4f}")
        logging.info(f"H_mean: {orig_h_mean:.4f}")
        logging.info(f"Runtime: {orig_runtime:.2f} seconds")

        # Load unlearning model for comparison
        # model = models.SimpleConvNet()
        # model.load_state_dict(torch.load(output_path))

        # Evaluate unlearned model
        f.write("\nUnlearned Model Performance:\n")
        if args.method == 17:  # upper_bound method
            # For upper_bound method, use basic evaluation since we have relabeled data
            overall_forget_acc, forget_class_acc, forget_pred_dist = unlearner.evaluate(
                test_forget_loader,
                num_classes - 1,  # num_classes-1 classes for upper_bound model
            )
            overall_retain_acc, retain_class_acc, retain_pred_dist = unlearner.evaluate(
                test_retain_loader_relabeled,
                num_classes - 1,  # Use relabeled data with num_classes-1 classes
            )

            # Calculate overall accuracy
            unl_overall_acc = (overall_forget_acc + overall_retain_acc) / 2
            unl_forget_acc = overall_forget_acc
            unl_retain_acc = overall_retain_acc
            unl_train_forget_acc = 0.0  # Not calculated for upper_bound
            unl_train_retain_acc = 0.0  # Not calculated for upper_bound
            unl_AUS = 0.0  # Not calculated for upper_bound
            unl_MIA = 0.0  # Not calculated for upper_bound
            unl_AIN = 0.0  # Not calculated for upper_bound
            unl_epoch = 0.0  # Not calculated for upper_bound
            unl_distance = 0.0  # Not calculated for upper_bound
            unl_h_mean = 0.0  # Not calculated for upper_bound
            unl_class_acc = [0.0] * num_classes  # Placeholder
            unl_cm = np.zeros((num_classes, num_classes))  # Placeholder
        else:
            (
                unl_overall_acc,
                unl_forget_acc,
                unl_retain_acc,
                unl_train_forget_acc,
                unl_train_retain_acc,
                unl_AUS,
                unl_MIA,
                unl_AIN,
                unl_epoch,
                unl_distance,
                unl_h_mean,
                unl_class_acc,
                unl_cm,
                unl_runtime,
            ) = evaluate_model(
                seed=args.seed,
                mode=args.mode,
                model=model,
                train_loader=train_loader,
                train_forget_loader=train_forget_loader,
                train_retain_loader=train_retain_loader,
                test_forget_loader=test_forget_loader,
                test_retain_loader=test_retain_loader,
                test_loader=test_loader,
                class_to_check=args.forget_class,
                runtime=unlearning_runtime,
                num_classes=num_classes,
            )
        # evaluate_model(
        # model=model, test_loader=test_loader, class_to_check=args.forget_class)
        f.write(f"Overall Accuracy: {unl_overall_acc:.2f}%\n")
        f.write(f"Test Forget Set Accuracy: {unl_forget_acc:.2f}%\n")
        f.write(f"Test Retain Set Accuracy: {unl_retain_acc:.2f}%\n")
        f.write(f"Train Forget Set Accuracy: {unl_train_forget_acc:.2f}%\n")
        f.write(f"Train Retain Set Accuracy: {unl_train_retain_acc:.2f}%\n")
        f.write(f"AUS: {unl_AUS:.4f}\n")
        f.write(f"MIA: {unl_MIA:.4f}\n")
        f.write(f"AIN: {unl_AIN:.4f}\n")
        f.write(f"H_mean: {unl_h_mean:.4f}\n")
        f.write(f"Unlearning Runtime: {unl_runtime:.2f} seconds\n")

        # Print to console via logging
        logging.info("\nUnlearned Model Performance:")
        logging.info(f"Overall Accuracy: {unl_overall_acc:.2f}%")
        logging.info(f"Test Forget Set Accuracy: {unl_forget_acc:.2f}%")
        logging.info(f"Test Retain Set Accuracy: {unl_retain_acc:.2f}%")
        logging.info(f"Train Forget Set Accuracy: {unl_train_forget_acc:.2f}%")
        logging.info(f"Train Retain Set Accuracy: {unl_train_retain_acc:.2f}%")
        logging.info(f"AUS: {unl_AUS:.4f}")
        logging.info(f"MIA: {unl_MIA:.4f}")
        logging.info(f"AIN: {unl_AIN:.4f}")
        logging.info(f"H_mean: {unl_h_mean:.4f}")
        logging.info(f"Unlearning Runtime: {unl_runtime:.2f} seconds")

        # Create plots directory
        plots_dir = run_dir / "plots"
        plots_dir.mkdir(exist_ok=True)

        # Plot confusion matrices
        plot_confusion_matrix(
            orig_cm,
            f"Confusion Matrix - Original Model (forget_class={args.forget_class})",
            plots_dir / "original_confusion_matrix.png",
        )
        plot_confusion_matrix(
            unl_cm,
            f"Confusion Matrix - Unlearned Model (forget_class={args.forget_class})",
            plots_dir / "unlearned_confusion_matrix.png",
        )

        if args.mode == "CR":
            # Plot accuracy comparison
            plot_accuracy_comparison(
                orig_class_acc,
                unl_class_acc,
                plots_dir / "accuracy_comparison.png",
                args.forget_class,
            )

            # Log accuracy changes
            logging.info("\nAccuracy changes after unlearning:")
            f.write("\nAccuracy changes after unlearning:\n")
            for i in range(num_classes):
                change = unl_class_acc[i] - orig_class_acc[i]
                msg = f"Digit {i}: {change:+.2f}%"
                logging.info(msg)
                f.write(msg + "\n")
        # elif args.mode == 'HR':

    logging.info(f"\nVerification results saved to {verify_output}")
    logging.info(f"Plots saved to {plots_dir}")

    # Copy the script to the run directory for reproducibility
    script_path = Path(__file__).resolve()
    shutil.copy2(script_path, run_dir / "unlearn.py")

    logging.info(f"\nRun completed. All outputs saved to {run_dir}")

    # show_result(args, args.mode, args.dataset)


# """


def show_result(args, mode, dataset):
    """
    Display and save comprehensive results of unlearning experiments

    Args:
        mode: 'CR' or 'HR'
        dataset: Name of dataset used

    Outputs:
    - Tables of metrics for each method
    - Saves results to file
    - Compares different unlearning methods
    """
    seeds = [0]
    methods = {
        0: "vanilla",
        1: "noise",
        2: "kl",
        3: "kl1",
        # 4: "FT",
        5: "FCS",
        6: "MSG",
        7: "CFW",
        15: "ETF_replace",
        16: "noisy_with_fixed_classifier",
    }
    # methods = ['vanilla', 'noise', 'kl', 'kl1']
    # methods = ['FCS', 'FW']
    classes = range(1)
    if mode == "CR":
        metrics = [
            "retain_acc",
            "forget_acc",
            "train_retain_acc",
            "train_forget_acc",
            "MIA",
            "AUS",
            "AIN",
            "epoch",
            "distance",
            "runtime",
        ]  # 需要收集的指标列表
    elif mode == "HR":
        metrics = [
            "overall_acc",
            "retain_acc",
            "forget_acc",
            "train_retain_acc",
            "train_forget_acc",
            "AUS",
            "MIA",
            "epoch",
            "distance",
            "runtime",
        ]  # 需要收集的指标列表

    # 存储结构优化
    # 使用三层嵌套字典结构存储结果：results[method][class_id][metric]
    # 支持收集多个指标（retain、forget、MIA、class_acc）
    results = {
        method: {c: {metric: [] for metric in metrics} for c in classes}
        for method in methods.values()
    }
    # results = defaultdict(lambda: {
    #'retain': defaultdict(list),
    #'forget': defaultdict(list)
    # })
    # 遍历所有组合
    result_output = f"outputs/seed{args.seed}/cifar10_outputs_results.txt"
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(result_output), exist_ok=True)
    for seed in tqdm(seeds, desc="Seed Progress", unit="seed"):
        for method in tqdm(
            methods.values(),
            desc=f"Method Progress (Seed={seed})",
            leave=False,
            unit="method",
        ):
            for class_id in tqdm(
                classes,
                desc=f"Class Progress (Seed={seed}, Method={method})",
                leave=False,
                unit="class",
            ):
                # try:
                model_path = find_model_path(seed, mode, method, class_id)
                # print(model_path)
                if not model_path:
                    print(f"Missing: seed={seed}, {method}, class={class_id}")
                    continue
                model = load_model(model_path, 100 if dataset == "cifar100" else 10)
                model.eval()
                if mode == "HR":
                    if dataset == "cifar10":
                        num = 5000
                    file_fgt = f"../data/forget_id_files/forget_idx_{num}_{dataset}_seed_{seed}.txt"
                    (
                        train_loader,
                        test_loader,
                        train_forget_loader,
                        train_retain_loader,
                    ) = get_dsets(dataset, file_fgt=file_fgt)
                    (
                        overall_acc,
                        forget_acc,
                        retain_acc,
                        train_forget_acc,
                        train_retain_acc,
                        AUS,
                        MIA,
                        _,
                        epoch,
                        distance,
                        h_mean,
                        _,
                        _,
                        runtime,
                    ) = evaluate_model(
                        seed=seed,
                        mode=mode,
                        model=model,
                        train_loader=train_loader,
                        train_forget_loader=train_forget_loader,
                        train_retain_loader=train_retain_loader,
                        test_loader=test_loader,
                        class_to_check=class_id,
                        runtime=0.0,
                        num_classes=100 if dataset == "cifar100" else 10,
                    )
                    results[method][class_id]["overall_acc"].append(overall_acc)
                    results[method][class_id]["retain_acc"].append(retain_acc)
                    results[method][class_id]["forget_acc"].append(forget_acc)
                    results[method][class_id]["train_retain_acc"].append(
                        train_retain_acc
                    )
                    results[method][class_id]["train_forget_acc"].append(
                        train_forget_acc
                    )
                    results[method][class_id]["AUS"].append(AUS)
                    results[method][class_id]["MIA"].append(MIA)
                    results[method][class_id]["epoch"].append(epoch)
                    results[method][class_id]["distance"].append(distance)
                    results[method][class_id]["runtime"].append(runtime)
                # Prepare data with seed
                elif mode == "CR":
                    (
                        train_loader,
                        train_forget_loader,
                        train_retain_loader,
                        test_loader,
                        test_forget_loader,
                        test_retain_loader,
                    ) = get_dataloaders(class_id, seed)
                    (
                        _,
                        forget_acc,
                        retain_acc,
                        train_forget_acc,
                        train_retain_acc,
                        AUS,
                        MIA,
                        AIN,
                        epoch,
                        distance,
                        h_mean,
                        _,
                        _,
                        runtime,
                    ) = evaluate_model(
                        seed=seed,
                        mode=mode,
                        model=model,
                        train_loader=train_loader,
                        train_forget_loader=train_forget_loader,
                        train_retain_loader=train_retain_loader,
                        test_loader=test_loader,
                        test_forget_loader=test_forget_loader,
                        test_retain_loader=test_retain_loader,
                        class_to_check=class_id,
                        runtime=0.0,
                        num_classes=100 if dataset == "cifar100" else 10,
                    )
                    results[method][class_id]["retain_acc"].append(retain_acc)
                    results[method][class_id]["forget_acc"].append(forget_acc)
                    results[method][class_id]["train_retain_acc"].append(
                        train_retain_acc
                    )
                    results[method][class_id]["train_forget_acc"].append(
                        train_forget_acc
                    )
                    results[method][class_id]["AUS"].append(AUS)
                    results[method][class_id]["MIA"].append(MIA)
                    results[method][class_id]["AIN"].append(AIN)
                    results[method][class_id]["epoch"].append(epoch)
                    results[method][class_id]["distance"].append(distance)
                    results[method][class_id]["runtime"].append(runtime)
                    # results[method][class_id]['epoch'].append(distribution)
            # except Exception as e:
            #    print(f"Error ({method}, class{class_id}, seed{seed}): {str(e)}")

    # """
    # 计算平均结果
    avg_results = {
        method: {
            class_id: {
                metric: np.mean(values) if values else 0.0
                for metric, values in metrics_dict.items()
            }
            for class_id, metrics_dict in method_data.items()
        }
        for method, method_data in results.items()
    }

    # 计算差异
    # class_diffs, diff_matrix = calculate_differences(avg_results)
    # 打印结果
    for class_id in classes:
        # 准备表格数据
        table = []
        method_names = list(methods.values())
        metrics_list = metrics
        for method in method_names:
            row = [avg_results[method][class_id][metric] for metric in metrics_list]
            # 计算行平均值（可选）
            # row.append(np.mean(row))
            table.append(row)
        # 构建表头
        headers = ["Method"] + [m.upper() for m in metrics_list]
        header_str = "{:<10} ".format(headers[0]) + " ".join(
            ["{:<8}".format(h) for h in headers[1:]]
        )
        separator = "-" * (10 + 8 * (len(headers) - 1))
        # 打印表格
        print(f"\nClass {class_id} Results:")
        print(header_str)
        print(separator)
        for i, method in enumerate(method_names):
            formatted = ["{:.2f}".format(val) for val in table[i]]
            row_str = "{:<10} ".format(method) + " ".join(
                ["{:<8}".format(v) for v in formatted]
            )
            print(row_str)
        # 写入文件
        if not os.path.exists(result_output):
            with open(result_output, "w") as f:
                f.write("Results\n")
        with open(result_output, "a") as f:
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"\n\n# Class {class_id} Results at {current_time}\n")
            f.write(header_str + "\n")
            f.write(separator + "\n")
            for i, method in enumerate(method_names):
                formatted = ["{:.2f}".format(val) for val in table[i]]
                row_str = "{:<10} ".format(method) + " ".join(
                    ["{:<8}".format(v) for v in formatted]
                )
                f.write(row_str + "\n")

    print(f"Results saved to {result_output}")

    """
    method_names = list(avg_results.keys())
    classes = sorted(avg_results[method_names[0]].keys())  # 假设所有method的class相同

    # 创建二维数组存储结果
    table = []
    for method in method_names:
        row = []
        for cls in classes:
            row.append(avg_results1[method][cls])
        row.append(np.mean(list(avg_results1[method].values())))  # 添加行平均值
        table.append(row)

    # 列名处理
    columns = [f"Forget{cls}" for cls in classes] + ["Average"]
    # 生成表头
    header = "{:<10} ".format("Method") + " ".join(["{:<8}".format(col) for col in columns])
    # 生成分隔线
    separator = "-" * (10 + 9*len(columns))  # 动态计算长度

    # 打印表格
    print(header)
    print(separator)
    for i, method in enumerate(method_names):
        # 转换数值为百分比字符串
        formatted_values = ["{:.2f}%".format(val) for val in table[i]]
        
        # 构建行字符串
        row_str = "{:<10} ".format(method) + " ".join(["{:<8}".format(v) for v in formatted_values])
        print(row_str)

    # 保存到文件
    with open(result_output, "a") as f:  # 改为追加模式
        # 写入时间戳
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"\n\n# Results at {current_time}\n")  # 添加时间标题
        f.write(header + "\n")
        f.write(separator + "\n")
        for i, method in enumerate(method_names):
            formatted_values = ["{:.2f}%".format(val) for val in table[i]]
            row_str = "{:<10} ".format(method) + " ".join(["{:<8}".format(v) for v in formatted_values])
            f.write(row_str + "\n")
        print(f"save the results in the {result_output}")

    
    table = []
    for method in method_names:
        row = []
        for cls in classes:
            row.append(avg_results1[method][cls])
        row.append(np.mean(list(avg_results2[method].values())))  # 添加行平均值
        table.append(row)

    # 列名处理
    columns = [f"Forget{cls}" for cls in classes] + ["Average"]
    # 生成表头
    header = "{:<10} ".format("Method") + " ".join(["{:<8}".format(col) for col in columns])
    # 生成分隔线
    separator = "-" * (10 + 9*len(columns))  # 动态计算长度

    # 打印表格
    print(header)
    print(separator)
    for i, method in enumerate(method_names):
        # 转换数值为百分比字符串
        formatted_values = ["{:.2f}%".format(val) for val in table[i]]
        
        # 构建行字符串
        row_str = "{:<10} ".format(method) + " ".join(["{:<8}".format(v) for v in formatted_values])
        print(row_str)

    # 保存到文件
    with open(result_output, "a") as f:  # 改为追加模式
        # 写入时间戳
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"\n\n# Results at {current_time}\n")  # 添加时间标题
        f.write(header + "\n")
        f.write(separator + "\n")
        for i, method in enumerate(method_names):
            formatted_values = ["{:.2f}%".format(val) for val in table[i]]
            row_str = "{:<10} ".format(method) + " ".join(["{:<8}".format(v) for v in formatted_values])
            f.write(row_str + "\n")
        print(f"save the results in the {result_output}")
"""


if __name__ == "__main__":
    main()
    # show_result(args, 'HR', 'cifar10')
