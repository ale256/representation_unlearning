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
from sklearn.metrics import (
    confusion_matrix,
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)
from sklearn.manifold import TSNE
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
from unlearn import get_dataloaders, get_dsets, evaluate_model
import torchvision
import os
import copy
import glob
import re
import csv


def find_latest_model_path(base_path: str, pattern: str) -> str:
    """
    Find the latest model path matching the pattern.

    Args:
        base_path: Base directory to search in
        pattern: Pattern to match in the path

    Returns:
        str: Path to the latest matching model file
    """
    # Get all matching directories
    matching_dirs = glob.glob(os.path.join(base_path, pattern))

    if not matching_dirs:
        return None

    # Sort by modification time (newest first)
    latest_dir = max(matching_dirs, key=os.path.getmtime)

    return latest_dir


def calculate_cluster_metrics(
    embeddings: np.ndarray, labels: np.ndarray, forget_class: int = None
) -> Dict[str, float]:
    """
    Calculate various cluster divergence metrics.

    Args:
        embeddings: The feature embeddings
        labels: The class labels
        forget_class: Optional class ID to exclude from metrics calculation

    Returns:
        Dictionary containing different cluster metrics
    """
    metrics = {}

    # If forget_class is specified, filter out that class
    if forget_class is not None:
        mask = labels != forget_class
        filtered_embeddings = embeddings[mask]
        filtered_labels = labels[mask]
    else:
        filtered_embeddings = embeddings
        filtered_labels = labels

    # Silhouette score (-1 to 1, higher is better)
    try:
        metrics["silhouette"] = silhouette_score(filtered_embeddings, filtered_labels)
    except Exception as e:
        print(f"Error calculating silhouette score: {e}")
        metrics["silhouette"] = None

    # Calinski-Harabasz index (higher is better)
    try:
        metrics["calinski_harabasz"] = calinski_harabasz_score(
            filtered_embeddings, filtered_labels
        )
    except Exception as e:
        print(f"Error calculating Calinski-Harabasz score: {e}")
        metrics["calinski_harabasz"] = None

    # Davies-Bouldin index (lower is better)
    try:
        metrics["davies_bouldin"] = davies_bouldin_score(
            filtered_embeddings, filtered_labels
        )
    except Exception as e:
        print(f"Error calculating Davies-Bouldin score: {e}")
        metrics["davies_bouldin"] = None

    return metrics


def visualize_embeddings(
    model,
    dataloader,
    method_name,
    output_dir,
    class_id=None,
    use_predicted_labels=False,
    enable_clustering=True,
    num_classes=10,
):
    """
    Visualize class embeddings using t-SNE for a given model and dataloader.

    Args:
        model: The trained model
        dataloader: DataLoader containing the data to visualize
        method_name: Name of the unlearning method
        output_dir: Directory to save the visualization
        class_id: Optional class ID to include in the filename
        use_predicted_labels: Whether to use predicted labels instead of true labels
    """
    model.eval()
    # Move model to the same device as the input data
    device = next(model.parameters()).device
    model = model.to(device)

    embeddings = []
    true_labels = []
    predicted_labels = []

    # Get embeddings and predictions from the model
    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc="Extracting embeddings"):
            inputs = inputs.to(device)
            # Get embeddings from the layer before the final classification layer
            features = model.conv1(inputs)
            features = model.bn1(features)
            features = model.relu(features)
            features = model.layer1(features)
            features = model.layer2(features)
            features = model.layer3(features)
            features = model.layer4(features)
            features = model.avgpool(features)
            features = torch.flatten(features, 1)

            # Get predictions
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            embeddings.append(features.cpu().numpy())
            true_labels.append(targets.numpy())
            predicted_labels.append(preds.cpu().numpy())

    embeddings = np.concatenate(embeddings, axis=0)
    true_labels = np.concatenate(true_labels, axis=0)
    predicted_labels = np.concatenate(predicted_labels, axis=0)

    # Use either true or predicted labels based on the parameter
    labels = predicted_labels if use_predicted_labels else true_labels

    # Calculate cosine similarities with forgetting class
    if class_id is not None and enable_clustering:
        # Normalize features for cosine similarity calculation
        normalized_embeddings = embeddings / np.linalg.norm(
            embeddings, axis=1, keepdims=True
        )

        # Get features for the forgetting class
        forget_features = normalized_embeddings[labels == class_id]
        forget_centroid = np.mean(forget_features, axis=0)
        forget_centroid = forget_centroid / np.linalg.norm(forget_centroid)

        # Calculate similarities for each class
        similarities = {}
        for class_idx in range(num_classes):  # Use detected number of classes
            if class_idx == class_id:
                continue

            # Get features for current class
            class_features = normalized_embeddings[labels == class_idx]
            class_centroid = np.mean(class_features, axis=0)
            class_centroid = class_centroid / np.linalg.norm(class_centroid)

            # Calculate cosine similarity
            similarity = np.dot(forget_centroid, class_centroid)
            similarities[class_idx] = float(similarity)

        # Save similarities to file
        similarity_file = os.path.join(
            output_dir, f"class_similarities_{method_name}_class{class_id}.txt"
        )
        with open(similarity_file, "w") as f:
            f.write(f"Cosine similarities with class {class_id}\n")
            f.write("-" * 40 + "\n")
            for class_idx, similarity in sorted(similarities.items()):
                f.write(f"Class {class_id}: {similarity:.4f}\n")

        # Create similarity matrix visualization
        similarity_matrix = np.zeros(
            (num_classes, num_classes)
        )  # Use detected number of classes
        for class_idx, similarity in similarities.items():
            similarity_matrix[class_id, class_idx] = similarity
            similarity_matrix[class_idx, class_id] = similarity
        np.fill_diagonal(similarity_matrix, 1.0)

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            similarity_matrix,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            xticklabels=range(num_classes),
            yticklabels=range(num_classes),
        )
        plt.title(f"Cosine Similarity Matrix - {method_name} (Class {class_id})")
        plt.xlabel("Class")
        plt.ylabel("Class")
        plt.savefig(
            os.path.join(
                output_dir,
                f"cosine_similarity_matrix_{method_name}_class{class_id}.png",
            ),
            bbox_inches="tight",
            dpi=300,
        )
        plt.close()

    # Calculate cluster metrics for all classes
    all_metrics = (
        calculate_cluster_metrics(embeddings, labels)
        if enable_clustering
        else {"silhouette": None, "calinski_harabasz": None, "davies_bouldin": None}
    )

    # Calculate cluster metrics for remaining classes (if class_id is provided)
    remaining_metrics = None
    if class_id is not None and enable_clustering:
        remaining_metrics = calculate_cluster_metrics(
            embeddings, labels, forget_class=class_id
        )

    # Apply t-SNE only if clustering is enabled
    if enable_clustering:
        tsne = TSNE(n_components=2, random_state=42)
        embeddings_2d = tsne.fit_transform(embeddings)

        # Create visualization
        plt.figure(figsize=(10, 8))

        # Create a fixed colormap and normalization
        unique_labels = np.unique(np.concatenate([true_labels, predicted_labels]))
        norm = plt.Normalize(vmin=min(unique_labels), vmax=max(unique_labels))
        cmap = plt.colormaps["tab10"].resampled(len(unique_labels))

        # Create scatter plot with fixed colors
        scatter = plt.scatter(
            embeddings_2d[:, 0],
            embeddings_2d[:, 1],
            c=labels,
            cmap=cmap,
            norm=norm,
            alpha=0.6,
        )

        # Add colorbar with fixed ticks
        cbar = plt.colorbar(scatter, ticks=unique_labels)
        cbar.set_label("Class Label")

        # Add metrics to title
        label_type = "Predicted" if use_predicted_labels else "True"
        title = f"t-SNE visualization - {method_name} ({label_type} Labels)\n"
        title += f'All Classes - Silhouette: {all_metrics["silhouette"] if all_metrics["silhouette"] is not None else "N/A"} | '
        title += f'CH: {all_metrics["calinski_harabasz"] if all_metrics["calinski_harabasz"] is not None else "N/A"} | '
        title += f'DB: {all_metrics["davies_bouldin"] if all_metrics["davies_bouldin"] is not None else "N/A"}'

        if remaining_metrics is not None:
            title += f'\nRemaining Classes - Silhouette: {remaining_metrics["silhouette"] if remaining_metrics["silhouette"] is not None else "N/A"} | '
            title += f'CH: {remaining_metrics["calinski_harabasz"] if remaining_metrics["calinski_harabasz"] is not None else "N/A"} | '
            title += f'DB: {remaining_metrics["davies_bouldin"] if remaining_metrics["davies_bouldin"] is not None else "N/A"}'

        plt.title(title)

        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Save the plot
        filename = f"tsne_{method_name}"
        if class_id is not None:
            filename += f"_class{class_id}"
        filename += f"_{'predicted' if use_predicted_labels else 'true'}_labels.png"

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, filename))
        plt.close()

    # Save metrics to a separate file only if clustering is enabled
    if enable_clustering:
        metrics_filename = f"cluster_metrics_{method_name}"
        if class_id is not None:
            metrics_filename += f"_class{class_id}"
        metrics_filename += (
            f"_{'predicted' if use_predicted_labels else 'true'}_labels.txt"
        )

        with open(os.path.join(output_dir, metrics_filename), "w") as f:
            f.write(
                f"Cluster Divergence Metrics for {method_name} ({label_type} Labels)\n"
            )
            f.write(f"Class ID: {class_id}\n\n")

            f.write("All Classes Metrics:\n")
            f.write(
                f"Silhouette Score: {all_metrics['silhouette'] if all_metrics['silhouette'] is not None else 'N/A'}\n"
            )
            f.write(
                f"Calinski-Harabasz Index: {all_metrics['calinski_harabasz'] if all_metrics['calinski_harabasz'] is not None else 'N/A'}\n"
            )
            f.write(
                f"Davies-Bouldin Index: {all_metrics['davies_bouldin'] if all_metrics['davies_bouldin'] is not None else 'N/A'}\n\n"
            )

            if remaining_metrics is not None:
                f.write("Remaining Classes Metrics (excluding forget class):\n")
                f.write(
                    f"Silhouette Score: {remaining_metrics['silhouette'] if remaining_metrics['silhouette'] is not None else 'N/A'}\n"
                )
                f.write(
                    f"Calinski-Harabasz Index: {remaining_metrics['calinski_harabasz'] if remaining_metrics['calinski_harabasz'] is not None else 'N/A'}\n"
                )
                f.write(
                    f"Davies-Bouldin Index: {remaining_metrics['davies_bouldin'] if remaining_metrics['davies_bouldin'] is not None else 'N/A'}\n"
                )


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
    print(f"\nStarting evaluation for mode: {mode}, dataset: {dataset}")

    seeds = [0]
    methods = {
        # 0: "gold",
        # 1: "FT",
        # # 2: "vanilla",
        3: "noise",
        # 4: "kl",
        # 5: "kl1",
        # 6: "FCS",
        # 7: "MSG",
        # 8: "CFW",
        # 9: "FCS_with_noise",
        # 10: "MSG_with_noise",
        # 11: "kl1_with_noise",
        12: "no_noise",
    }

    classes = range(1)

    # Create directory for t-SNE visualizations only if clustering is enabled
    tsne_output_dir = os.path.join("outputs", "tsne_visualizations")
    if not args.no_clustering:
        os.makedirs(tsne_output_dir, exist_ok=True)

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
            "h_mean",
            "runtime",
        ]
        print("Class Removal (CR) mode - evaluating metrics:", ", ".join(metrics))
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
            "h_mean",
            "runtime",
        ]
        print("Hard Removal (HR) mode - evaluating metrics:", ", ".join(metrics))

    # Initialize results storage
    print("\nInitializing results storage structure...")
    results = {
        method: {c: {metric: [] for metric in metrics} for c in classes}
        for method in methods.values()
    }

    # Process each combination
    print("\nStarting evaluation process...")
    for seed in tqdm(seeds, desc="Seed Progress", unit="seed"):
        result_output = f"outputs/seed{seed}/{dataset}_outputs_results.txt"
        print(f"\nProcessing seed {seed}")

        for method in tqdm(
            methods.values(),
            desc=f"Method Progress (Seed={seed})",
            leave=False,
            unit="method",
        ):
            print(f"\nEvaluating method: {method}")

            for class_id in tqdm(
                classes,
                desc=f"Class Progress (Seed={seed}, Method={method})",
                leave=False,
                unit="class",
            ):
                try:
                    print(f"\nProcessing class {class_id}...")
                    exp_folder_suffix = f"_{method}_{dataset}_forget{class_id}"
                    base_path = f"outputs/seed{seed}"
                    pattern = f"*[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]{exp_folder_suffix}"

                    # Find the latest matching directory
                    latest_dir = find_latest_model_path(base_path, pattern)
                    if not latest_dir:
                        print(f"Missing: seed={seed}, {method}, class={class_id}")
                        continue

                    model_path = os.path.join(
                        latest_dir,
                        "models",
                        f"{dataset}_model_best_{method}_forget{class_id}.pth",
                    )
                    if method == "gold":
                        raise NotImplementedError("Gold model is not implemented")
                        model_path = f"outputs/seed{seed}/models/{dataset}_forget{class_id}_gold_model_best.pth"
                    print(f"Loading model from: {model_path}")

                    if not os.path.exists(model_path):
                        print(f"Model file not found: {model_path}")
                        continue

                    num_classes = 100 if dataset == "cifar100" else 10
                    model = load_model(model_path, num_classes)

                    if mode == "HR":
                        print("HR mode evaluation...")
                        if dataset == "cifar10":
                            num = 5000
                        file_fgt = f"../data/forget_id_files/forget_idx_{num}_{dataset}_seed_{seed}.txt"
                        (
                            train_loader,
                            test_loader,
                            train_forget_loader,
                            train_retain_loader,
                        ) = get_dsets(dataset, file_fgt=file_fgt)

                        if args.tsne and not args.no_clustering:
                            visualize_embeddings(
                                model,
                                test_loader,
                                method,
                                tsne_output_dir,
                                class_id,
                                enable_clustering=True,
                                num_classes=(
                                    100 if dataset == "cifar100" else 10
                                ),  # Dataset-aware
                            )

                        print("Evaluating model...")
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
                        results[method][class_id]["h_mean"].append(h_mean)
                        results[method][class_id]["runtime"].append(runtime)
                        print(
                            f"HR evaluation complete - Overall Acc: {overall_acc:.2f}, Forget Acc: {forget_acc:.2f}, Retain Acc: {retain_acc:.2f}"
                        )

                    elif mode == "CR":
                        print("CR mode evaluation...")
                        (
                            train_loader,
                            train_forget_loader,
                            train_retain_loader,
                            test_loader,
                            test_forget_loader,
                            test_retain_loader,
                        ) = get_dataloaders(class_id, seed, dataset)

                        if args.tsne and not args.no_clustering:
                            visualize_embeddings(
                                model,
                                test_loader,
                                method,
                                tsne_output_dir,
                                class_id,
                                enable_clustering=True,
                                num_classes=(
                                    100 if dataset == "cifar100" else 10
                                ),  # Dataset-aware
                            )

                        print("Evaluating model...")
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
                        print("======MIA======", MIA)
                        print("======AIN======", AIN)
                        print("======distance======", distance)
                        print("======AUS======", AUS)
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
                        results[method][class_id]["h_mean"].append(h_mean)
                        results[method][class_id]["runtime"].append(runtime)
                        print(
                            f"CR evaluation complete - Forget Acc: {forget_acc:.2f}, Retain Acc: {retain_acc:.2f}, AIN: {AIN:.2f}"
                        )

                except Exception as e:
                    print(f"Error ({method}, class{class_id}, seed{seed}): {str(e)}")

    print("\nCalculating average results...")
    # Calculate average results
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

    print("\nGenerating results tables...")
    # Print results
    for class_id in classes:
        print(f"\nGenerating table for class {class_id}...")
        # Prepare table data
        table = []
        method_names = list(methods.values())
        metrics_list = metrics
        for method in method_names:
            row = [avg_results[method][class_id][metric] for metric in metrics_list]
            table.append(row)

        # Build headers
        headers = ["Method"] + [m.upper() for m in metrics_list]
        header_str = "{:<10} ".format(headers[0]) + " ".join(
            ["{:<8}".format(h) for h in headers[1:]]
        )
        separator = "-" * (10 + 8 * (len(headers) - 1))

        # Print table
        print(f"\nClass {class_id} Results:")
        print(header_str)
        print(separator)
        for i, method in enumerate(method_names):
            formatted = ["{:.2f}".format(val) for val in table[i]]
            row_str = "{:<10} ".format(method) + " ".join(
                ["{:<8}".format(v) for v in formatted]
            )
            print(row_str)

        # Write to file
        print(f"\nSaving results to {result_output}...")
        if not os.path.exists(result_output):
            with open(result_output, "w") as f:
                f.write("Results\n")
        with open(result_output, "a") as f:
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"\n\n# Class {class_id} Results at {current_time}\n")
            f.write("=" * 80 + "\n")
            f.write(f"Mode: {mode}\n")
            f.write(f"Dataset: {dataset}\n")
            f.write(f"Evaluation Time: {current_time}\n")
            f.write("=" * 80 + "\n\n")

            # Save the formatted table
            f.write("RESULTS TABLE:\n")
            f.write("-" * 40 + "\n")
            f.write(header_str + "\n")
            f.write(separator + "\n")
            for i, method in enumerate(method_names):
                formatted = ["{:.2f}".format(val) for val in table[i]]
                row_str = "{:<10} ".format(method) + " ".join(
                    ["{:<8}".format(v) for v in formatted]
                )
                f.write(row_str + "\n")

            # Save detailed metrics for each method
            f.write(f"\n\nDETAILED METRICS:\n")
            f.write("=" * 80 + "\n")
            for method in method_names:
                f.write(f"\n{method.upper()}:\n")
                f.write("-" * 20 + "\n")
                for metric in metrics_list:
                    value = avg_results[method][class_id][metric]
                    f.write(f"  {metric.upper()}: {value:.4f}\n")

            f.write("\n" + "=" * 80 + "\n")

    # Also save results to CSV format
    csv_output = f"outputs/seed{seed}/{dataset}_outputs_results.csv"
    print(f"\nSaving CSV results to {csv_output}...")

    with open(csv_output, "w", newline="") as csvfile:
        csv_writer = csv.writer(csvfile, quoting=csv.QUOTE_MINIMAL)

        # Write header
        csv_writer.writerow(
            ["Method", "Class_ID", "Mode", "Dataset"]
            + [m.upper() for m in metrics_list]
        )

        # Write data rows for each method
        for method in method_names:
            # Ensure numeric values are properly formatted
            numeric_values = []
            for metric in metrics_list:
                value = avg_results[method][class_id][metric]
                # Convert to float and round to avoid very long decimal places
                if isinstance(value, (int, float)):
                    numeric_values.append(round(float(value), 6))
                else:
                    numeric_values.append(value)

            csv_writer.writerow([method, class_id, mode, dataset] + numeric_values)

    print(f"CSV results saved to {csv_output}")
    print(f"\nResults saved to {result_output}")
    print("\nEvaluation complete!")


def show_results_from_folder(folder_path: str, mode: str, dataset: str, seed: int = 0):
    """
    Display and save comprehensive results of unlearning experiments from a specific folder

    Args:
        folder_path: Path to the folder containing model results
        mode: 'CR' or 'HR'
        dataset: Name of dataset used

    Outputs:
    - Tables of metrics for each method found in the folder
    - Saves results to file
    - Compares different unlearning methods
    """
    print(
        f"\nStarting evaluation for folder: {folder_path}, mode: {mode}, dataset: {dataset}"
    )

    # Get all model directories in the folder
    model_dirs = [
        d
        for d in os.listdir(folder_path)
        if os.path.isdir(os.path.join(folder_path, d))
    ]

    # Extract unique methods from directory names
    methods = {}
    for i, dir_name in enumerate(model_dirs):
        # Extract method name from directory name (assuming format contains method name)
        method_match = re.search(r"_(.*?)_cifar", dir_name)
        if method_match:
            method_name = method_match.group(1)
            methods[i] = method_name

    if not methods:
        print("No valid model directories found!")
        return

    classes = range(1)  # Assuming single class evaluation

    # Create directory for t-SNE visualizations only if clustering is enabled
    tsne_output_dir = os.path.join(folder_path, "tsne_visualizations")
    if not args.no_clustering:
        os.makedirs(tsne_output_dir, exist_ok=True)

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
            "h_mean",
            "runtime",
        ]
        print("Class Removal (CR) mode - evaluating metrics:", ", ".join(metrics))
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
            "h_mean",
            "runtime",
        ]
        print("Hard Removal (HR) mode - evaluating metrics:", ", ".join(metrics))

    # Initialize results storage
    print("\nInitializing results storage structure...")
    results = {
        method: {c: {metric: [] for metric in metrics} for c in classes}
        for method in methods.values()
    }

    # Process each model directory
    print("\nStarting evaluation process...")
    for dir_name in tqdm(model_dirs, desc="Directory Progress", unit="dir"):
        try:
            # Extract method and class from directory name
            method_match = re.search(r"_(.*?)_cifar", dir_name)
            class_match = re.search(r"forget(\d+)", dir_name)

            if not method_match or not class_match:
                continue

            method = method_match.group(1)
            class_id = int(class_match.group(1))

            if method not in methods.values():
                continue

            print(f"\nProcessing {method} for class {class_id}...")

            path_name = "_".join(method.split("_")[1:])
            model_path = os.path.join(
                folder_path,
                dir_name,
                "models",
                f"{dataset}_model_best_{path_name}_forget{class_id}.pth",
            )
            if not os.path.exists(model_path):
                print(f"Model file not found: {model_path}")
                continue

            num_classes = 100 if dataset == "cifar100" else 10
            model = load_model(model_path, num_classes)

            if mode == "HR":
                print("HR mode evaluation...")
                if dataset == "cifar10":
                    num = 5000
                file_fgt = (
                    f"../data/forget_id_files/forget_idx_{num}_{dataset}_seed_0.txt"
                )
                (
                    train_loader,
                    test_loader,
                    train_forget_loader,
                    train_retain_loader,
                ) = get_dsets(dataset, file_fgt=file_fgt)

                if args.tsne and not args.no_clustering:
                    visualize_embeddings(
                        model,
                        test_loader,
                        method,
                        tsne_output_dir,
                        class_id,
                        enable_clustering=True,
                        num_classes=(
                            100 if dataset == "cifar100" else 10
                        ),  # Dataset-aware
                    )

                print("Evaluating model...")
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
                results[method][class_id]["train_retain_acc"].append(train_retain_acc)
                results[method][class_id]["train_forget_acc"].append(train_forget_acc)
                results[method][class_id]["AUS"].append(AUS)
                results[method][class_id]["MIA"].append(MIA)
                results[method][class_id]["epoch"].append(epoch)
                results[method][class_id]["distance"].append(distance)
                results[method][class_id]["h_mean"].append(h_mean)
                results[method][class_id]["runtime"].append(runtime)

            elif mode == "CR":
                print("CR mode evaluation...")
                (
                    train_loader,
                    train_forget_loader,
                    train_retain_loader,
                    test_loader,
                    test_forget_loader,
                    test_retain_loader,
                ) = get_dataloaders(class_id, 0, dataset)

                if args.tsne and not args.no_clustering:
                    visualize_embeddings(
                        model,
                        test_loader,
                        method,
                        tsne_output_dir,
                        class_id,
                        enable_clustering=True,
                        num_classes=(
                            100 if dataset == "cifar100" else 10
                        ),  # Dataset-aware
                    )

                print("Evaluating model...")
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
                results[method][class_id]["train_retain_acc"].append(train_retain_acc)
                results[method][class_id]["train_forget_acc"].append(train_forget_acc)
                results[method][class_id]["AUS"].append(AUS)
                results[method][class_id]["MIA"].append(MIA)
                results[method][class_id]["AIN"].append(AIN)
                results[method][class_id]["epoch"].append(epoch)
                results[method][class_id]["distance"].append(distance)
                results[method][class_id]["h_mean"].append(h_mean)
                results[method][class_id]["runtime"].append(runtime)

        except Exception as e:
            print(f"Error processing directory {dir_name}: {str(e)}")
            continue

    # Calculate and display results
    print("\nCalculating average results...")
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

    # Generate output file path
    result_output = os.path.join(folder_path, "folder_results.txt")

    print("\nGenerating results tables...")
    # Print results for each class
    for class_id in classes:
        print(f"\nGenerating table for class {class_id}...")
        # Prepare table data
        table = []
        method_names = list(methods.values())
        metrics_list = metrics

        # Sort method names by timestamp in directory names
        def get_timestamp(method):
            # Find the directory that contains this method
            for dir_name in model_dirs:
                if method in dir_name:
                    # Extract timestamp from directory name (format: YYYYMMDD_HHMMSS)
                    timestamp = dir_name.split("_")[0] + "_" + dir_name.split("_")[1]
                    return timestamp
            return "00000000_000000"  # Default if not found

        method_names.sort(key=get_timestamp)

        for method in method_names:
            row = [avg_results[method][class_id][metric] for metric in metrics_list]
            table.append(row)

        # Build headers
        headers = ["Method"] + [m.upper() for m in metrics_list]
        header_str = "{:<10} ".format(headers[0]) + " ".join(
            ["{:<8}".format(h) for h in headers[1:]]
        )
        separator = "-" * (10 + 8 * (len(headers) - 1))

        # Print table
        print(f"\nClass {class_id} Results:")
        print(header_str)
        print(separator)
        for i, method in enumerate(method_names):
            formatted = ["{:.2f}".format(val) for val in table[i]]
            row_str = "{:<10} ".format(method) + " ".join(
                ["{:<8}".format(v) for v in formatted]
            )
            print(row_str)

        # Write to file
        print(f"\nSaving results to {result_output}...")
        if not os.path.exists(result_output):
            with open(result_output, "w") as f:
                f.write("Results\n")
        with open(result_output, "a") as f:
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"\n\n# Class {class_id} Results at {current_time}\n")
            f.write("=" * 80 + "\n")
            f.write(f"Mode: {mode}\n")
            f.write(f"Dataset: {dataset}\n")
            f.write(f"Evaluation Time: {current_time}\n")
            f.write("=" * 80 + "\n\n")

            # Save the formatted table
            f.write("RESULTS TABLE:\n")
            f.write("-" * 40 + "\n")
            f.write(header_str + "\n")
            f.write(separator + "\n")
            for i, method in enumerate(method_names):
                formatted = ["{:.2f}".format(val) for val in table[i]]
                row_str = "{:<10} ".format(method) + " ".join(
                    ["{:<8}".format(v) for v in formatted]
                )
                f.write(row_str + "\n")

            # Save detailed metrics for each method
            f.write(f"\n\nDETAILED METRICS:\n")
            f.write("=" * 80 + "\n")
            for method in method_names:
                f.write(f"\n{method.upper()}:\n")
                f.write("-" * 20 + "\n")
                for metric in metrics_list:
                    value = avg_results[method][class_id][metric]
                    f.write(f"  {metric.upper()}: {value:.4f}\n")

            f.write("\n" + "=" * 80 + "\n")

    print(f"\nResults saved to {result_output}")
    print("\nEvaluation complete!")


def show_results_from_model(model_path: str, mode: str, dataset: str, seed: int = None):
    """
    Display and save comprehensive results of unlearning experiments from a specific model file

    Args:
        model_path: Path to the model file to evaluate
        mode: 'CR' or 'HR'
        dataset: Name of dataset used

    Outputs:
    - Tables of metrics for the model
    - Saves results to file
    """
    print(
        f"\nStarting evaluation for model: {model_path}, mode: {mode}, dataset: {dataset}"
    )

    # Extract method and class from model path
    # Support both cifar10 and cifar100 filenames; extract method between 'model_best_' and '_forget'
    method_match = re.search(r"_model_best_(.*?)_forget", model_path)
    class_match = re.search(r"forget(\d+)", model_path)

    if not class_match:
        class_match = "all"
        class_id = 0
        method_match = "all"
    else:
        class_id = int(class_match.group(1))

    if not method_match:
        # Fallback: try to extract method from parent directory name like '.../TIMESTAMP_METHOD_DATASET_forgetX/...'
        parent_dir = os.path.basename(os.path.dirname(os.path.dirname(model_path)))
        m = re.search(r"_([A-Za-z0-9_]+)_(cifar10|cifar100)_forget", parent_dir)
        if m:
            method = m.group(1)
        else:
            method = "unknown"
    elif method_match == "all":
        method = "all"
    else:
        method = method_match.group(1)

    # Extract seed from model path if not provided
    if seed is None:
        seed_match = re.search(r"seed(\d+)", model_path)
        if seed_match:
            seed = int(seed_match.group(1))
        else:
            seed = 0  # Default fallback
            print(
                f"Warning: Could not extract seed from model path, using default seed={seed}"
            )

    print(f"\nProcessing {method} for class {class_id}...")

    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        return

    print(f"Model path: {model_path}")
    print(f"Mode: {mode}")
    print(f"Dataset: {dataset}")

    # Automatically detect number of classes from the model file
    try:
        checkpoint = torch.load(model_path, weights_only=True, map_location="cpu")
        # Check if the model has an fc layer and get its output size
        if "fc.weight" in checkpoint:
            num_classes = checkpoint["fc.weight"].shape[0]
            print(f"Detected {num_classes} classes from model checkpoint")
        elif "fc.bias" in checkpoint:
            num_classes = checkpoint["fc.bias"].shape[0]
            print(f"Detected {num_classes} classes from model checkpoint")
        else:
            print("Could not detect number of classes, using default (10)")
            num_classes = 10
    except Exception as e:
        print(f"Error reading model checkpoint: {e}")
        print("Using default number of classes (10)")
        num_classes = 10

    model = load_model(model_path, num_classes=num_classes)

    # Ensure model is on CPU for evaluation to avoid CUDA issues
    device = torch.device("cpu")
    model = model.to(device)
    print(f"Model loaded with {num_classes} classes and moved to {device}")

    # Create directory for t-SNE visualizations only if clustering is enabled
    output_dir = os.path.dirname(model_path)
    tsne_output_dir = os.path.join(output_dir, "tsne_visualizations")
    if not args.no_clustering:
        os.makedirs(tsne_output_dir, exist_ok=True)

    # Check if we need to handle label remapping for subset models
    # If the model has fewer classes than expected, we need to remap labels
    expected_classes = 10 if dataset == "cifar10" else 100
    if num_classes < expected_classes:
        print(
            f"Info: Model has {num_classes} classes but dataset has {expected_classes} classes"
        )
        print("This suggests the model was trained on a subset of classes")
        print(
            "Labels will be automatically remapped to valid classes (preserving all data)"
        )

        # Determine which classes are included in the model
        # For now, assume classes are 0 to num_classes-1, but this could be made more flexible
        included_classes = list(range(num_classes))
        print(f"Model includes classes: {included_classes}")
        print(f"Class 9 samples will be mapped to class 0 to preserve data")

        # Create a label remapping function
        def remap_labels(labels):
            """Remap labels to be within the valid range for the model"""
            # Create a mapping from original labels to new labels
            # Map class 9 to class 8 (or another valid class) instead of filtering out
            remapped = []
            mapped_count = 0
            for label in labels:
                if label < num_classes:
                    # Label is already valid
                    remapped.append(label)
                else:
                    # Map invalid labels to a valid class (e.g., class 0)
                    # This preserves the data instead of losing it
                    remapped.append(0)  # Map to class 0
                    mapped_count += 1

            if mapped_count > 0:
                print(
                    f"Info: Mapped {mapped_count} samples from invalid classes to class 0"
                )

            return torch.tensor(remapped)

    else:
        # No remapping needed
        def remap_labels(labels):
            return labels

        # Create a custom dataloader wrapper that remaps labels

    class LabelRemappingDataLoader:
        def __init__(self, original_loader, remap_func):
            self.original_loader = original_loader
            self.remap_func = remap_func

            # Copy important attributes from the original loader
            if hasattr(original_loader, "dataset"):
                self.dataset = original_loader.dataset
            if hasattr(original_loader, "batch_size"):
                self.batch_size = original_loader.batch_size
            if hasattr(original_loader, "num_workers"):
                self.num_workers = original_loader.num_workers
            if hasattr(original_loader, "pin_memory"):
                self.pin_memory = original_loader.pin_memory
            if hasattr(original_loader, "drop_last"):
                self.drop_last = original_loader.drop_last

        def __iter__(self):
            for batch in self.original_loader:
                if len(batch) == 2:
                    inputs, labels = batch
                    remapped_labels = self.remap_func(labels)
                    # No need to filter since we map all labels to valid ones
                    yield inputs, remapped_labels
                else:
                    yield batch

        def __len__(self):
            return len(self.original_loader)

        # Function to analyze label distribution in a dataloader

    def analyze_labels(loader, name):
        """Analyze the label distribution in a dataloader"""
        label_counts = {}
        total_samples = 0
        for batch in loader:
            if len(batch) == 2:
                inputs, labels = batch
                for label in labels:
                    label_counts[label.item()] = label_counts.get(label.item(), 0) + 1
                    total_samples += 1
                if total_samples > 1000:  # Limit analysis to first 1000 samples
                    break

        print(f"\nLabel distribution in {name}:")
        for label in sorted(label_counts.keys()):
            print(f"  Class {label}: {label_counts[label]} samples")
        print(f"  Total samples analyzed: {total_samples}")
        return label_counts

    # Custom evaluation function for models with different class counts
    def custom_evaluate_model(
        model, test_loader, train_loader, num_classes, model_path=None
    ):
        """Custom evaluation that works with variable class counts"""
        model.eval()
        device = next(model.parameters()).device

        # Calculate accuracy
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        test_acc = 100 * correct / total if total > 0 else 0.0

        # Calculate training accuracy
        correct_train = 0
        total_train = 0
        with torch.no_grad():
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total_train += labels.size(0)
                correct_train += (predicted == labels).sum().item()

        train_acc = 100 * correct_train / total_train if total_train > 0 else 0.0

        print(f"Test Accuracy: {test_acc:.2f}%")
        print(f"Train Accuracy: {train_acc:.2f}%")

        # Calculate weight distance if model_path is provided
        distance = 0.0
        if model_path:
            try:
                # Extract seed from model path
                seed_match = re.search(r"seed(\d+)", model_path)
                if seed_match:
                    seed = int(seed_match.group(1))
                    # Try to load the original model for comparison
                    original_model_path = (
                        f"outputs/seed{seed}_cifar100/cifar100_model_best.pth"
                    )

                    if os.path.exists(original_model_path):
                        print(
                            f"Calculating weight distance against original model: {original_model_path}"
                        )
                        original_model = load_model(
                            original_model_path, num_classes=100
                        ).to(device)
                        original_model.eval()
                        distance = compute_weight_distance(
                            model, original_model, verbose=True
                        )
                        print(f"Weight distance: {distance:.6f}")
                    else:
                        print(
                            f"Original model not found at {original_model_path}, using distance=0.0"
                        )
                else:
                    print("Could not extract seed from model path, using distance=0.0")
            except Exception as e:
                print(f"Error calculating weight distance: {e}, using distance=0.0")
                distance = 0.0

        # Return values with proper weight distance calculation
        return (
            test_acc,  # overall_acc
            test_acc,  # forget_acc (using test_acc as approximation)
            test_acc,  # retain_acc (using test_acc as approximation)
            train_acc,  # train_forget_acc (using train_acc as approximation)
            train_acc,  # train_retain_acc (using train_acc as approximation)
            0.0,  # AUS
            0.0,  # MIA
            0.0,  # AIN (for CR mode)
            0,  # epoch
            distance,  # distance - now properly calculated
            0.0,  # runtime
            0.0,  # Additional dummy value for compatibility
            0.0,  # Additional dummy value for compatibility
        )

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
            "h_mean",
            "runtime",
        ]
        print("Class Removal (CR) mode - evaluating metrics:", ", ".join(metrics))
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
            "h_mean",
            "runtime",
        ]
        print("Hard Removal (HR) mode - evaluating metrics:", ", ".join(metrics))

    # Initialize results storage
    results = {method: {class_id: {metric: [] for metric in metrics}}}

    try:
        if mode == "HR":
            print("HR mode evaluation...")
            if dataset == "cifar10":
                num = 5000
            file_fgt = f"../data/forget_id_files/forget_idx_{num}_{dataset}_seed_0.txt"
            train_loader, test_loader, train_forget_loader, train_retain_loader = (
                get_dsets(dataset, file_fgt=file_fgt)
            )

            # Apply label remapping if needed
            if num_classes < expected_classes:
                print("Applying label remapping to dataloaders...")

                # Analyze original labels
                print("\nAnalyzing original label distributions...")
                analyze_labels(test_loader, "test_loader (original)")

                # Apply remapping
                train_loader = LabelRemappingDataLoader(train_loader, remap_labels)
                test_loader = LabelRemappingDataLoader(test_loader, remap_labels)
                train_forget_loader = LabelRemappingDataLoader(
                    train_forget_loader, remap_labels
                )
                train_retain_loader = LabelRemappingDataLoader(
                    train_retain_loader, remap_labels
                )

                print(
                    "\nLabel remapping applied. All samples now have valid labels (class 9 mapped to class 0)."
                )

            if args.tsne and not args.no_clustering:
                visualize_embeddings(
                    model,
                    test_loader,
                    method,
                    tsne_output_dir,
                    class_id,
                    use_predicted_labels=False,
                    enable_clustering=True,
                    num_classes=num_classes,
                )
                visualize_embeddings(
                    model,
                    test_loader,
                    method,
                    tsne_output_dir,
                    class_id,
                    use_predicted_labels=True,
                    enable_clustering=True,
                    num_classes=num_classes,
                )

            print("Evaluating model...")
            try:
                if num_classes < expected_classes:
                    print("Using custom evaluation for class mismatch...")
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
                        _,
                        _,
                        runtime,
                    ) = custom_evaluate_model(
                        model, test_loader, train_loader, num_classes, model_path
                    )
                else:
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
                        num_classes=num_classes,
                    )

                results[method][class_id]["overall_acc"].append(overall_acc)
                results[method][class_id]["retain_acc"].append(retain_acc)
                results[method][class_id]["forget_acc"].append(forget_acc)
                results[method][class_id]["train_retain_acc"].append(train_retain_acc)
                results[method][class_id]["train_forget_acc"].append(train_forget_acc)
                results[method][class_id]["AUS"].append(AUS)
                results[method][class_id]["MIA"].append(MIA)
                results[method][class_id]["epoch"].append(epoch)
                results[method][class_id]["distance"].append(distance)
                results[method][class_id]["h_mean"].append(h_mean)
                results[method][class_id]["runtime"].append(runtime)

            except Exception as e:
                print(f"Error during HR evaluation: {str(e)}")
                print("This might be due to label mismatch or other issues")
                print("Trying to continue with default values...")
                # Set default values
                overall_acc = retain_acc = forget_acc = train_retain_acc = (
                    train_forget_acc
                ) = 0.0
                AUS = MIA = epoch = distance = h_mean = runtime = 0.0

        elif mode == "CR":
            print("CR mode evaluation...")
            (
                train_loader,
                train_forget_loader,
                train_retain_loader,
                test_loader,
                test_forget_loader,
                test_retain_loader,
            ) = get_dataloaders(class_id, 0, dataset)

            # Apply label remapping if needed
            if num_classes < expected_classes:
                print("Applying label remapping to dataloaders...")

                # Analyze original labels
                print("\nAnalyzing original label distributions...")
                analyze_labels(test_loader, "test_loader (original)")

                # Apply remapping
                train_loader = LabelRemappingDataLoader(train_loader, remap_labels)
                train_forget_loader = LabelRemappingDataLoader(
                    train_forget_loader, remap_labels
                )
                train_retain_loader = LabelRemappingDataLoader(
                    train_retain_loader, remap_labels
                )
                test_loader = LabelRemappingDataLoader(test_loader, remap_labels)
                test_forget_loader = LabelRemappingDataLoader(
                    test_forget_loader, remap_labels
                )
                test_retain_loader = LabelRemappingDataLoader(
                    test_retain_loader, remap_labels
                )

                print(
                    "\nLabel remapping applied. All samples now have valid labels (class 9 mapped to class 0)."
                )

            if args.tsne and not args.no_clustering:
                visualize_embeddings(
                    model,
                    test_loader,
                    method,
                    tsne_output_dir,
                    class_id,
                    use_predicted_labels=False,
                    enable_clustering=True,
                    num_classes=num_classes,
                )
                visualize_embeddings(
                    model,
                    test_retain_loader,
                    method,
                    tsne_output_dir,
                    class_id,
                    use_predicted_labels=True,
                    enable_clustering=True,
                    num_classes=num_classes,
                )

            print("Evaluating model...")
            try:
                if num_classes < expected_classes:
                    print("Using custom evaluation for class mismatch...")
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
                        _,
                        _,
                        runtime,
                    ) = custom_evaluate_model(
                        model, test_loader, train_loader, num_classes, model_path
                    )
                else:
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
                        num_classes=num_classes,
                    )

                results[method][class_id]["retain_acc"].append(retain_acc)
                results[method][class_id]["forget_acc"].append(forget_acc)
                results[method][class_id]["train_retain_acc"].append(train_retain_acc)
                results[method][class_id]["train_forget_acc"].append(train_forget_acc)
                results[method][class_id]["AUS"].append(AUS)
                results[method][class_id]["MIA"].append(MIA)
                results[method][class_id]["AIN"].append(AIN)
                results[method][class_id]["epoch"].append(epoch)
                results[method][class_id]["distance"].append(distance)
                results[method][class_id]["h_mean"].append(h_mean)
                results[method][class_id]["runtime"].append(runtime)

            except Exception as e:
                print(f"Error during CR evaluation: {str(e)}")
                print("This might be due to label mismatch or other issues")
                print("Trying to continue with default values...")
                # Set default values
                retain_acc = forget_acc = train_retain_acc = train_forget_acc = 0.0
                AUS = MIA = AIN = epoch = distance = h_mean = runtime = 0.0

    except Exception as e:
        print(f"Error evaluating model: {str(e)}")
        return

    # Calculate average results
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

    # Generate output file path
    result_output = os.path.join(output_dir, "model_results.txt")

    # Print results
    print(f"\nGenerating table for class {class_id}...")
    # Prepare table data
    table = []
    metrics_list = metrics

    row = [avg_results[method][class_id][metric] for metric in metrics_list]
    table.append(row)

    # Build headers
    headers = ["Method"] + [m.upper() for m in metrics_list]
    header_str = "{:<10} ".format(headers[0]) + " ".join(
        ["{:<8}".format(h) for h in headers[1:]]
    )
    separator = "-" * (10 + 8 * (len(headers) - 1))

    # Print table
    print(f"\nClass {class_id} Results:")
    print(header_str)
    print(separator)
    formatted = ["{:.2f}".format(val) for val in table[0]]
    row_str = "{:<10} ".format(method) + " ".join(
        ["{:<8}".format(v) for v in formatted]
    )
    print(row_str)

    # Write to file
    print(f"\nSaving results to {result_output}...")
    if not os.path.exists(result_output):
        with open(result_output, "w") as f:
            f.write("Results\n")
    with open(result_output, "a") as f:
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"\n\n# Class {class_id} Results at {current_time}\n")
        f.write(header_str + "\n")
        f.write(separator + "\n")
        f.write(row_str + "\n")

        # Also save a more detailed table format
        f.write(f"\n\n# Detailed Results Table\n")
        f.write("=" * 80 + "\n")
        f.write(f"Method: {method}\n")
        f.write(f"Class ID: {class_id}\n")
        f.write(f"Mode: {mode}\n")
        f.write(f"Dataset: {dataset}\n")
        f.write(f"Evaluation Time: {current_time}\n")
        f.write("=" * 80 + "\n\n")

        # Save metrics in a more readable format
        f.write("METRICS SUMMARY:\n")
        f.write("-" * 40 + "\n")
        for metric, value in avg_results[method][class_id].items():
            f.write(f"{metric.upper()}: {value:.4f}\n")

        f.write("\n" + "=" * 80 + "\n")

    # Also save results to CSV format
    csv_output = os.path.join(output_dir, "model_results.csv")
    print(f"\nSaving CSV results to {csv_output}...")

    with open(csv_output, "w", newline="") as csvfile:
        csv_writer = csv.writer(csvfile, quoting=csv.QUOTE_MINIMAL)

        # Write header
        csv_writer.writerow(
            ["Method", "Class_ID", "Mode", "Dataset"]
            + [m.upper() for m in metrics_list]
        )

        # Ensure numeric values are properly formatted
        numeric_values = []
        for metric in metrics_list:
            value = avg_results[method][class_id][metric]
            # Convert to float and round to avoid very long decimal places
            if isinstance(value, (int, float)):
                numeric_values.append(round(float(value), 6))
            else:
                numeric_values.append(value)

        # Write data row
        csv_writer.writerow([method, class_id, mode, dataset] + numeric_values)

    print(f"CSV results saved to {csv_output}")
    print(f"\nResults saved to {result_output}")
    print("\nEvaluation complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate unlearning results")

    # Required arguments
    parser.add_argument(
        "--mode",
        type=str,
        default="CR",
        choices=["CR", "HR"],
        help="Evaluation mode: CR (Class Removal) or HR (Hard Removal)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="cifar100",
        choices=["cifar10", "cifar100"],
        help="Dataset to evaluate on",
    )

    # Optional arguments
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility (default: 0)",
    )
    parser.add_argument(
        "--folder",
        type=str,
        default=None,
        help="Path to folder containing model results. If provided, will evaluate all models in this folder.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to specific model file to evaluate. If provided, will evaluate only this model.",
    )
    parser.add_argument(
        "--tsne",
        type=bool,
        default=True,
        help="Generate t-SNE visualizations (default: True)",
    )
    parser.add_argument(
        "--no-clustering",
        action="store_true",
        help="Disable all clustering-related calculations (t-SNE, cluster metrics, cosine similarities)",
    )

    args = parser.parse_args()

    # Run evaluation
    if args.model_path:
        show_results_from_model(args.model_path, args.mode, args.dataset, args.seed)
    elif args.folder:
        show_results_from_folder(args.folder, args.mode, args.dataset, args.seed)
    else:
        show_result(args, args.mode, args.dataset)

