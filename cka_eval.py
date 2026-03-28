#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CKA Evaluation (Forget/Retain) for ViT on PathMNIST
----------------------------------------------------
- Loads a reference model (pre-unlearning) and a current model (post-unlearning).
- Extracts penultimate features on validation and test splits (forget vs retain).
- Computes CKA (linear or RBF) for forget, retain, a size-weighted "overall",
  and a selectivity ratio FR = (1-CKA_forget) / (1-CKA_retain + eps).
- Evaluates on both validation and test sets.

Requires: torch, timm, medmnist, torchvision, numpy, pandas (optional for CSV)
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Optional, Tuple, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

# --------- Data: PathMNIST wrappers ----------
try:
    import medmnist
    from medmnist.dataset import PathMNIST
except Exception as e:
    raise RuntimeError("Please 'pip install medmnist' to use this script.") from e

# --------- Model: timm ViT ----------
import timm

MODEL_PATHS = []


# =========================
# Utilities
# =========================
def set_seed(seed: int = 42):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class RGBWrapper(torch.utils.data.Dataset):
    """Wrap a MedMNIST dataset to 3-channel tensors and (img, label) tuples."""

    def __init__(self, base_ds, transform=None):
        self.base = base_ds
        self.transform = transform
        self.is_multilabel = bool(
            getattr(self.base, "task", "") == "multi-label, binary-class"
        )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        # to Tensor
        if isinstance(img, torch.Tensor):
            x = img
        elif hasattr(img, "mode"):  # PIL
            x = T.ToTensor()(img)
        else:
            x = torch.tensor(img, dtype=torch.float32)
        # CxHxW
        if x.ndim == 2:
            x = x.unsqueeze(0)
        elif x.ndim == 3 and x.shape[0] > 3:
            x = x.permute(2, 0, 1)
        if x.shape[0] == 1:
            x = x.repeat(3, 1, 1)
        elif x.shape[0] == 4:
            x = x[:3]
        # transforms expect PIL
        x = T.ToPILImage()(x)
        if self.transform is not None:
            x = self.transform(x)

        if self.is_multilabel:
            y = torch.tensor(label, dtype=torch.float32)
            if y.dim() == 0:
                y = y.unsqueeze(0)
        else:
            y = torch.tensor(label, dtype=torch.long)
            if y.dim() > 0:
                y = y.flatten()[0]
        return x, y


def build_transforms(img_size: int = 224):
    return T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )


def get_val_loaders(
    forget_class: int,
    seed: int = 42,
    img_size: int = 224,
    batch_size: int = 256,
    workers: int = 4,
) -> Tuple[DataLoader, DataLoader]:
    """Return (val_forget_loader, val_retain_loader)."""

    def seed_worker(_):
        np.random.seed(seed)
        torch.manual_seed(seed)

    g = torch.Generator()
    g.manual_seed(seed)

    tfms = build_transforms(img_size)
    val_raw = PathMNIST(split="val", download=True)
    val_ds = RGBWrapper(val_raw, transform=tfms)

    labels = np.array([val_ds[i][1] for i in range(len(val_ds))])
    idx = np.arange(len(val_ds))
    forget_mask = labels == forget_class
    retain_mask = ~forget_mask

    val_forget = Subset(val_ds, idx[forget_mask])
    val_retain = Subset(val_ds, idx[retain_mask])

    val_forget_loader = DataLoader(
        val_forget,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_retain_loader = DataLoader(
        val_retain,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    return val_forget_loader, val_retain_loader


def get_test_loaders(
    forget_class: int,
    seed: int = 42,
    img_size: int = 224,
    batch_size: int = 256,
    workers: int = 4,
) -> Tuple[DataLoader, DataLoader]:
    """Return (test_forget_loader, test_retain_loader)."""

    def seed_worker(_):
        np.random.seed(seed)
        torch.manual_seed(seed)

    g = torch.Generator()
    g.manual_seed(seed)

    tfms = build_transforms(img_size)
    test_raw = PathMNIST(split="test", download=True)
    test_ds = RGBWrapper(test_raw, transform=tfms)

    labels = np.array([test_ds[i][1] for i in range(len(test_ds))])
    idx = np.arange(len(test_ds))
    forget_mask = labels == forget_class
    retain_mask = ~forget_mask

    test_forget = Subset(test_ds, idx[forget_mask])
    test_retain = Subset(test_ds, idx[retain_mask])

    test_forget_loader = DataLoader(
        test_forget,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    test_retain_loader = DataLoader(
        test_retain,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    return test_forget_loader, test_retain_loader


def load_vit(path: str, num_classes: int = 9, device: str = "cuda") -> nn.Module:
    model = timm.create_model(
        "vit_small_patch16_224",
        pretrained=False,
        num_classes=num_classes,
        drop_path_rate=0.1,
    )
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    return model


def extract_features(
    model: nn.Module, loader: DataLoader, device: str, l2norm: bool = True
) -> torch.Tensor:
    feats: List[torch.Tensor] = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            f = model.forward_features(x)
            if isinstance(f, dict):
                for k in ["pooled", "x", "global_pool"]:
                    if k in f:
                        f = f[k]
                        break
                if isinstance(f, dict):
                    f = next(v for v in f.values() if torch.is_tensor(v))
            if f.dim() > 2:
                # For ViT, we want to keep the feature dimension, so we only average spatial dimensions
                if f.dim() == 4:  # (batch, features, height, width)
                    f = f.mean(dim=(2, 3))  # Average over spatial dimensions
                elif f.dim() == 3:  # (batch, features, sequence_length)
                    f = f.mean(dim=2)  # Average over sequence dimension
                else:
                    f = f.mean(
                        dim=tuple(range(2, f.dim()))
                    )  # Average over all but batch and first feature dim
            if l2norm and f.dim() > 1:
                f = torch.nn.functional.normalize(f, p=2, dim=1)
            feats.append(f.detach().cpu())
    return torch.cat(feats, dim=0) if feats else torch.empty(0)


# =========================
# CKA implementation (Kornblith et al. 2019)
# =========================
def _center_gram(K: torch.Tensor) -> torch.Tensor:
    if K.numel() == 0 or K.dim() == 0:
        return K
    n = K.size(0)
    unit = torch.ones((n, n), device=K.device, dtype=K.dtype) / n
    return K - unit @ K - K @ unit + unit @ K @ unit


def _gram_linear(X: torch.Tensor) -> torch.Tensor:
    if X.numel() == 0 or X.dim() == 0:
        return X
    if X.dim() == 1:
        X = X.unsqueeze(0)  # Make it 2D: (1, features)
    return X @ X.mT


def _gram_rbf(X: torch.Tensor, sigma: Optional[float] = None) -> torch.Tensor:
    if X.numel() == 0 or X.dim() == 0:
        return X
    if X.dim() == 1:
        X = X.unsqueeze(0)  # Make it 2D: (1, features)
    XX = (X * X).sum(dim=1, keepdim=True)
    D2 = XX + XX.mT - 2.0 * (X @ X.mT)
    D2 = torch.clamp(D2, min=0.0)
    if sigma is None or (isinstance(sigma, str) and sigma.lower() == "auto"):
        tri = D2.triu(1)
        vals = tri[tri > 0]
        if vals.numel() == 0:
            sigma = math.sqrt(max(D2.mean().item(), 1e-8))
        else:
            sigma = math.sqrt(vals.median().item() + 1e-12)
    gamma = 1.0 / (2.0 * (sigma**2 + 1e-12))
    return torch.exp(-gamma * D2)


def _cka_from_grams(K: torch.Tensor, L: torch.Tensor) -> float:
    if K.numel() == 0 or L.numel() == 0 or K.dim() == 0 or L.dim() == 0:
        return float("nan")
    Kc = _center_gram(K)
    Lc = _center_gram(L)
    num = (Kc * Lc).sum()
    den = torch.linalg.norm(Kc, ord="fro") * torch.linalg.norm(Lc, ord="fro")
    if den <= 0:
        return float("nan")
    return (num / den).item()


def compute_cka(
    X: torch.Tensor,
    Y: torch.Tensor,
    kernel: str = "linear",
    rbf_sigma: Optional[float] = None,
) -> float:
    assert X.size(0) == Y.size(
        0
    ), "CKA requires X and Y to have the same number of samples"
    if kernel == "linear":
        K = _gram_linear(X)
        L = _gram_linear(Y)
    elif kernel == "rbf":
        K = _gram_rbf(X, rbf_sigma)
        L = _gram_rbf(Y, rbf_sigma)
    else:
        raise ValueError(f"Unknown kernel: {kernel}")
    return _cka_from_grams(K, L)


def compute_cka_for_splits(
    ref_model: nn.Module,
    cur_model: nn.Module,
    forget_loader: DataLoader,
    retain_loader: DataLoader,
    device: str,
    kernel: str = "linear",
    rbf_sigma: Optional[float] = None,
    l2norm_feats: bool = True,
    eps: float = 1e-6,
    prefix: str = "",
) -> Dict[str, float]:
    """Compute CKA metrics for forget and retain splits.

    Args:
        prefix: Prefix for result keys (e.g., "val_" or "test_").
                If empty, no prefix is added.
    """
    # Extract REF and CUR feats with the SAME loaders (aligned order)
    ref_f = extract_features(ref_model, forget_loader, device, l2norm=l2norm_feats)
    cur_f = extract_features(cur_model, forget_loader, device, l2norm=l2norm_feats)
    ref_r = extract_features(ref_model, retain_loader, device, l2norm=l2norm_feats)
    cur_r = extract_features(cur_model, retain_loader, device, l2norm=l2norm_feats)

    if ref_f.numel() == 0 or cur_f.numel() == 0:
        cka_forget = float("nan")
    else:
        cka_forget = compute_cka(ref_f, cur_f, kernel=kernel, rbf_sigma=rbf_sigma)

    if ref_r.numel() == 0 or cur_r.numel() == 0:
        cka_retain = float("nan")
    else:
        cka_retain = compute_cka(ref_r, cur_r, kernel=kernel, rbf_sigma=rbf_sigma)

    n_f = ref_f.size(0)
    n_r = ref_r.size(0)
    alpha = n_f / max(1, (n_f + n_r))

    # Interpretability helpers
    forget_div = 1.0 - cka_forget if math.isfinite(cka_forget) else float("nan")
    retain_align = cka_retain if math.isfinite(cka_retain) else float("nan")
    fr_ratio = (
        (forget_div / (1.0 - retain_align + eps))
        if (math.isfinite(forget_div) and math.isfinite(retain_align))
        else float("nan")
    )

    # Additional metrics
    cka_diff = (
        (cka_retain - cka_forget)
        if (math.isfinite(cka_retain) and math.isfinite(cka_forget))
        else float("nan")
    )

    # Harmonic mean of CKA retain and (1 - CKA forget)
    if math.isfinite(cka_retain) and math.isfinite(cka_forget):
        # Avoid division by zero
        if cka_retain > 0 and forget_div > 0:
            cka_harmonic = 2 * cka_retain * forget_div / (cka_retain + forget_div)
        else:
            cka_harmonic = 0.0
    else:
        cka_harmonic = float("nan")

    # Size-weighted "overall" (not a canonical definition; reported for tracking)
    if math.isfinite(cka_forget) and math.isfinite(cka_retain):
        cka_overall = alpha * cka_forget + (1 - alpha) * cka_retain
    else:
        cka_overall = float("nan")

    result = {
        "cka_forget": float(cka_forget),
        "cka_retain": float(cka_retain),
        "cka_overall": float(cka_overall),
        "cka_alpha": float(alpha),
        "cka_forget_div": float(forget_div),
        "cka_retain_align": float(retain_align),
        "cka_fr_ratio": float(fr_ratio),
        "cka_diff": float(cka_diff),
        "cka_harmonic": float(cka_harmonic),
    }

    # Add prefix if specified
    if prefix:
        return {f"{prefix}{k}": v for k, v in result.items()}
    return result


def evaluate_single_model(
    ref_model_path: str,
    cur_model_path: str,
    forget_class: int = 0,
    num_classes: int = 9,
    img_size: int = 224,
    batch_size: int = 256,
    num_workers: int = 4,
    device: str = "cuda",
    seed: int = 42,
    l2norm_feats: bool = True,
    kernel: str = "linear",
    rbf_sigma: str = "auto",
    eps: float = 1e-6,
) -> Dict:
    """Evaluate CKA for a single model pair."""

    # Resolve sigma
    rbf_sigma_val: Optional[float]
    if kernel == "rbf":
        if isinstance(rbf_sigma, str) and rbf_sigma.lower() == "auto":
            rbf_sigma_val = "auto"  # use heuristic in computation
        else:
            rbf_sigma_val = float(rbf_sigma)
    else:
        rbf_sigma_val = None

    # Load data loaders
    val_forget_loader, val_retain_loader = get_val_loaders(
        forget_class=forget_class,
        seed=seed,
        img_size=img_size,
        batch_size=batch_size,
        workers=num_workers,
    )

    test_forget_loader, test_retain_loader = get_test_loaders(
        forget_class=forget_class,
        seed=seed,
        img_size=img_size,
        batch_size=batch_size,
        workers=num_workers,
    )

    # Load models
    ref = load_vit(ref_model_path, num_classes=num_classes, device=device)
    cur = load_vit(cur_model_path, num_classes=num_classes, device=device)

    # Compute CKA on validation set
    res_val = compute_cka_for_splits(
        ref_model=ref,
        cur_model=cur,
        forget_loader=val_forget_loader,
        retain_loader=val_retain_loader,
        device=device,
        kernel=kernel,
        rbf_sigma=rbf_sigma_val,
        l2norm_feats=l2norm_feats,
        eps=eps,
        prefix="val_",
    )

    # Compute CKA on test set
    res_test = compute_cka_for_splits(
        ref_model=ref,
        cur_model=cur,
        forget_loader=test_forget_loader,
        retain_loader=test_retain_loader,
        device=device,
        kernel=kernel,
        rbf_sigma=rbf_sigma_val,
        l2norm_feats=l2norm_feats,
        eps=eps,
        prefix="test_",
    )

    # Merge results
    res = {**res_val, **res_test}

    # Add metadata
    res.update(
        {
            "ref_model": ref_model_path,
            "cur_model": cur_model_path,
            "kernel": kernel,
            "rbf_sigma": (rbf_sigma if kernel == "rbf" else None),
            "forget_class": forget_class,
            "num_classes": num_classes,
            "img_size": img_size,
            "batch_size": batch_size,
            "seed": seed,
        }
    )

    return res


def evaluate_all_models(
    model_paths: List[str],
    ref_model_path: str,
    forget_class: int = 0,
    num_classes: int = 9,
    img_size: int = 224,
    batch_size: int = 256,
    num_workers: int = 4,
    device: str = "cuda",
    seed: int = 42,
    l2norm_feats: bool = True,
    kernel: str = "linear",
    rbf_sigma: str = "auto",
    eps: float = 1e-6,
    out_path: Optional[str] = None,
) -> List[Dict]:
    """Evaluate CKA for all models in the list."""

    set_seed(seed)
    all_results = []

    print(f"\n================ BATCH CKA EVALUATION ================")
    print(f"Reference model: {ref_model_path}")
    print(f"Evaluating {len(model_paths)} models...")
    print(f"Kernel: {kernel} | Sigma: {rbf_sigma}")
    print("=" * 50)

    for i, cur_model_path in enumerate(model_paths, 1):
        print(f"\n[{i}/{len(model_paths)}] Evaluating: {Path(cur_model_path).name}")

        try:
            res = evaluate_single_model(
                ref_model_path=ref_model_path,
                cur_model_path=cur_model_path,
                forget_class=forget_class,
                num_classes=num_classes,
                img_size=img_size,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device,
                seed=seed,
                l2norm_feats=l2norm_feats,
                kernel=kernel,
                rbf_sigma=rbf_sigma,
                eps=eps,
            )

            all_results.append(res)

            # Print results for this model
            print(f"  Validation Set:")
            print(f"    CKA Forget     : {res['val_cka_forget']:.6f}")
            print(f"    CKA Retain     : {res['val_cka_retain']:.6f}")
            print(
                f"    CKA Overall    : {res['val_cka_overall']:.6f}  (alpha={res['val_cka_alpha']:.4f})"
            )
            print(f"    CKA Diff       : {res['val_cka_diff']:.6f}  (= CKA_r - CKA_f)")
            print(
                f"    CKA Harmonic   : {res['val_cka_harmonic']:.6f}  (= HM(CKA_r, 1-CKA_f))"
            )
            print(
                f"    FR Ratio       : {res['val_cka_fr_ratio']:.6f}  (= (1-CKA_f) / (1-CKA_r + eps))"
            )
            print(f"  Test Set:")
            print(f"    CKA Forget     : {res['test_cka_forget']:.6f}")
            print(f"    CKA Retain     : {res['test_cka_retain']:.6f}")
            print(
                f"    CKA Overall    : {res['test_cka_overall']:.6f}  (alpha={res['test_cka_alpha']:.4f})"
            )
            print(f"    CKA Diff       : {res['test_cka_diff']:.6f}  (= CKA_r - CKA_f)")
            print(
                f"    CKA Harmonic   : {res['test_cka_harmonic']:.6f}  (= HM(CKA_r, 1-CKA_f))"
            )
            print(
                f"    FR Ratio       : {res['test_cka_fr_ratio']:.6f}  (= (1-CKA_f) / (1-CKA_r + eps))"
            )

        except Exception as e:
            print(f"  ERROR: Failed to evaluate {cur_model_path}: {e}")
            # Add error result
            error_res = {
                "ref_model": ref_model_path,
                "cur_model": cur_model_path,
                "error": str(e),
                "val_cka_forget": float("nan"),
                "val_cka_retain": float("nan"),
                "val_cka_overall": float("nan"),
                "val_cka_alpha": float("nan"),
                "val_cka_forget_div": float("nan"),
                "val_cka_retain_align": float("nan"),
                "val_cka_fr_ratio": float("nan"),
                "val_cka_diff": float("nan"),
                "val_cka_harmonic": float("nan"),
                "test_cka_forget": float("nan"),
                "test_cka_retain": float("nan"),
                "test_cka_overall": float("nan"),
                "test_cka_alpha": float("nan"),
                "test_cka_forget_div": float("nan"),
                "test_cka_retain_align": float("nan"),
                "test_cka_fr_ratio": float("nan"),
                "test_cka_diff": float("nan"),
                "test_cka_harmonic": float("nan"),
                "kernel": kernel,
                "rbf_sigma": (rbf_sigma if kernel == "rbf" else None),
                "forget_class": forget_class,
                "num_classes": num_classes,
                "img_size": img_size,
                "batch_size": batch_size,
                "seed": seed,
            }
            all_results.append(error_res)

    # Print summary
    print(f"\n================ SUMMARY ================")
    print(
        f"Successfully evaluated: {len([r for r in all_results if 'error' not in r])}/{len(model_paths)} models"
    )

    # Save results
    if out_path:
        output_path = Path(out_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved all results -> {output_path}")

    print("=" * 50)
    return all_results


# =========================
# Main
# =========================
def main():
    p = argparse.ArgumentParser("CKA-only evaluator for PathMNIST ViT")
    p.add_argument(
        "--ref_model",
        type=str,
        default="",
        help="Reference model (original/pre-unlearning).",
    )
    p.add_argument(
        "--cur_model",
        type=str,
        default=None,
        help="Current model (post-unlearning). If not provided, evaluates all models in MODEL_PATHS.",
    )
    p.add_argument(
        "--forget_class",
        type=int,
        default=0,
        help="Forget class id (PathMNIST has 9 classes).",
    )
    p.add_argument("--num_classes", type=int, default=9, help="Classifier output dim.")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--l2norm_feats",
        action="store_true",
        help="L2-normalize penultimate features (recommended).",
    )
    p.add_argument(
        "--kernel",
        type=str,
        default="linear",
        choices=["linear", "rbf"],
        help="CKA kernel.",
    )
    p.add_argument(
        "--rbf_sigma",
        type=str,
        default="auto",
        help="RBF sigma ('auto' for median heuristic or a float).",
    )
    p.add_argument(
        "--eps", type=float, default=1e-6, help="Epsilon for FR ratio denominator."
    )
    p.add_argument(
        "--out", type=str, default="CKA_vit.json", help="Optional JSON output path."
    )
    args = p.parse_args()

    if args.cur_model is None:
        # Batch evaluation of all models
        evaluate_all_models(
            model_paths=MODEL_PATHS,
            ref_model_path=args.ref_model,
            forget_class=args.forget_class,
            num_classes=args.num_classes,
            img_size=args.img_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            seed=args.seed,
            l2norm_feats=args.l2norm_feats or True,
            kernel=args.kernel,
            rbf_sigma=args.rbf_sigma,
            eps=args.eps,
            out_path=args.out,
        )
    else:
        # Single model evaluation (original behavior)
        res = evaluate_single_model(
            ref_model_path=args.ref_model,
            cur_model_path=args.cur_model,
            forget_class=args.forget_class,
            num_classes=args.num_classes,
            img_size=args.img_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            seed=args.seed,
            l2norm_feats=args.l2norm_feats or True,
            kernel=args.kernel,
            rbf_sigma=args.rbf_sigma,
            eps=args.eps,
        )

        # Print nicely
        print("\n================ CKA RESULTS ================")
        print(f"Ref: {args.ref_model}")
        print(f"Cur: {args.cur_model}")
        print(f"Kernel: {args.kernel} | Sigma: {res['rbf_sigma']}")
        print("--------------------------------------------")
        print(f"Validation Set:")
        print(f"  CKA Forget     : {res['val_cka_forget']:.6f}")
        print(f"  CKA Retain     : {res['val_cka_retain']:.6f}")
        print(
            f"  CKA Overall    : {res['val_cka_overall']:.6f}  (alpha={res['val_cka_alpha']:.4f})"
        )
        print(f"  CKA Diff       : {res['val_cka_diff']:.6f}  (= CKA_r - CKA_f)")
        print(
            f"  CKA Harmonic   : {res['val_cka_harmonic']:.6f}  (= HM(CKA_r, 1-CKA_f))"
        )
        print(
            f"  FR Ratio       : {res['val_cka_fr_ratio']:.6f}  (= (1-CKA_f) / (1-CKA_r + eps))"
        )
        print("--------------------------------------------")
        print(f"Test Set:")
        print(f"  CKA Forget     : {res['test_cka_forget']:.6f}")
        print(f"  CKA Retain     : {res['test_cka_retain']:.6f}")
        print(
            f"  CKA Overall    : {res['test_cka_overall']:.6f}  (alpha={res['test_cka_alpha']:.4f})"
        )
        print(f"  CKA Diff       : {res['test_cka_diff']:.6f}  (= CKA_r - CKA_f)")
        print(
            f"  CKA Harmonic   : {res['test_cka_harmonic']:.6f}  (= HM(CKA_r, 1-CKA_f))"
        )
        print(
            f"  FR Ratio       : {res['test_cka_fr_ratio']:.6f}  (= (1-CKA_f) / (1-CKA_r + eps))"
        )
        print("============================================\n")

        # Optional JSON out
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(res, f, indent=2)
            print(f"Saved results -> {out_path}")


if __name__ == "__main__":
    main()
