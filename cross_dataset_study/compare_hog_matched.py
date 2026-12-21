"""Compare HOG and learned structural features under matched data splits."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import Tensor

from structural_learning.experiments import load_experiment_dataset
from structural_learning.model import MNISTStructuralEncoder, save_checkpoint
from structural_learning.train_mnist import load_local_mnist, train_structural

from .hog_baselines import extract_hog_features, opencv_version
from .train_cifar10_matched import DEFAULT_DATASET as DEFAULT_CIFAR10_DATASET
from .train_mnist_matched_structural import DEFAULT_DATASET as DEFAULT_MNIST_DATASET


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "results" / "hog_matched_comparison.csv"
SPLIT_SEEDS = (17, 18, 19)
REGULARIZATION_VALUES = (0.01, 0.1, 1.0, 10.0)
RESULT_FIELDS = (
    "dataset",
    "representation",
    "split_seed",
    "training_seed",
    "training_examples",
    "validation_examples",
    "test_examples",
    "classifier",
    "regularization_grid",
    "selected_c",
    "probe_iterations",
    "probe_converged",
    "validation_accuracy",
    "test_accuracy",
    "structural_epochs",
    "augmentation",
    "hog_dimensions",
    "hog_parameters",
    "hog_color_policy",
    "opencv_version",
    "scikit_learn_version",
    "structural_checkpoint",
)


def _load_dataset(
    dataset: str, dataset_path: Path
) -> tuple[Tensor, Tensor, Tensor, Tensor, int, int]:
    if dataset == "MNIST":
        train_images, train_labels, test_images, test_labels = load_local_mnist(
            dataset_path
        )
        return train_images, train_labels, test_images, test_labels, 1, 7
    rgb = dataset == "CIFAR-10-RGB"
    train_images, train_labels, test_images, test_labels, _ = (
        load_experiment_dataset(dataset_path, cifar_rgb_native=rgb)
    )
    channels = 3 if rgb else 1
    grid_size = 8 if rgb else 7
    return train_images, train_labels, test_images, test_labels, channels, grid_size


def _split_indices(
    labels: Tensor, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    train_count = 55000 if labels.shape[0] == 60000 else 45000
    train_indices, validation_indices = train_test_split(
        np.arange(labels.shape[0], dtype=np.int64),
        train_size=train_count,
        test_size=labels.shape[0] - train_count,
        random_state=seed,
        stratify=labels.numpy(),
    )
    return train_indices, validation_indices


def _image_array(images: Tensor, channels: int) -> np.ndarray:
    if channels == 1:
        values = images[:, 0].cpu().numpy()
    else:
        values = images.permute(0, 2, 3, 1).cpu().numpy()
    return np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)


def _structural_features(
    model: MNISTStructuralEncoder, images: Tensor, batch_size: int = 256
) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, images.shape[0], batch_size):
            _, _, feature_map = model(images[start : start + batch_size])
            outputs.append(feature_map.flatten(start_dim=1).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def _fit_and_score(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    seed: int,
) -> tuple[float, int, bool, float, float]:
    best_c = REGULARIZATION_VALUES[0]
    best_iterations = 0
    best_converged = False
    best_validation_accuracy = -1.0
    best_classifier: Pipeline | None = None
    for c_value in REGULARIZATION_VALUES:
        classifier = make_pipeline(
            StandardScaler(),
            SGDClassifier(
                loss="hinge",
                alpha=1.0 / (c_value * len(train_labels)),
                max_iter=1000,
                tol=1e-3,
                n_iter_no_change=5,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=seed,
            ),
        )
        classifier.fit(train_features, train_labels)
        fitted_classifier = classifier.named_steps["sgdclassifier"]
        validation_accuracy = float(
            np.mean(classifier.predict(validation_features) == validation_labels)
        )
        if validation_accuracy > best_validation_accuracy:
            best_c = c_value
            best_iterations = int(fitted_classifier.n_iter_)
            best_converged = best_iterations < fitted_classifier.max_iter
            best_validation_accuracy = validation_accuracy
            best_classifier = classifier
    if best_classifier is None:
        raise RuntimeError("validation selection did not produce a classifier")
    test_accuracy = float(
        np.mean(best_classifier.predict(test_features) == test_labels)
    )
    return (
        best_c,
        best_iterations,
        best_converged,
        best_validation_accuracy,
        test_accuracy,
    )


def _compare_one(
    *,
    dataset: str,
    split_seed: int,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    train_images: Tensor,
    train_labels: Tensor,
    test_images: Tensor,
    test_labels: Tensor,
    channels: int,
    grid_size: int,
    hog_train_features: np.ndarray,
    hog_test_features: np.ndarray,
    structural_epochs: int,
    output_dir: Path,
) -> list[dict[str, object]]:
    seed = split_seed
    fit_images = train_images[torch.from_numpy(train_indices)]
    fit_labels = train_labels[torch.from_numpy(train_indices)].numpy()
    validation_labels = train_labels[torch.from_numpy(validation_indices)].numpy()
    test_label_values = test_labels.numpy()
    torch.manual_seed(seed)
    if channels == 1:
        model = MNISTStructuralEncoder(
            input_channels=1, grid_size=grid_size, architecture="compact"
        )
    else:
        model = MNISTStructuralEncoder(
            input_channels=3, grid_size=grid_size, architecture="compact"
        )
    train_structural(model, fit_images, structural_epochs, 256, 1e-3, seed)
    checkpoint = output_dir / "checkpoints" / dataset.lower() / f"split_{seed}.pt"
    save_checkpoint(
        checkpoint,
        model,
        {
            "dataset": dataset,
            "split_seed": seed,
            "training_examples": int(fit_images.shape[0]),
            "validation_examples": int(validation_indices.size),
            "test_examples": int(test_images.shape[0]),
            "epochs": structural_epochs,
            "augmentation": "none",
        },
    )
    structural_train = _structural_features(model, fit_images)
    structural_validation = _structural_features(
        model, train_images[torch.from_numpy(validation_indices)]
    )
    structural_test = _structural_features(model, test_images)

    hog_train = hog_train_features[train_indices]
    hog_validation = hog_train_features[validation_indices]
    hog_test = hog_test_features

    results = []
    for representation, train_features, validation_features, test_features in (
        (
            "learned structural feature map",
            structural_train,
            structural_validation,
            structural_test,
        ),
        ("OpenCV HOG", hog_train, hog_validation, hog_test),
    ):
        (
            selected_c,
            probe_iterations,
            probe_converged,
            validation_accuracy,
            test_accuracy,
        ) = _fit_and_score(
            train_features,
            fit_labels,
            validation_features,
            validation_labels,
            test_features,
            test_label_values,
            seed,
        )
        results.append(
            {
                "dataset": dataset,
                "representation": representation,
                "split_seed": seed,
                "training_seed": seed,
                "training_examples": int(fit_images.shape[0]),
                "validation_examples": int(validation_indices.size),
                "test_examples": int(test_images.shape[0]),
                "classifier": (
                    "StandardScaler + SGD linear SVM (hinge); "
                    "C selected on validation"
                ),
                "regularization_grid": str(REGULARIZATION_VALUES),
                "selected_c": selected_c,
                "probe_iterations": probe_iterations,
                "probe_converged": probe_converged,
                "validation_accuracy": f"{validation_accuracy:.8f}",
                "test_accuracy": f"{test_accuracy:.8f}",
                "structural_epochs": structural_epochs,
                "augmentation": "none for both representations",
                "hog_dimensions": int(hog_train.shape[1]),
                "hog_parameters": (
                    "9 bins; cell 4x4; block 8x8; stride 4x4; L2-Hys"
                ),
                "hog_color_policy": (
                    "OpenCV HOGDescriptor.compute on RGB uint8; OpenCV selects "
                    "the strongest per-channel gradient at each pixel"
                    if channels == 3
                    else "OpenCV HOGDescriptor.compute on grayscale uint8"
                ),
                "opencv_version": opencv_version(),
                "scikit_learn_version": sklearn.__version__,
                "structural_checkpoint": str(checkpoint.resolve()),
            }
        )
    return results


def run_comparison(
    *,
    dataset: str,
    dataset_path: Path,
    output_path: Path = DEFAULT_OUTPUT,
    split_seeds: tuple[int, ...] = SPLIT_SEEDS,
    structural_epochs: int = 5,
    threads: int = 2,
    overwrite: bool = False,
) -> int:
    if dataset not in ("MNIST", "CIFAR-10-RGB", "CIFAR-10-gray"):
        raise ValueError("dataset must be MNIST, CIFAR-10-RGB, or CIFAR-10-gray")
    if not split_seeds or any(seed < 0 for seed in split_seeds):
        raise ValueError("split seeds must be nonnegative and non-empty")
    if structural_epochs < 1 or threads < 1:
        raise ValueError("structural_epochs and threads must be positive")
    if dataset != "MNIST":
        suffix = "cifar10_rgb" if dataset.endswith("RGB") else "cifar10_gray"
        output_path = output_path.with_name(
            f"{output_path.stem}_{suffix}{output_path.suffix}"
        )
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"results already exist: {output_path}")
    torch.set_num_threads(threads)
    train_images, train_labels, test_images, test_labels, channels, grid_size = (
        _load_dataset(dataset, dataset_path.expanduser())
    )
    with threadpool_limits(limits=threads):
        print(f"extracting {dataset} HOG descriptors with OpenCV {opencv_version()}")
        hog_train_features = extract_hog_features(_image_array(train_images, channels))
        hog_test_features = extract_hog_features(_image_array(test_images, channels))
        rows = []
        for split_seed in split_seeds:
            train_indices, validation_indices = _split_indices(train_labels, split_seed)
            rows.extend(
                _compare_one(
                    dataset=dataset,
                    split_seed=split_seed,
                    train_indices=train_indices,
                    validation_indices=validation_indices,
                    train_images=train_images,
                    train_labels=train_labels,
                    test_images=test_images,
                    test_labels=test_labels,
                    channels=channels,
                    grid_size=grid_size,
                    hog_train_features=hog_train_features,
                    hog_test_features=hog_test_features,
                    structural_epochs=structural_epochs,
                    output_dir=output_path.parent,
                )
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} matched HOG comparison rows to {output_path}")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("MNIST", "CIFAR-10-RGB", "CIFAR-10-gray"),
        required=True,
    )
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split-seeds", type=int, nargs="+", default=SPLIT_SEEDS)
    parser.add_argument("--structural-epochs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    default_dataset_path = (
        DEFAULT_MNIST_DATASET if args.dataset == "MNIST" else DEFAULT_CIFAR10_DATASET
    )
    run_comparison(
        dataset=args.dataset,
        dataset_path=args.dataset_path or default_dataset_path,
        output_path=args.output,
        split_seeds=tuple(args.split_seeds),
        structural_epochs=args.structural_epochs,
        threads=args.threads,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
