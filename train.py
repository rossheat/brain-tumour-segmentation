import os

os.environ.setdefault("KERAS_BACKEND", "torch")
CACHE_ROOT = os.path.abspath(".cache")
MPLCONFIGDIR = os.path.join(CACHE_ROOT, "matplotlib")
os.makedirs(MPLCONFIGDIR, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", CACHE_ROOT)
os.environ.setdefault("MPLCONFIGDIR", MPLCONFIGDIR)

import argparse
import contextlib
import json
import random
import shutil
from pathlib import Path

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as torch_f
from keras import layers
from keras.utils import plot_model


MODALITIES = ("t1", "t1ce", "t2", "flair")
RAW_LABELS = {0, 1, 2, 4}
TRAIN_LABEL_MAP = {0: 0, 1: 1, 2: 2, 4: 3}
INVERSE_LABEL_MAP = {value: key for key, value in TRAIN_LABEL_MAP.items()}
CLASS_KEYS = [str(INVERSE_LABEL_MAP[index]) for index in range(len(TRAIN_LABEL_MAP))]
DEFAULT_TRAIN_ROOT = Path("data/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData")
DEFAULT_MODEL_PATH = Path("artifacts/brats_mvp.keras")
DEFAULT_CONFIG_PATH = Path("artifacts/brats_mvp_config.json")
DEFAULT_ASSETS_ROOT = Path("assets")
LABEL_COLORS = {
    0: np.array([0, 0, 0], dtype=np.uint8),
    1: np.array([255, 80, 80], dtype=np.uint8),
    2: np.array([80, 220, 120], dtype=np.uint8),
    4: np.array([80, 160, 255], dtype=np.uint8),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train a 3D U-Net on BraTS 2020 and save report-ready assets.")
    parser.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--assets-root", type=Path, default=DEFAULT_ASSETS_ROOT)
    parser.add_argument("--num-cases", type=int, default=2)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--target-shape", type=int, nargs=3, default=[96, 96, 64])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--base-filters", type=int, default=4)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--early-stopping-min-epochs", type=int, default=10)
    parser.add_argument("--comparison-count", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def list_case_dirs(train_root):
    assert train_root.exists(), f"Training root does not exist: {train_root}"
    case_dirs = sorted(path for path in train_root.iterdir() if path.is_dir())
    assert case_dirs, f"No case directories found under: {train_root}"
    return case_dirs


def split_case_dirs(case_dirs, val_fraction, test_fraction, seed):
    assert len(case_dirs) >= 3, "Need at least 3 cases to create train/validation/test splits."
    assert 0.0 < val_fraction < 1.0
    assert 0.0 < test_fraction < 1.0
    assert val_fraction + test_fraction < 1.0, "val-fraction + test-fraction must be less than 1."

    shuffled_case_dirs = list(case_dirs)
    random.Random(seed).shuffle(shuffled_case_dirs)

    total_cases = len(shuffled_case_dirs)
    val_count = max(1, int(round(total_cases * val_fraction)))
    test_count = max(1, int(round(total_cases * test_fraction)))

    if val_count + test_count >= total_cases:
        overflow = (val_count + test_count) - (total_cases - 1)
        if test_count >= val_count:
            test_count -= overflow
        else:
            val_count -= overflow

    assert val_count >= 1 and test_count >= 1

    val_case_dirs = sorted(shuffled_case_dirs[:val_count])
    test_case_dirs = sorted(shuffled_case_dirs[val_count:val_count + test_count])
    train_case_dirs = sorted(shuffled_case_dirs[val_count + test_count:])

    assert train_case_dirs, "Train split is empty."
    return train_case_dirs, val_case_dirs, test_case_dirs


def find_segmentation_path(case_dir):
    preferred = case_dir / f"{case_dir.name}_seg.nii"
    if preferred.exists():
        return preferred

    candidates = sorted(
        path for path in case_dir.glob("*.nii") if "seg" in path.name.lower()
    )
    assert len(candidates) == 1, (
        f"Expected exactly one segmentation file in {case_dir}, "
        f"found: {[path.name for path in candidates]}"
    )
    return candidates[0]


def build_case_paths(case_dir):
    modality_paths = []
    for modality in MODALITIES:
        path = case_dir / f"{case_dir.name}_{modality}.nii"
        assert path.exists(), f"Missing modality file: {path}"
        modality_paths.append(path)

    return {
        "case_id": case_dir.name,
        "modality_paths": modality_paths,
        "seg_path": find_segmentation_path(case_dir),
    }


def zscore_nonzero(volume):
    volume = volume.astype(np.float32, copy=True)
    nonzero_mask = volume != 0
    if not np.any(nonzero_mask):
        return volume

    values = volume[nonzero_mask]
    mean = values.mean()
    std = values.std()
    if std > 0:
        volume[nonzero_mask] = (values - mean) / std
    else:
        volume[nonzero_mask] = values - mean
    return volume


def remap_labels(mask):
    raw_unique = set(np.unique(mask).tolist())
    assert raw_unique.issubset(RAW_LABELS), f"Unexpected labels found: {sorted(raw_unique)}"
    mapped = mask.astype(np.int16, copy=True)
    mapped[mapped == 4] = 3
    return mapped


def load_case_arrays(case_paths):
    channels = []
    expected_shape = None

    for path in case_paths["modality_paths"]:
        image = nib.load(str(path))
        volume = image.get_fdata(dtype=np.float32)
        assert volume.ndim == 3, f"Expected 3D volume for {path}"
        if expected_shape is None:
            expected_shape = volume.shape
        assert volume.shape == expected_shape
        channels.append(zscore_nonzero(volume))

    seg_image = nib.load(str(case_paths["seg_path"]))
    raw_mask = np.asanyarray(seg_image.dataobj).astype(np.int16)
    assert raw_mask.shape == expected_shape

    image_volume = np.stack(channels, axis=-1)
    mask_volume = remap_labels(raw_mask)
    assert image_volume.shape[:3] == mask_volume.shape
    assert image_volume.shape[-1] == len(MODALITIES)
    return image_volume, mask_volume


def resize_image_volume(image_volume, target_shape):
    assert image_volume.ndim == 4
    target_height, target_width, target_depth = target_shape
    tensor = torch.from_numpy(np.transpose(image_volume, (3, 2, 0, 1))).unsqueeze(0)
    tensor = tensor.to(torch.float32)
    resized = torch_f.interpolate(
        tensor,
        size=(target_depth, target_height, target_width),
        mode="trilinear",
        align_corners=False,
    )
    resized = resized.squeeze(0).numpy()
    resized = np.transpose(resized, (2, 3, 1, 0)).astype(np.float32)
    assert resized.shape == (target_height, target_width, target_depth, len(MODALITIES))
    return resized


def resize_mask_volume(mask_volume, target_shape):
    assert mask_volume.ndim == 3
    target_height, target_width, target_depth = target_shape
    tensor = torch.from_numpy(np.transpose(mask_volume, (2, 0, 1)).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    resized = torch_f.interpolate(
        tensor,
        size=(target_depth, target_height, target_width),
        mode="nearest",
    )
    resized = resized.squeeze(0).squeeze(0).numpy().astype(np.int64)
    resized = np.transpose(resized, (1, 2, 0))
    assert resized.shape == (target_height, target_width, target_depth)
    return resized


def build_dataset(case_paths_list, target_shape):
    x_volumes = []
    y_volumes = []
    case_summaries = []

    for case_paths in case_paths_list:
        image_volume, mask_volume = load_case_arrays(case_paths)
        resized_image = resize_image_volume(image_volume, target_shape)
        resized_mask = resize_mask_volume(mask_volume, target_shape)

        x_volumes.append(resized_image)
        y_volumes.append(resized_mask)
        case_summaries.append(
            {
                "case_id": case_paths["case_id"],
                "seg_file": case_paths["seg_path"].name,
                "original_shape": list(image_volume.shape[:3]),
                "train_shape": list(target_shape),
                "train_labels": sorted(np.unique(resized_mask).tolist()),
            }
        )

    assert x_volumes, "No volumes were created."
    x_data = np.ascontiguousarray(np.stack(x_volumes).astype(np.float32))
    y_data = np.ascontiguousarray(np.stack(y_volumes).astype(np.int64))

    assert x_data.ndim == 5
    assert y_data.ndim == 4
    return x_data, y_data, case_summaries


def conv_block(x, filters):
    x = layers.Conv3D(filters, 3, padding="same", activation="relu")(x)
    x = layers.Conv3D(filters, 3, padding="same", activation="relu")(x)
    return x


def build_model(target_shape, base_filters):
    inputs = keras.Input(shape=(target_shape[0], target_shape[1], target_shape[2], len(MODALITIES)))

    down1 = conv_block(inputs, base_filters)
    pool1 = layers.MaxPooling3D(pool_size=2)(down1)

    down2 = conv_block(pool1, base_filters * 2)
    pool2 = layers.MaxPooling3D(pool_size=2)(down2)

    bottleneck = conv_block(pool2, base_filters * 4)

    up1 = layers.UpSampling3D(size=2)(bottleneck)
    up1 = layers.Concatenate()([up1, down2])
    up1 = conv_block(up1, base_filters * 2)

    up2 = layers.UpSampling3D(size=2)(up1)
    up2 = layers.Concatenate()([up2, down1])
    up2 = conv_block(up2, base_filters)

    outputs = layers.Conv3D(len(TRAIN_LABEL_MAP), 1, padding="same")(up2)
    return keras.Model(inputs=inputs, outputs=outputs, name="brats_3d_unet")


def create_data_loader(x_data, y_data, batch_size, shuffle):
    x_tensor = torch.from_numpy(x_data).to(torch.float32)
    y_tensor = torch.from_numpy(y_data).to(torch.long)
    dataset = torch.utils.data.TensorDataset(x_tensor, y_tensor)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def compute_class_weights(y_train):
    counts = np.bincount(y_train.reshape(-1), minlength=len(TRAIN_LABEL_MAP)).astype(np.float64)
    total = counts.sum()
    raw_weights = total / (len(TRAIN_LABEL_MAP) * np.maximum(counts, 1.0))
    normalised_weights = raw_weights / raw_weights.mean()
    class_counts = {CLASS_KEYS[i]: int(counts[i]) for i in range(len(TRAIN_LABEL_MAP))}
    class_weights = {CLASS_KEYS[i]: float(normalised_weights[i]) for i in range(len(TRAIN_LABEL_MAP))}
    return normalised_weights.astype(np.float32), class_counts, class_weights


def compute_mean_dice_from_logits(logits_ncdhw, targets, class_weights_tensor=None, epsilon=1e-6):
    probabilities = torch.softmax(logits_ncdhw, dim=1)
    target_one_hot = torch.nn.functional.one_hot(targets, num_classes=len(TRAIN_LABEL_MAP))
    target_one_hot = torch.permute(target_one_hot, (0, 4, 1, 2, 3)).to(probabilities.dtype)

    dims = (0, 2, 3, 4)
    intersection = torch.sum(probabilities * target_one_hot, dim=dims)
    prediction_total = torch.sum(probabilities, dim=dims)
    target_total = torch.sum(target_one_hot, dim=dims)
    dice_per_class = (2.0 * intersection + epsilon) / (prediction_total + target_total + epsilon)

    if class_weights_tensor is None:
        return torch.mean(dice_per_class)

    weights = class_weights_tensor.to(dice_per_class.device)
    weights = weights / weights.sum()
    return torch.sum(dice_per_class * weights)


def compute_total_loss(logits_ncdhw, targets, class_weights_tensor=None):
    weight = None if class_weights_tensor is None else class_weights_tensor.to(logits_ncdhw.device)
    cross_entropy_loss = torch.nn.functional.cross_entropy(logits_ncdhw, targets, weight=weight)
    mean_dice = compute_mean_dice_from_logits(logits_ncdhw, targets, class_weights_tensor=weight)
    return cross_entropy_loss + (1.0 - mean_dice)


def create_metric_state():
    return {
        "correct": 0,
        "voxels": 0,
        "intersection": [0 for _ in range(len(TRAIN_LABEL_MAP))],
        "pred_total": [0 for _ in range(len(TRAIN_LABEL_MAP))],
        "target_total": [0 for _ in range(len(TRAIN_LABEL_MAP))],
    }


def update_hard_metrics(metric_state, predictions, targets):
    metric_state["correct"] += int((predictions == targets).sum().item())
    metric_state["voxels"] += int(targets.numel())

    for class_index in range(len(TRAIN_LABEL_MAP)):
        pred_mask = predictions == class_index
        target_mask = targets == class_index
        metric_state["intersection"][class_index] += int((pred_mask & target_mask).sum().item())
        metric_state["pred_total"][class_index] += int(pred_mask.sum().item())
        metric_state["target_total"][class_index] += int(target_mask.sum().item())


def summarise_hard_metrics(metric_state, epsilon=1e-6):
    dice_scores = []
    iou_scores = []
    dice_by_class = {}
    iou_by_class = {}

    for class_index in range(len(TRAIN_LABEL_MAP)):
        intersection = metric_state["intersection"][class_index]
        pred_total = metric_state["pred_total"][class_index]
        target_total = metric_state["target_total"][class_index]

        dice = (2.0 * intersection + epsilon) / (pred_total + target_total + epsilon)
        union = pred_total + target_total - intersection
        iou = (intersection + epsilon) / (union + epsilon)
        key = CLASS_KEYS[class_index]
        dice_scores.append(dice)
        iou_scores.append(iou)
        dice_by_class[key] = float(dice)
        iou_by_class[key] = float(iou)

    return {
        "accuracy": metric_state["correct"] / metric_state["voxels"],
        "dice": float(np.mean(dice_scores)),
        "iou": float(np.mean(iou_scores)),
        "dice_by_class": dice_by_class,
        "iou_by_class": iou_by_class,
    }


def evaluate_model(model, data_loader, class_weights_tensor):
    model.eval()
    running_loss = 0.0
    running_samples = 0
    metric_state = create_metric_state()

    with torch.no_grad():
        for batch_inputs, batch_targets in data_loader:
            logits = model(batch_inputs, training=False)
            assert isinstance(logits, torch.Tensor)

            logits_ncdhw = torch.permute(logits, (0, 4, 1, 2, 3)).contiguous()
            batch_targets = batch_targets.to(logits_ncdhw.device)

            loss = compute_total_loss(logits_ncdhw, batch_targets, class_weights_tensor=class_weights_tensor)
            predictions = torch.argmax(logits_ncdhw, dim=1)

            running_loss += float(loss.item()) * batch_inputs.shape[0]
            running_samples += int(batch_inputs.shape[0])
            update_hard_metrics(metric_state, predictions, batch_targets)

    metrics = summarise_hard_metrics(metric_state)
    metrics["loss"] = running_loss / running_samples
    return metrics


def build_best_model_path(model_path):
    return model_path.with_name(f"{model_path.stem}_best{model_path.suffix}")


def format_per_class_metric(metric_dict):
    return ", ".join(f"class_{key}: {value:.4f}" for key, value in metric_dict.items())


def normalise_to_uint8(image_slice):
    image_slice = image_slice.astype(np.float32)
    min_value = float(image_slice.min())
    max_value = float(image_slice.max())
    if max_value <= min_value:
        return np.zeros(image_slice.shape, dtype=np.uint8)
    scaled = (image_slice - min_value) / (max_value - min_value)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def mask_to_rgb(mask_slice):
    rgb = np.zeros(mask_slice.shape + (3,), dtype=np.uint8)
    for label_value, color in LABEL_COLORS.items():
        rgb[mask_slice == label_value] = color
    return rgb


def choose_preview_slice(mask_volume):
    label_counts = [int(np.count_nonzero(mask_volume[:, :, index])) for index in range(mask_volume.shape[2])]
    best_index = int(np.argmax(label_counts))
    if label_counts[best_index] == 0:
        return mask_volume.shape[2] // 2
    return best_index


def save_comparison_grid(flair_slice, label_slice, prediction_slice, output_path, title):
    flair_gray = normalise_to_uint8(flair_slice)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    fig.suptitle(title)
    axes[0].imshow(flair_gray, cmap="gray")
    axes[0].imshow(label_slice, alpha=0.5, cmap="jet", vmin=0, vmax=4)
    axes[0].set_title("Ground Truth")
    axes[0].axis("off")

    axes[1].imshow(flair_gray, cmap="gray")
    axes[1].imshow(prediction_slice, alpha=0.5, cmap="jet", vmin=0, vmax=4)
    axes[1].set_title("Prediction")
    axes[1].axis("off")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_prediction_examples(model, split_name, case_paths_list, target_shape, output_dir, limit):
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)

    for case_paths in case_paths_list[:limit]:
        image_volume, raw_mask = load_case_arrays(case_paths)
        resized_image = resize_image_volume(image_volume, target_shape)
        x_input = np.expand_dims(resized_image, axis=0).astype(np.float32)
        predictions = model.predict(x_input, batch_size=1, verbose=0)
        predicted_small = np.argmax(predictions[0], axis=-1).astype(np.int16)

        restored_prediction = resize_mask_volume(predicted_small, image_volume.shape[:3])
        restored_prediction = restored_prediction.astype(np.int16)
        restored_prediction[restored_prediction == 3] = 4

        raw_mask_for_preview = raw_mask.astype(np.int16)
        raw_mask_for_preview[raw_mask_for_preview == 3] = 4

        slice_index = choose_preview_slice(raw_mask_for_preview)
        flair_slice = image_volume[:, :, slice_index, 3]
        label_slice = raw_mask_for_preview[:, :, slice_index]
        prediction_slice = restored_prediction[:, :, slice_index]
        save_comparison_grid(
            flair_slice=flair_slice,
            label_slice=label_slice,
            prediction_slice=prediction_slice,
            output_path=output_dir / f"{split_name}_{case_paths['case_id']}_comparison.png",
            title=f"{split_name} {case_paths['case_id']} slice {slice_index}",
        )


def save_history_plots(history, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = np.arange(1, len(history["loss"]) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    plots = [
        ("loss", "val_loss", "Loss"),
        ("dice", "val_dice", "Mean Dice"),
        ("iou", "val_iou", "Mean IoU"),
        ("accuracy", "val_accuracy", "Accuracy"),
    ]

    for axis, (train_key, val_key, title) in zip(axes.flatten(), plots):
        axis.plot(epochs, history[train_key], label=f"train_{train_key}")
        axis.plot(epochs, history[val_key], label=f"val_{val_key}")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for class_key in CLASS_KEYS:
        axes[0].plot(epochs, history["val_dice_by_class"][class_key], label=f"class_{class_key}")
        axes[1].plot(epochs, history["val_iou_by_class"][class_key], label=f"class_{class_key}")

    axes[0].set_title("Validation Dice by Class")
    axes[1].set_title("Validation IoU by Class")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "validation_per_class_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_metrics_json(metrics, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(to_serialisable(metrics), indent=2))


def make_assets_dir(assets_root, run_name):
    assets_root.mkdir(parents=True, exist_ok=True)
    run_dir = assets_root / run_name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def build_run_name(model_path):
    return model_path.stem


def save_model_summary(model, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as file:
        with contextlib.redirect_stdout(file):
            model.summary()


def save_model_diagram(model, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        plot_model(
            model,
            to_file=str(output_path),
            show_shapes=True,
            show_layer_names=True,
            expand_nested=False,
            dpi=160,
        )
        return True
    except Exception as error:
        output_path.with_suffix(".txt").write_text(f"Could not generate model diagram:\n{error}\n")
        return False


def to_serialisable(value):
    if isinstance(value, dict):
        return {key: to_serialisable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_serialisable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (float, int, str, bool)) or value is None:
        return value
    return float(value)


def train_model(
    model,
    train_loader,
    val_loader,
    epochs,
    learning_rate,
    class_weights_tensor,
    best_model_path,
    early_stopping_patience,
    early_stopping_min_epochs,
    metrics_dir,
    figures_dir,
):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {
        "loss": [],
        "accuracy": [],
        "dice": [],
        "iou": [],
        "dice_by_class": {key: [] for key in CLASS_KEYS},
        "iou_by_class": {key: [] for key in CLASS_KEYS},
        "val_loss": [],
        "val_accuracy": [],
        "val_dice": [],
        "val_iou": [],
        "val_dice_by_class": {key: [] for key in CLASS_KEYS},
        "val_iou_by_class": {key: [] for key in CLASS_KEYS},
    }
    best_val_dice = None
    best_epoch = None
    stopped_early = False
    stopped_epoch = None
    epochs_without_improvement = 0

    for epoch_index in range(epochs):
        model.train()
        running_loss = 0.0
        running_samples = 0
        metric_state = create_metric_state()

        for batch_inputs, batch_targets in train_loader:
            optimizer.zero_grad()
            logits = model(batch_inputs, training=True)
            assert isinstance(logits, torch.Tensor)

            logits_ncdhw = torch.permute(logits, (0, 4, 1, 2, 3)).contiguous()
            batch_targets = batch_targets.to(logits_ncdhw.device)
            loss = compute_total_loss(logits_ncdhw, batch_targets, class_weights_tensor=class_weights_tensor)
            loss.backward()
            optimizer.step()

            predictions = torch.argmax(logits_ncdhw, dim=1)
            running_loss += float(loss.item()) * batch_inputs.shape[0]
            running_samples += int(batch_inputs.shape[0])
            update_hard_metrics(metric_state, predictions, batch_targets)

        train_metrics = summarise_hard_metrics(metric_state)
        train_metrics["loss"] = running_loss / running_samples
        val_metrics = evaluate_model(model, val_loader, class_weights_tensor=class_weights_tensor)

        history["loss"].append(train_metrics["loss"])
        history["accuracy"].append(train_metrics["accuracy"])
        history["dice"].append(train_metrics["dice"])
        history["iou"].append(train_metrics["iou"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_dice"].append(val_metrics["dice"])
        history["val_iou"].append(val_metrics["iou"])

        for class_key in CLASS_KEYS:
            history["dice_by_class"][class_key].append(train_metrics["dice_by_class"][class_key])
            history["iou_by_class"][class_key].append(train_metrics["iou_by_class"][class_key])
            history["val_dice_by_class"][class_key].append(val_metrics["dice_by_class"][class_key])
            history["val_iou_by_class"][class_key].append(val_metrics["iou_by_class"][class_key])

        save_metrics_json(history, metrics_dir / "history.json")
        save_metrics_json(train_metrics, metrics_dir / "latest_train_metrics.json")
        save_metrics_json(val_metrics, metrics_dir / "latest_val_metrics.json")
        save_history_plots(history, figures_dir)

        print(
            f"Epoch {epoch_index + 1}/{epochs} "
            f"- loss: {train_metrics['loss']:.4f} "
            f"- accuracy: {train_metrics['accuracy']:.4f} "
            f"- dice: {train_metrics['dice']:.4f} "
            f"- iou: {train_metrics['iou']:.4f} "
            f"- val_loss: {val_metrics['loss']:.4f} "
            f"- val_accuracy: {val_metrics['accuracy']:.4f} "
            f"- val_dice: {val_metrics['dice']:.4f} "
            f"- val_iou: {val_metrics['iou']:.4f}"
        )
        print(f"  train per-class dice: {format_per_class_metric(train_metrics['dice_by_class'])}")
        print(f"  val per-class dice: {format_per_class_metric(val_metrics['dice_by_class'])}")

        improved = best_val_dice is None or val_metrics["dice"] > best_val_dice
        if improved:
            best_val_dice = val_metrics["dice"]
            best_epoch = epoch_index + 1
            epochs_without_improvement = 0
            model.save(best_model_path)
            save_metrics_json(val_metrics, metrics_dir / "best_val_metrics.json")
            print(f"  saved new best model to: {best_model_path}")
        else:
            epochs_without_improvement += 1

        enough_epochs = (epoch_index + 1) >= early_stopping_min_epochs
        if enough_epochs and epochs_without_improvement >= early_stopping_patience:
            stopped_early = True
            stopped_epoch = epoch_index + 1
            print(
                f"  early stopping triggered at epoch {stopped_epoch} "
                f"after {epochs_without_improvement} epochs without validation Dice improvement."
            )
            break

    return history, best_epoch, best_val_dice, stopped_early, stopped_epoch


def main():
    args = parse_args()
    set_seed(args.seed)

    target_shape = tuple(args.target_shape)
    assert len(target_shape) == 3
    assert all(size > 0 for size in target_shape)
    assert all(size % 4 == 0 for size in target_shape), "Each target-shape value must be divisible by 4."
    assert args.num_cases >= 3, "Need at least 3 cases so we can create train/validation/test splits."
    assert 0.0 < args.val_fraction < 1.0
    assert 0.0 < args.test_fraction < 1.0
    assert args.val_fraction + args.test_fraction < 1.0
    assert args.epochs > 0
    assert args.batch_size > 0
    assert args.base_filters > 0
    assert args.early_stopping_patience >= 1
    assert args.early_stopping_min_epochs >= 1
    assert args.comparison_count >= 1

    run_name = build_run_name(args.model_path)
    run_dir = make_assets_dir(args.assets_root, run_name)
    metrics_dir = run_dir / "metrics"
    figures_dir = run_dir / "figures"
    comparisons_dir = run_dir / "comparisons"
    metadata_dir = run_dir / "metadata"

    print(f"Keras version: {keras.__version__}")
    print(f"Keras backend: {keras.backend.backend()}")
    print(f"Torch version: {torch.__version__}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"Run assets directory: {run_dir}")

    assert keras.backend.backend() == "torch", "Keras is not running on the torch backend."

    case_dirs = list_case_dirs(args.train_root)
    selected_case_dirs = case_dirs[: args.num_cases]
    train_case_dirs, val_case_dirs, test_case_dirs = split_case_dirs(
        case_dirs=selected_case_dirs,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )

    train_case_paths = [build_case_paths(case_dir) for case_dir in train_case_dirs]
    val_case_paths = [build_case_paths(case_dir) for case_dir in val_case_dirs]
    test_case_paths = [build_case_paths(case_dir) for case_dir in test_case_dirs]

    print(f"Found {len(case_dirs)} training cases.")
    print(f"Using cases: {[case_dir.name for case_dir in selected_case_dirs]}")
    print(f"Train cases: {[case_dir.name for case_dir in train_case_dirs]}")
    print(f"Val cases: {[case_dir.name for case_dir in val_case_dirs]}")
    print(f"Test cases: {[case_dir.name for case_dir in test_case_dirs]}")
    print(f"Training target shape: {target_shape}")

    x_train, y_train, train_case_summaries = build_dataset(train_case_paths, target_shape)
    x_val, y_val, val_case_summaries = build_dataset(val_case_paths, target_shape)
    x_test, y_test, test_case_summaries = build_dataset(test_case_paths, target_shape)

    print(f"x_train shape: {x_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"x_val shape: {x_val.shape}")
    print(f"y_val shape: {y_val.shape}")
    print(f"x_test shape: {x_test.shape}")
    print(f"y_test shape: {y_test.shape}")

    class_weights_array, class_counts, class_weights = compute_class_weights(y_train)
    class_weights_tensor = torch.tensor(class_weights_array, dtype=torch.float32)
    print(f"Train class counts: {class_counts}")
    print(f"Train class weights: {class_weights}")
    print("Loss: cross_entropy + soft_dice_loss")
    print("Metrics: accuracy, mean dice, mean IoU")

    model = build_model(target_shape=target_shape, base_filters=args.base_filters)
    best_model_path = build_best_model_path(args.model_path)
    final_model_path = args.model_path

    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    save_model_summary(model, metadata_dir / "model_summary.txt")
    model_diagram_created = save_model_diagram(model, figures_dir / "model_architecture.png")

    train_loader = create_data_loader(x_data=x_train, y_data=y_train, batch_size=args.batch_size, shuffle=True)
    val_loader = create_data_loader(x_data=x_val, y_data=y_val, batch_size=args.batch_size, shuffle=False)
    test_loader = create_data_loader(x_data=x_test, y_data=y_test, batch_size=args.batch_size, shuffle=False)

    history, best_epoch, best_val_dice, stopped_early, stopped_epoch = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        class_weights_tensor=class_weights_tensor,
        best_model_path=best_model_path,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_epochs=args.early_stopping_min_epochs,
        metrics_dir=metrics_dir,
        figures_dir=figures_dir,
    )

    model.save(final_model_path)
    assert final_model_path.exists()
    assert best_model_path.exists()

    save_history_plots(history, figures_dir)

    best_model = keras.models.load_model(best_model_path)
    best_val_metrics = evaluate_model(best_model, val_loader, class_weights_tensor=class_weights_tensor)
    test_metrics = evaluate_model(best_model, test_loader, class_weights_tensor=class_weights_tensor)

    save_metrics_json(best_val_metrics, metrics_dir / "best_val_metrics.json")
    save_metrics_json(test_metrics, metrics_dir / "test_metrics.json")
    save_metrics_json(history, metrics_dir / "history.json")

    save_prediction_examples(
        model=best_model,
        split_name="val",
        case_paths_list=val_case_paths,
        target_shape=target_shape,
        output_dir=comparisons_dir / "val",
        limit=args.comparison_count,
    )
    save_prediction_examples(
        model=best_model,
        split_name="test",
        case_paths_list=test_case_paths,
        target_shape=target_shape,
        output_dir=comparisons_dir / "test",
        limit=args.comparison_count,
    )

    config = {
        "model_path": str(final_model_path),
        "best_model_path": str(best_model_path),
        "assets_run_dir": str(run_dir),
        "model_name": "brats_3d_unet",
        "target_shape": list(target_shape),
        "modalities": list(MODALITIES),
        "raw_labels": sorted(RAW_LABELS),
        "train_label_map": {str(key): value for key, value in TRAIN_LABEL_MAP.items()},
        "inverse_label_map": {str(key): value for key, value in INVERSE_LABEL_MAP.items()},
        "num_cases": args.num_cases,
        "val_fraction": args.val_fraction,
        "test_fraction": args.test_fraction,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "base_filters": args.base_filters,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_epochs": args.early_stopping_min_epochs,
        "stopped_early": stopped_early,
        "stopped_epoch": stopped_epoch,
        "seed": args.seed,
        "class_counts": class_counts,
        "class_weights": class_weights,
        "train_case_ids": [case_dir.name for case_dir in train_case_dirs],
        "val_case_ids": [case_dir.name for case_dir in val_case_dirs],
        "test_case_ids": [case_dir.name for case_dir in test_case_dirs],
        "train_case_summaries": train_case_summaries,
        "val_case_summaries": val_case_summaries,
        "test_case_summaries": test_case_summaries,
        "loss_name": "cross_entropy_plus_soft_dice_loss",
        "metric_names": ["accuracy", "dice", "iou"],
        "best_epoch": best_epoch,
        "best_val_dice": best_val_dice,
        "model_diagram_created": model_diagram_created,
        "best_val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    args.config_path.parent.mkdir(parents=True, exist_ok=True)
    args.config_path.write_text(json.dumps(to_serialisable(config), indent=2))
    save_metrics_json(config, metadata_dir / "run_config_full.json")

    print(f"Saved final model to: {final_model_path}")
    print(f"Saved best model to: {best_model_path}")
    print(f"Saved config to: {args.config_path}")
    print(f"Saved run assets to: {run_dir}")
    print(f"Best validation metrics: {best_val_metrics}")
    print(f"Test metrics: {test_metrics}")


if __name__ == "__main__":
    main()
