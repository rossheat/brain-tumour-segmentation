import os

os.environ.setdefault("KERAS_BACKEND", "torch")
CACHE_ROOT = os.path.abspath(".cache")
MPLCONFIGDIR = os.path.join(CACHE_ROOT, "matplotlib")
os.makedirs(MPLCONFIGDIR, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", CACHE_ROOT)
os.environ.setdefault("MPLCONFIGDIR", MPLCONFIGDIR)

import argparse
import json
from pathlib import Path

import keras
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as torch_f
from PIL import Image


MODALITIES = ("t1", "t1ce", "t2", "flair")
DEFAULT_MODEL_PATH = Path("artifacts/brats_mvp.keras")
DEFAULT_CONFIG_PATH = Path("artifacts/brats_mvp_config.json")
DEFAULT_TRAIN_ROOT = Path("data/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData")
DEFAULT_VALID_ROOT = Path("data/BraTS2020_ValidationData/MICCAI_BraTS2020_ValidationData")
DEFAULT_OUTPUT_PATH = Path("artifacts/prediction.nii.gz")
LABEL_COLORS = {
    0: np.array([0, 0, 0], dtype=np.uint8),
    1: np.array([255, 80, 80], dtype=np.uint8),
    2: np.array([80, 220, 120], dtype=np.uint8),
    4: np.array([80, 160, 255], dtype=np.uint8),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run 3D U-Net inference on BraTS 2020.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--case-dir", type=Path, default=None)
    parser.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--valid-root", type=Path, default=DEFAULT_VALID_ROOT)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--preview-path", type=Path, default=None)
    return parser.parse_args()


def load_config(config_path):
    assert config_path.exists(), f"Config file not found: {config_path}"
    return json.loads(config_path.read_text())


def list_case_dirs(root):
    if not root.exists():
        return []
    return sorted(path for path in root.iterdir() if path.is_dir())


def choose_default_case_dir(train_root, valid_root):
    valid_cases = list_case_dirs(valid_root)
    if valid_cases:
        return valid_cases[0]

    train_cases = list_case_dirs(train_root)
    assert train_cases, "No training or validation cases were found."
    return train_cases[0]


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
    resized = resized.squeeze(0).squeeze(0).numpy().astype(np.int16)
    resized = np.transpose(resized, (1, 2, 0))
    assert resized.shape == (target_height, target_width, target_depth)
    return resized


def build_case_modality_paths(case_dir):
    paths = []
    for modality in MODALITIES:
        path = case_dir / f"{case_dir.name}_{modality}.nii"
        assert path.exists(), f"Missing modality file: {path}"
        paths.append(path)
    return paths


def load_case_volume(case_dir):
    modality_paths = build_case_modality_paths(case_dir)
    channels = []
    reference_image = None
    expected_shape = None

    for path in modality_paths:
        image = nib.load(str(path))
        volume = image.get_fdata(dtype=np.float32)
        assert volume.ndim == 3, f"Expected 3D image volume for {path}"
        if reference_image is None:
            reference_image = image
            expected_shape = volume.shape
        assert volume.shape == expected_shape, (
            f"Shape mismatch in {case_dir.name}: expected {expected_shape}, got {volume.shape}"
        )
        channels.append(zscore_nonzero(volume))

    image_volume = np.stack(channels, axis=-1)
    assert image_volume.shape[-1] == len(MODALITIES)
    return image_volume, reference_image


def normalize_to_uint8(image_slice):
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


def overlay_mask_on_grayscale(gray_slice_uint8, mask_slice, alpha=0.6):
    base_rgb = np.stack([gray_slice_uint8, gray_slice_uint8, gray_slice_uint8], axis=-1).astype(np.float32)
    mask_rgb = mask_to_rgb(mask_slice).astype(np.float32)
    has_label = (mask_slice > 0)[..., None]
    blended = ((1.0 - alpha) * base_rgb) + (alpha * mask_rgb)
    overlay = np.where(has_label, blended, base_rgb)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def choose_preview_slice(mask_volume):
    label_counts = [int(np.count_nonzero(mask_volume[:, :, index])) for index in range(mask_volume.shape[2])]
    best_index = int(np.argmax(label_counts))
    if label_counts[best_index] == 0:
        return mask_volume.shape[2] // 2
    return best_index


def compose_preview_image(image_volume, predicted_mask):
    slice_index = choose_preview_slice(predicted_mask)
    flair_slice = image_volume[:, :, slice_index, 3]
    flair_gray = normalize_to_uint8(flair_slice)
    flair_rgb = np.stack([flair_gray, flair_gray, flair_gray], axis=-1)
    mask_rgb = mask_to_rgb(predicted_mask[:, :, slice_index])
    overlay_rgb = overlay_mask_on_grayscale(flair_gray, predicted_mask[:, :, slice_index])

    spacer = np.full((flair_rgb.shape[0], 8, 3), 255, dtype=np.uint8)
    preview = np.concatenate([flair_rgb, spacer, mask_rgb, spacer, overlay_rgb], axis=1)
    return preview, slice_index


def write_preview_image(path, rgb_image):
    assert rgb_image.ndim == 3 and rgb_image.shape[2] == 3
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_image).save(path)


def main():
    args = parse_args()
    config = load_config(args.config_path)

    target_shape = tuple(config["target_shape"])
    inverse_label_map = {int(key): int(value) for key, value in config["inverse_label_map"].items()}

    case_dir = args.case_dir if args.case_dir is not None else choose_default_case_dir(args.train_root, args.valid_root)
    assert case_dir.exists(), f"Case directory does not exist: {case_dir}"

    print(f"Keras version: {keras.__version__}")
    print(f"Keras backend: {keras.backend.backend()}")
    print(f"Loading case: {case_dir}")
    print(f"Loading model: {args.model_path}")
    print(f"Inference target shape: {target_shape}")

    assert keras.backend.backend() == "torch", "Keras is not running on the torch backend."
    assert args.model_path.exists(), f"Model file not found: {args.model_path}"

    image_volume, reference_image = load_case_volume(case_dir)
    resized_image = resize_image_volume(image_volume, target_shape)
    x_input = np.expand_dims(resized_image, axis=0).astype(np.float32)

    print(f"Original image shape: {image_volume.shape}")
    print(f"Inference input shape: {x_input.shape}")

    model = keras.models.load_model(args.model_path)
    predictions = model.predict(x_input, batch_size=1, verbose=1)

    assert predictions.shape == (
        1,
        target_shape[0],
        target_shape[1],
        target_shape[2],
        len(inverse_label_map),
    )

    predicted_small = np.argmax(predictions[0], axis=-1).astype(np.int16)
    restored_volume = resize_mask_volume(predicted_small, image_volume.shape[:3])

    for predicted_label, raw_label in inverse_label_map.items():
        restored_volume[restored_volume == predicted_label] = raw_label

    assert restored_volume.shape == image_volume.shape[:3]
    assert set(np.unique(restored_volume).tolist()).issubset({0, 1, 2, 4})

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    header = reference_image.header.copy()
    header.set_data_dtype(np.uint8)
    output_image = nib.Nifti1Image(restored_volume.astype(np.uint8), reference_image.affine, header=header)
    nib.save(output_image, str(args.output_path))
    assert args.output_path.exists(), f"Prediction file was not created: {args.output_path}"

    preview_path = args.preview_path
    if preview_path is None:
        preview_name = args.output_path.name.replace(".nii.gz", "").replace(".nii", "")
        preview_path = args.output_path.with_name(f"{preview_name}_preview.png")

    preview_image, slice_index = compose_preview_image(image_volume, restored_volume)
    write_preview_image(preview_path, preview_image)
    assert preview_path.exists(), f"Preview image was not created: {preview_path}"

    print(f"Saved prediction to: {args.output_path}")
    print(f"Saved preview image to: {preview_path}")
    print(f"Preview slice index: {slice_index}")
    print(f"Predicted labels: {sorted(np.unique(restored_volume).tolist())}")


if __name__ == "__main__":
    main()
