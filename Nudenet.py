import ast
import math
import os
import cv2
import numpy as np
import torch

import folder_paths
from .utils import (
    CENSOR_SCALES,
    CENSOR_SHAPES,
    DEFAULT_CENSOR_SCALE,
    DEFAULT_CENSOR_SHAPE,
    ModelLoader,
    censor_shape_mask,
    normalize_censor_scale,
    normalize_censor_shape,
    overlay,
    pixelate,
)

if "Nudenet" not in folder_paths.folder_names_and_paths:
    current_paths = [os.path.join(folder_paths.models_dir, "Nudenet")]
else:
    current_paths, _ = folder_paths.folder_names_and_paths["Nudenet"]
folder_paths.supported_pt_extensions.update({".onnx"})
folder_paths.folder_names_and_paths["Nudenet"] = (
    current_paths,
    folder_paths.supported_pt_extensions,
)

CENSOR_METHODS = [
    "pixelate",
    "blur",
    "gaussian_blur",
    "image",
]

CLASSIDS_LABELS_MAPPING = {
    0: "FEMALE_GENITALIA_COVERED",
    1: "FACE_FEMALE",
    2: "BUTTOCKS_EXPOSED",
    3: "FEMALE_BREAST_EXPOSED",
    4: "FEMALE_GENITALIA_EXPOSED",
    5: "MALE_BREAST_EXPOSED",
    6: "ANUS_EXPOSED",
    7: "FEET_EXPOSED",
    8: "BELLY_COVERED",
    9: "FEET_COVERED",
    10: "ARMPITS_COVERED",
    11: "ARMPITS_EXPOSED",
    12: "FACE_MALE",
    13: "BELLY_EXPOSED",
    14: "MALE_GENITALIA_EXPOSED",
    15: "ANUS_COVERED",
    16: "FEMALE_BREAST_COVERED",
    17: "BUTTOCKS_COVERED",
}

LABELS_CLASSIDS_MAPPING = labels_classids_mapping = {
    label: class_id for class_id, label in CLASSIDS_LABELS_MAPPING.items()
}

# NudeNet-compatible models do not all have the same classes or class order.
# This is the fallback layout of hs-real-y11n-640-fp32.onnx, which has 16
# classes; its exact names are normally read from the ONNX "names" metadata.
HS_CLASSIDS_LABELS_MAPPING = {
    0: "FEMALE_FACE",
    1: "MALE_FACE",
    2: "FEMALE_GENITALIA_COVERED",
    3: "FEMALE_GENITALIA_EXPOSED",
    4: "BUTTOCKS_COVERED",
    5: "BUTTOCKS_EXPOSED",
    6: "FEMALE_BREAST_COVERED",
    7: "FEMALE_BREAST_EXPOSED",
    8: "MALE_BREAST_EXPOSED",
    9: "ARMPITS_EXPOSED",
    10: "BELLY_EXPOSED",
    11: "MALE_GENITALIA_EXPOSED",
    12: "ANUS_EXPOSED",
    13: "FEET_COVERED",
    14: "FEET_EXPOSED",
    15: "EYE",
}


def _normalize_label_name(label):
    """Normalize label spelling so FACE_FEMALE and FEMALE_FACE match."""
    parts = [
        part
        for part in str(label).strip().upper().replace("-", "_").replace(" ", "_").split("_")
        if part
    ]
    return "_".join(sorted(parts))


def _fallback_class_names(num_classes):
    if num_classes == len(CLASSIDS_LABELS_MAPPING):
        return dict(CLASSIDS_LABELS_MAPPING)
    if num_classes == len(HS_CLASSIDS_LABELS_MAPPING):
        return dict(HS_CLASSIDS_LABELS_MAPPING)
    return {class_id: "CLASS_%d" % class_id for class_id in range(num_classes)}


def _read_class_names_from_model(session):
    """Read the class_id -> label mapping stored in the ONNX model metadata."""
    try:
        metadata = session.get_modelmeta().custom_metadata_map
    except Exception:
        return {}
    raw_names = metadata.get("names") if metadata else None
    if not raw_names:
        return {}
    try:
        parsed = ast.literal_eval(raw_names)
    except (SyntaxError, ValueError):
        return {}
    if not isinstance(parsed, dict):
        return {}
    class_names = {}
    for key, value in parsed.items():
        try:
            class_id = int(key)
        except (TypeError, ValueError):
            return {}
        class_names[class_id] = str(value)
    if set(class_names) != set(range(len(class_names))):
        return {}
    return class_names


def _resolve_class_names(session):
    class_names = _read_class_names_from_model(session)
    outputs = session.get_outputs()
    output_shape = (outputs[0].shape or ()) if outputs else ()
    num_classes = None
    if len(output_shape) == 3 and isinstance(output_shape[1], int) and output_shape[1] > 4:
        num_classes = output_shape[1] - 4
    if num_classes is None and class_names:
        num_classes = len(class_names)
    if num_classes is None:
        raise ValueError("Unable to determine the number of classes from the Nudenet ONNX model.")
    if len(class_names) != num_classes:
        class_names = _fallback_class_names(num_classes)
    return class_names


def _resolve_ignored_class_ids(nudenet_model, filtered_labels):
    """Translate Filtered Labels' NudeNet-v3 class ids into model-local class ids.

    Filtered Labels uses the 18-class NudeNet-v3 ids, but models can have a
    different class count and a different order. Match them by label name and
    return every model class id that must not be censored, including classes
    the model has but Filtered Labels does not expose (for example EYE).
    """
    class_names = nudenet_model.get("class_names") or {}
    class_names = {int(key): str(value) for key, value in class_names.items()}
    num_classes = int(nudenet_model.get("num_classes") or len(class_names))
    if not class_names and num_classes > 0:
        class_names = _fallback_class_names(num_classes)

    if isinstance(filtered_labels, (str, int)):
        filtered_labels = [filtered_labels]
    disabled_names = set()
    for item in filtered_labels or []:
        if isinstance(item, str):
            try:
                item = int(item)
            except ValueError:
                disabled_names.add(_normalize_label_name(item))
                continue
        try:
            class_id = int(item)
        except (TypeError, ValueError):
            continue
        label = CLASSIDS_LABELS_MAPPING.get(class_id)
        if label is not None:
            disabled_names.add(_normalize_label_name(label))

    enabled_names = {
        _normalize_label_name(label)
        for class_id, label in CLASSIDS_LABELS_MAPPING.items()
        if _normalize_label_name(label) not in disabled_names
    }
    name_to_model_id = {
        _normalize_label_name(label): class_id
        for class_id, label in class_names.items()
    }
    enabled_model_ids = {
        name_to_model_id[name] for name in enabled_names if name in name_to_model_id
    }
    return [class_id for class_id in range(num_classes) if class_id not in enabled_model_ids]


BLOCK_COUNT_BEHAVIOURS = [
    "fixed",
    "fewer_when_small",
    "fewer_when_large"
]


def read_image(img, target_size=320):
    assert isinstance(img, np.ndarray)

    img_height, img_width = img.shape[:2]
    img = img[:, :, :3]  # ComfyUI images are already RGB, which the model expects
    aspect = img_width / img_height

    if img_height > img_width:
        new_height = target_size
        new_width = int(round(target_size * aspect))
    else:
        new_width = target_size
        new_height = int(round(target_size / aspect))

    resize_factor = math.sqrt(
        (img_width**2 + img_height**2) / (new_width**2 + new_height**2)
    )
    img = cv2.resize(img, (new_width, new_height))

    pad_x = target_size - new_width
    pad_y = target_size - new_height
    pad_top = pad_y // 2
    pad_bottom = pad_y - pad_top
    pad_left = pad_x // 2
    pad_right = pad_x - pad_left

    img = cv2.copyMakeBorder(
        img,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=[0, 0, 0],
    )
    img = cv2.resize(img, (target_size, target_size))

    image_data = img.astype("float32")
    image_data = np.transpose(img, (2, 0, 1))
    image_data = np.expand_dims(image_data, axis=0)
    return image_data, resize_factor, pad_left, pad_top


def postprocess(output, resize_factor, pad_left, pad_top, min_score, ignored_class_ids):
    outputs = np.transpose(np.squeeze(output[0])).copy()
    # erase switched-off labels first, so they cannot hide or suppress a censored one
    num_classes = max(outputs.shape[1] - 4, 0)
    ignored_columns = [4 + i for i in ignored_class_ids if 0 <= i < num_classes]
    if ignored_columns:
        outputs[:, ignored_columns] = -1
    rows = outputs.shape[0]
    boxes = []
    scores = []
    class_ids = []
    for i in range(rows):
        classes_scores = outputs[i][4:]
        max_score = np.amax(classes_scores)
        if max_score >= min_score:
            class_id = np.argmax(classes_scores)
            x, y, w, h = outputs[i][0], outputs[i][1], outputs[i][2], outputs[i][3]
            left = int(round((x - w * 0.5 - pad_left) * resize_factor))
            top = int(round((y - h * 0.5 - pad_top) * resize_factor))
            right = left + int(round(w * resize_factor))
            bottom = top + int(round(h * resize_factor))
            left, top = max(left, 0), max(top, 0)
            width, height = right - left, bottom - top
            if width <= 0 or height <= 0:
                continue
            class_ids.append(class_id)
            scores.append(max_score)
            boxes.append([left, top, width, height])
    # scores are already filtered by min_score above
    indices = cv2.dnn.NMSBoxes(boxes, scores, 0.0, 0.45)
    return [
        {
            "id": class_ids[i],
            "score": round(float(scores[i]), 2),
            "box": boxes[i],
        }
        for i in indices
    ]


def nudenet_execute(
    nudenet_model: ModelLoader,
    input_images: torch.Tensor,
    censor_method: str,
    filtered_labels: list,
    min_score: float,
    blocks: float,
    block_count_scaling: str,
    overlay_image: torch.Tensor,
    overlay_strength: float,
    alpha_mask: torch.Tensor,
    censor_shape: str = DEFAULT_CENSOR_SHAPE,
    censor_scale: str = DEFAULT_CENSOR_SCALE,
):
    input_images = input_images.clone()

    assert isinstance(input_images, torch.Tensor), "input_images must be a torch.Tensor but got %s" % type(input_images)
    assert input_images.dim() == 4, "input_images must be a 4D tensor but got %s" % input_images.dim()

    batch_size = input_images.shape[0]
    output_images = []
    output_masks = []
    ignored_class_ids = _resolve_ignored_class_ids(nudenet_model, filtered_labels)
    censor_shape = normalize_censor_shape(censor_shape)
    censor_scale = normalize_censor_scale(censor_scale)

    if censor_method == "image":
        assert overlay_image is not None, "overlay_image must be provided"
        assert alpha_mask is not None, "alpha_mask must be provided"
        assert isinstance(overlay_image, torch.Tensor), "overlay_image must be a torch.Tensor"
        assert isinstance(alpha_mask, torch.Tensor), "alpha_mask must be a torch.Tensor"
        assert overlay_image.dim() == 4, "overlay_image must be a 4D tensor"

        overlay_image = overlay_image[0].cpu().numpy()
        alpha_mask = alpha_mask.reshape((-1, *alpha_mask.shape[-2:]))[0].cpu().numpy()

    
    for i in range(batch_size):
        image = input_images[i].cpu().numpy()
        preprocessed_image, resize_factor, pad_left, pad_top = read_image(
            image, nudenet_model["input_width"]
        )
        outputs = nudenet_model["session"].run(
            None, {nudenet_model["input_name"]: preprocessed_image}
        )
        censored = postprocess(
            outputs, resize_factor, pad_left, pad_top, min_score, ignored_class_ids
        )
        mask = np.zeros(image.shape[:2], dtype=np.float32)
    
        for d in censored:        
            box = d["box"]
            x, y, w, h = box[0], box[1], box[2], box[3]
            if censor_scale != 1.0:
                center_x = x + w / 2.0
                center_y = y + h / 2.0
                w = max(1, int(round(w * censor_scale)))
                h = max(1, int(round(h * censor_scale)))
                x = int(round(center_x - w / 2.0))
                y = int(round(center_y - h / 2.0))

            # Clamp the scaled box to the image. The full box size is still used
            # for the shape mask so shapes stay centred and are simply cropped
            # at the image edges.
            x0, y0 = max(x, 0), max(y, 0)
            x1 = min(x + w, image.shape[1])
            y1 = min(y + h, image.shape[0])
            if x1 <= x0 or y1 <= y0:
                continue
            vis_w, vis_h = x1 - x0, y1 - y0
            area = image[y0:y1, x0:x1]
            
            scaled_blocks = blocks
            if block_count_scaling != "fixed" and censor_method == "pixelate":
                d_pct = min(1.0, max(vis_h / image.shape[0], vis_w / image.shape[1]))
                if block_count_scaling == "fewer_when_large":
                    scaled_blocks = int(blocks + d_pct * (1 - blocks)) 
                else: # elif block_count_scaling == "fewer_when_small"
                    scaled_blocks = int(1 + d_pct * (blocks - 1)) 
            
            if censor_method == "pixelate":
                patched = pixelate(area.copy(), blocks=scaled_blocks)
            elif censor_method == "blur":
                patched = cv2.blur(area, (scaled_blocks, scaled_blocks))
            elif censor_method == "gaussian_blur":
                patched = cv2.GaussianBlur(area, (vis_h | 1, vis_h | 1), 0)
            elif censor_method == "image":
                pasty = cv2.resize(overlay_image, (vis_w, vis_h))
                pasty_mask = cv2.resize(alpha_mask, (vis_w, vis_h))
                patched = overlay(
                    area.copy(), pasty, pasty_mask, 0, 0, overlay_strength
                )
            else:
                continue

            shape_mask = censor_shape_mask(
                censor_shape,
                w,
                h,
                offset_x=x0 - x,
                offset_y=y0 - y,
                out_width=vis_w,
                out_height=vis_h,
            )
            if shape_mask is not None and not shape_mask.any():
                continue
            region = image[y0:y1, x0:x1]
            mask_region = mask[y0:y1, x0:x1]
            if shape_mask is None:
                region[...] = patched
                mask_region[...] = 1.0
            else:
                region[shape_mask] = patched[shape_mask]
                mask_region[shape_mask] = 1.0
            
        output_images.append(torch.from_numpy(image).unsqueeze(0))
        output_masks.append(torch.from_numpy(mask).unsqueeze(0))

    return torch.cat(output_images, dim=0), torch.cat(output_masks, dim=0)


class ApplyNudenet:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "nudenet_model": ("NUDENET_MODEL",),
                "image": ("IMAGE",),
                "censor_method": (CENSOR_METHODS,),
                "filtered_labels": ("FILTERED_LABELS",),
            },
            "optional": {
                # Kept optional for backwards compatibility with old API prompts;
                # it is still rendered as a normal widget between censor_method
                # and min_score because required widgets are listed first.
                "censor_shape": (
                    CENSOR_SHAPES,
                    {
                        "default": DEFAULT_CENSOR_SHAPE,
                        "tooltip": "被遮挡区域的整体形状：方形遮挡整个检测框，其他形状只遮挡形状内部。",
                    },
                ),
                "censor_scale": (
                    CENSOR_SCALES,
                    {
                        "default": DEFAULT_CENSOR_SCALE,
                        "tooltip": "遮挡区域形状的缩放倍率，以检测框中心为基准（0.1–4.0，默认 1.0，即 1 倍）。",
                    },
                ),
                "min_score": (
                    "FLOAT",
                    {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "blocks": ("INT", {"default": 3, "min": 1, "max": 100, "step": 1}),
                "block_count_scaling": (BLOCK_COUNT_BEHAVIOURS, {"tooltip": "Scale block count by censor area. Only affects pixelate censor."}),
                "overlay_image": ("IMAGE",),
                "overlay_strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1},
                ),
                "alpha_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("IMAGE", "censor_mask")
    FUNCTION = "apply_nudenet"
    CATEGORY = "Nudenet"

    def apply_nudenet(
        self,
        nudenet_model,
        image,
        filtered_labels,
        censor_method,
        min_score=0.2,
        blocks=3,
        block_count_scaling="fixed",
        overlay_image: torch.Tensor = None,
        overlay_strength: float = 1.0,
        alpha_mask: torch.Tensor = None,
        censor_shape: str = DEFAULT_CENSOR_SHAPE,
        censor_scale: str = DEFAULT_CENSOR_SCALE,
    ):  
        output_image, censor_mask = nudenet_execute(
            nudenet_model=nudenet_model,
            input_images=image,
            censor_method=censor_method,
            filtered_labels=filtered_labels,
            min_score=min_score,
            blocks=blocks,
            block_count_scaling=block_count_scaling,
            overlay_image=overlay_image,
            overlay_strength=overlay_strength,
            alpha_mask=alpha_mask,
            censor_shape=censor_shape,
            censor_scale=censor_scale,
        )
        return (output_image, censor_mask)


class FilteredLabel:

    @classmethod
    def INPUT_TYPES(cls):
        """
        Define the input types dynamically based on LABELS_MAPPING.

        Returns:
            dict: A dictionary of required input types with default values.
        """
        return {
            "required": {
                key: ("BOOLEAN", {"default": True})
                for key in LABELS_CLASSIDS_MAPPING.keys()
            }
        }

    RETURN_TYPES = ("FILTERED_LABELS",)
    FUNCTION = "filter_labels"
    CATEGORY = "Nudenet"

    def filter_labels(self, *args, **kwags):
        white_list_class_ids = []
        for label, is_filter in kwags.items():
            if not is_filter:
                white_list_class_ids.append(LABELS_CLASSIDS_MAPPING[label])
        return (white_list_class_ids,)


class NudenetModelLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": (folder_paths.get_filename_list("Nudenet"),),
            }
        }

    RETURN_TYPES = ("NUDENET_MODEL",)
    FUNCTION = "load_model"
    CATEGORY = "Nudenet"

    def load_model(self, model, providers="CPU"):
        import onnxruntime
        from onnxruntime.capi import _pybind_state as C

        self.session = onnxruntime.InferenceSession(
            folder_paths.get_full_path("Nudenet", model), providers=C.get_available_providers()
        )
        model_inputs = self.session.get_inputs()
        self.input_width = model_inputs[0].shape[2]
        self.input_height = model_inputs[0].shape[3]
        self.input_name = model_inputs[0].name
        class_names = _resolve_class_names(self.session)

        return (
            ModelLoader(
                session=self.session,
                input_width=self.input_width,
                input_height=self.input_height,
                input_name=self.input_name,
                num_classes=len(class_names),
                class_names=class_names,
            ),
        )


"""
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 Register
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""
NODE_CLASS_MAPPINGS = {
    # Main Apply Nodes
    "ApplyNudenet": ApplyNudenet,
    # Loaders
    "NudenetModelLoader": NudenetModelLoader,
    # Helpers
    "FilterdLabel": FilteredLabel,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    # Main Apply Nodes
    "ApplyNudenet": "Apply Nudenet",
    # Loaders
    "NudenetModelLoader": "Nudenet Model Loader",
    # Helpers
    "FilterdLabel": "Filtered Labels",
}
