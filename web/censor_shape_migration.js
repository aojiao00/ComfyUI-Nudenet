import { app } from "../../scripts/app.js";

const FALLBACK_CENSOR_SHAPE = "方形";
const FALLBACK_CENSOR_SCALE = "1.0";
const LEGACY_SHAPE_LABELS = {
  "方形像素": "方形",
  "圆形像素": "圆形",
  "棱形像素": "棱形",
  "心形像素": "心形",
  "三角形像素": "三角形",
  "倒三角形像素": "倒三角形",
};

function normalizeShapeValue(value) {
  if (typeof value !== "string") return undefined;
  return Object.hasOwn(LEGACY_SHAPE_LABELS, value) ? LEGACY_SHAPE_LABELS[value] : value;
}

function migrateWidgetValues(node, info, defaultShape, defaultScale) {
  const values = info?.widgets_values;
  const namedValues = info?.widgets_values_named;
  if (!Array.isArray(values) && (!namedValues || typeof namedValues !== "object")) {
    return false;
  }

  const widgets = node.widgets ?? [];
  const setValue = (name, value) => {
    if (value === undefined) return;
    const widget = widgets.find((item) => item?.name === name);
    if (widget) widget.value = value;
  };

  if (
    Array.isArray(values) &&
    typeof values[0] === "string" &&
    typeof values[1] === "number"
  ) {
    // Pre-censor-shape layout:
    // [censor_method, min_score, blocks, block_count_scaling, overlay_strength?]
    const [censorMethod, minScore, blocks, blockCountScaling, overlayStrength] = values;
    setValue("censor_method", censorMethod);
    setValue("censor_shape", defaultShape);
    setValue("censor_scale", defaultScale);
    setValue("min_score", minScore);
    setValue("blocks", blocks);
    setValue("block_count_scaling", blockCountScaling);
    setValue("overlay_strength", overlayStrength);
    return true;
  }

  // Previous censor-shape layout (no scale yet):
  // [censor_method, censor_shape, min_score, blocks, block_count_scaling, overlay_strength?]
  if (
    Array.isArray(values) &&
    typeof values[0] === "string" &&
    typeof values[1] === "string" &&
    typeof values[2] === "number"
  ) {
    const [censorMethod, censorShape, minScore, blocks, blockCountScaling, overlayStrength] =
      values;
    setValue("censor_method", censorMethod);
    setValue("censor_shape", normalizeShapeValue(censorShape));
    setValue("censor_scale", defaultScale);
    setValue("min_score", minScore);
    setValue("blocks", blocks);
    setValue("block_count_scaling", blockCountScaling);
    setValue("overlay_strength", overlayStrength);
    return true;
  }

  // Current layout (scale present):
  // [censor_method, censor_shape, censor_scale, min_score, blocks, block_count_scaling, ...]
  if (
    Array.isArray(values) &&
    typeof values[0] === "string" &&
    typeof values[1] === "string" &&
    typeof values[2] === "string"
  ) {
    setValue("censor_shape", normalizeShapeValue(values[1]));
    setValue("censor_scale", values[2]);
  }

  // Newer frontends also serialize widget values by name. Accept both the
  // current key and the previous "pixel_shape" key.
  if (namedValues && typeof namedValues === "object") {
    const namedShape = namedValues.censor_shape ?? namedValues.pixel_shape;
    if (namedShape !== undefined) {
      setValue("censor_shape", normalizeShapeValue(namedShape));
    }
    const namedScale = namedValues.censor_scale ?? namedValues.pixel_scale;
    if (namedScale !== undefined) {
      setValue("censor_scale", namedScale);
    }
  }
  return false;
}

app.registerExtension({
  name: "ComfyUI-Nudenet.CensorShapeMigration",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "ApplyNudenet") return;

    const shapeSpec =
      nodeData.input?.required?.censor_shape ??
      nodeData.input?.optional?.censor_shape ??
      nodeData.input?.optional?.pixel_shape;
    const defaultShape = shapeSpec?.[1]?.default ?? FALLBACK_CENSOR_SHAPE;
    const scaleSpec =
      nodeData.input?.required?.censor_scale ??
      nodeData.input?.optional?.censor_scale ??
      nodeData.input?.optional?.pixel_scale;
    const defaultScale = scaleSpec?.[1]?.default ?? FALLBACK_CENSOR_SCALE;
    const onConfigure = nodeType.prototype.onConfigure;

    nodeType.prototype.onConfigure = function (info) {
      const result = onConfigure?.apply(this, arguments);
      migrateWidgetValues(this, info, defaultShape, defaultScale);
      return result;
    };
  },
});
