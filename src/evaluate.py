"""Evaluate generated binary masks against the included manual annotations."""

from pathlib import Path
import csv

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi


ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data" / "metadata.csv"
PREDICTION_DIR = ROOT / "outputs" / "method_comparison"
OUTPUT_CSV = ROOT / "outputs" / "evaluation_summary.csv"
OUTPUT_FIGURE = ROOT / "outputs" / "evaluation_comparison.jpg"

METHODS = {
    "region_grow": "region growing + Otsu",
    "radial_active_contour": "radial active contour",
    "edge_snapped_free_contour": "edge-snapped free contour",
    "kmeans": "preprocessed k-means",
    "ellipse_level_set": "ellipse level-set prior",
}


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 0


def overlap_metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    intersection = np.logical_and(prediction, reference).sum()
    union = np.logical_or(prediction, reference).sum()
    prediction_area = prediction.sum()
    reference_area = reference.sum()
    dice = 2 * intersection / max(prediction_area + reference_area, 1)
    iou = intersection / max(union, 1)
    precision = intersection / max(prediction_area, 1)
    recall = intersection / max(reference_area, 1)
    area_error = abs(prediction_area - reference_area) / max(reference_area, 1) * 100
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "absolute_area_error_pct": float(area_error),
    }


def load_font(size: int):
    for path in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def comparison_tile(
    image: Image.Image,
    prediction: np.ndarray,
    reference: np.ndarray,
    title: str,
) -> Image.Image:
    gray = np.asarray(image.convert("L"))
    rgb = Image.fromarray(gray).convert("RGB")
    overlay = np.zeros((gray.shape[0], gray.shape[1], 4), dtype=np.uint8)

    reference_edge = np.logical_xor(reference, ndi.binary_erosion(reference))
    prediction_edge = np.logical_xor(prediction, ndi.binary_erosion(prediction))
    reference_edge = ndi.binary_dilation(reference_edge, iterations=2)
    prediction_edge = ndi.binary_dilation(prediction_edge, iterations=2)
    overlay[reference_edge] = (0, 220, 90, 255)
    overlay[prediction_edge] = (255, 90, 45, 255)

    rendered = Image.alpha_composite(rgb.convert("RGBA"), Image.fromarray(overlay, "RGBA")).convert("RGB")
    canvas = Image.new("RGB", (rendered.width, rendered.height + 48), "white")
    canvas.paste(rendered, (0, 0))
    draw = ImageDraw.Draw(canvas)
    scores = overlap_metrics(prediction, reference)
    draw.text((8, rendered.height + 5), title, fill="black", font=load_font(15))
    draw.text(
        (8, rendered.height + 26),
        f"Dice={scores['dice']:.3f}  IoU={scores['iou']:.3f}",
        fill="black",
        font=load_font(13),
    )
    return canvas


def save_comparison_figure(cases: list[dict[str, str]]) -> None:
    method_items = list(METHODS.items())
    rows = []
    for case in cases:
        image = Image.open(ROOT / case["image_path"])
        reference = load_mask(ROOT / case["manual_mask_path"])
        tiles = []
        for method_id, method_name in method_items:
            prediction = load_mask(PREDICTION_DIR / f"{case['case_id']}_{method_id}_mask.png")
            tiles.append(
                comparison_tile(
                    image,
                    prediction,
                    reference,
                    f"{case['case_id']} | {method_name}",
                )
            )
        rows.append(tiles)

    cell_width = max(tile.width for row in rows for tile in row)
    cell_height = max(tile.height for row in rows for tile in row)
    sheet = Image.new(
        "RGB",
        (cell_width * len(method_items), cell_height * len(rows)),
        (238, 238, 238),
    )
    for row_index, row in enumerate(rows):
        for column_index, tile in enumerate(row):
            sheet.paste(tile, (column_index * cell_width, row_index * cell_height))
    sheet.save(OUTPUT_FIGURE, quality=92)


def main() -> None:
    with METADATA.open(newline="", encoding="utf-8") as handle:
        cases = list(csv.DictReader(handle))

    rows = []
    for method_id, method_name in METHODS.items():
        per_case = []
        for case in cases:
            reference = load_mask(ROOT / case["manual_mask_path"])
            prediction_path = PREDICTION_DIR / f"{case['case_id']}_{method_id}_mask.png"
            if not prediction_path.exists():
                raise FileNotFoundError(
                    f"Missing {prediction_path}. Run `python src/compare_methods.py` first."
                )
            prediction = load_mask(prediction_path)
            per_case.append(overlap_metrics(prediction, reference))

        row = {"method": method_name}
        for key in per_case[0]:
            values = np.asarray([metrics[key] for metrics in per_case])
            row[f"mean_{key}"] = f"{values.mean():.4f}"
            row[f"std_{key}"] = f"{values.std():.4f}"
        rows.append(row)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    save_comparison_figure(cases)

    best = max(rows, key=lambda row: float(row["mean_dice"]))
    print(OUTPUT_CSV)
    print(OUTPUT_FIGURE)
    print(f"Best mean Dice: {best['method']} ({best['mean_dice']})")


if __name__ == "__main__":
    main()
