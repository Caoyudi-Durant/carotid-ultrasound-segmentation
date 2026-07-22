from pathlib import Path
import csv
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from kmeans import FRAME_SCALE, segment_kmeans


ROOT = Path(__file__).resolve().parents[1]
SOURCE_CSV = ROOT / "data" / "metadata.csv"
OUT_DIR = ROOT / "outputs" / "method_comparison"
DEPTH_CM = 2.4
MM_PER_PIXEL = DEPTH_CM * 10 / 512


def read_rows():
    with SOURCE_CSV.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def normalize01(x):
    x = x.astype(float)
    lo, hi = np.percentile(x, [2, 98])
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)


def crop_around(gray, cx, cy, pad=92):
    h, w = gray.shape
    x0 = max(0, int(round(cx)) - pad)
    x1 = min(w, int(round(cx)) + pad)
    y0 = max(0, int(round(cy)) - pad)
    y1 = min(h, int(round(cy)) + pad)
    return gray[y0:y1, x0:x1], x0, y0, cx - x0, cy - y0


def component_near_center(mask, cx, cy, min_area=160):
    labels, count = ndi.label(mask)
    if count == 0:
        return mask
    iy = int(np.clip(round(cy), 0, mask.shape[0] - 1))
    ix = int(np.clip(round(cx), 0, mask.shape[1] - 1))
    center_label = labels[iy, ix]
    if center_label:
        return labels == center_label

    best_label = None
    best_score = float("inf")
    for lab in range(1, count + 1):
        ys, xs = np.nonzero(labels == lab)
        if len(xs) < min_area:
            continue
        dist = math.hypot(float(xs.mean()) - cx, float(ys.mean()) - cy)
        score = dist - 0.004 * len(xs)
        if score < best_score:
            best_score = score
            best_label = lab
    return labels == best_label if best_label else mask


def otsu_threshold(values):
    hist, edges = np.histogram(values.ravel(), bins=128, range=(0, 1))
    prob = hist.astype(float) / max(hist.sum(), 1)
    omega = np.cumsum(prob)
    centers = (edges[:-1] + edges[1:]) / 2
    mu = np.cumsum(prob * centers)
    mu_t = mu[-1]
    sigma = (mu_t * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-9)
    return centers[int(np.nanargmax(sigma))]


def mask_region_grow(gray, cx, cy):
    crop, x0, y0, cx_l, cy_l = crop_around(gray, cx, cy)
    smooth = ndi.gaussian_filter(ndi.median_filter(crop.astype(float), 3), 1.3)
    img = normalize01(smooth)
    yy, xx = np.mgrid[0 : crop.shape[0], 0 : crop.shape[1]]
    dist = np.hypot(xx - cx_l, yy - cy_l)
    center_disk = dist <= 12
    seed_level = float(np.percentile(img[center_disk], 72))
    local_thr = max(seed_level + 0.16, otsu_threshold(img[dist < 82]) * 0.95)
    candidate = (img <= local_thr) & (dist <= 78)
    mask = component_near_center(candidate, cx_l, cy_l)
    mask = ndi.binary_closing(mask, structure=np.ones((7, 7)))
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3)))
    full = np.zeros_like(gray, dtype=bool)
    full[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]] = mask
    return full


def sample_bilinear(img, xs, ys):
    h, w = img.shape
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    wx = xs - x0
    wy = ys - y0
    return (
        img[y0, x0] * (1 - wx) * (1 - wy)
        + img[y0, x1] * wx * (1 - wy)
        + img[y1, x0] * (1 - wx) * wy
        + img[y1, x1] * wx * wy
    )


def radial_active_contour(gray, cx, cy, r_min=35, r_max=82):
    crop, x0, y0, cx_l, cy_l = crop_around(gray, cx, cy, pad=96)
    smooth = ndi.gaussian_filter(ndi.median_filter(crop.astype(float), 3), 1.6)
    img = normalize01(smooth)
    angles = np.linspace(0, 2 * math.pi, 256, endpoint=False)
    radii_grid = np.arange(r_min, r_max + 1)
    chosen = []

    for a in angles:
        xs = cx_l + radii_grid * math.cos(a)
        ys = cy_l + radii_grid * math.sin(a)
        prof = sample_bilinear(img, xs, ys)
        prof = ndi.gaussian_filter1d(prof, 1.0)
        grad = np.gradient(prof)
        inner = np.percentile(prof[:12], 60)
        outer = np.percentile(prof[-12:], 45)
        level = inner + 0.48 * max(outer - inner, 0.04)
        crossings = np.where(prof >= level)[0]
        if len(crossings):
            r_cross = float(radii_grid[crossings[0]])
        else:
            r_cross = float(radii_grid[int(np.argmax(grad))])
        r_grad = float(radii_grid[int(np.argmax(grad))])
        chosen.append(max(r_cross, 0.82 * r_grad + 0.18 * r_cross))

    radii = np.asarray(chosen, dtype=float)
    kernel = np.array([1, 2, 4, 2, 1], dtype=float)
    kernel /= kernel.sum()
    for _ in range(7):
        radii = np.convolve(np.r_[radii[-2:], radii, radii[:2]], kernel, mode="valid")
    med = np.median(radii)
    radii = np.clip(radii, med * 0.76, med * 1.24)
    for _ in range(4):
        radii = np.convolve(np.r_[radii[-2:], radii, radii[:2]], kernel, mode="valid")

    points = [(cx_l + r * math.cos(a), cy_l + r * math.sin(a)) for a, r in zip(angles, radii)]
    mask_img = Image.new("L", (crop.shape[1], crop.shape[0]), 0)
    ImageDraw.Draw(mask_img).polygon(points, fill=255)
    mask = np.array(mask_img) > 0
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_closing(mask, structure=np.ones((5, 5)))
    full = np.zeros_like(gray, dtype=bool)
    full[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]] = mask
    return full


def edge_snapped_free_contour(gray, cx, cy, r_min=24, r_max=92):
    crop, x0, y0, cx_l, cy_l = crop_around(gray, cx, cy, pad=104)
    smooth = ndi.gaussian_filter(ndi.median_filter(crop.astype(float), 3), 1.1)
    img = normalize01(smooth)
    yy, xx = np.mgrid[0 : crop.shape[0], 0 : crop.shape[1]]
    dist = np.hypot(xx - cx_l, yy - cy_l)
    local_thr = otsu_threshold(img[dist < r_max])
    center_thr = np.percentile(img[dist < 14], 80)
    dark_thr = max(local_thr * 0.98, center_thr + 0.14)

    angles = np.linspace(0, 2 * math.pi, 320, endpoint=False)
    radii_grid = np.arange(r_min, r_max + 1)
    radii = []
    for a in angles:
        xs = cx_l + radii_grid * math.cos(a)
        ys = cy_l + radii_grid * math.sin(a)
        prof = ndi.gaussian_filter1d(sample_bilinear(img, xs, ys), 0.8)
        grad = np.gradient(prof)

        dark = prof <= dark_thr
        dark[:4] = True
        exit_candidates = np.where((dark[:-1]) & (~dark[1:]))[0]
        if len(exit_candidates):
            edge_idx = int(exit_candidates[-1])
        else:
            edge_idx = int(np.argmax(grad))

        grad_idx = int(np.argmax(grad))
        edge_r = float(radii_grid[edge_idx])
        grad_r = float(radii_grid[grad_idx])
        # Prefer the outer dark-to-bright transition, but let a strong local wall
        # gradient pull the contour inward if thresholding leaked into shadow.
        if abs(grad_r - edge_r) < 18:
            radii.append(0.72 * edge_r + 0.28 * grad_r)
        else:
            radii.append(grad_r)

    radii = np.asarray(radii, dtype=float)
    med = np.median(radii)
    radii = np.clip(radii, med * 0.74, med * 1.24)
    kernel = np.array([1, 2, 3, 2, 1], dtype=float)
    kernel /= kernel.sum()
    for _ in range(6):
        radii = np.convolve(np.r_[radii[-2:], radii, radii[:2]], kernel, mode="valid")

    points = [(cx_l + r * math.cos(a), cy_l + r * math.sin(a)) for a, r in zip(angles, radii)]
    mask_img = Image.new("L", (crop.shape[1], crop.shape[0]), 0)
    ImageDraw.Draw(mask_img).polygon(points, fill=255)
    mask = np.array(mask_img) > 0
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_closing(mask, structure=np.ones((3, 3)))
    full = np.zeros_like(gray, dtype=bool)
    full[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]] = mask
    return full


def elliptical_level_set(gray, cx, cy):
    # Robust oval prior: useful for carotid cross-sections when low-contrast wall
    # transition makes pure thresholding under-segment the lumen.
    base = radial_active_contour(gray, cx, cy, r_min=38, r_max=86)
    ys, xs = np.nonzero(base)
    if len(xs) < 200:
        return base
    cx2 = xs.mean()
    cy2 = ys.mean()
    coords = np.column_stack([xs.astype(float) - cx2, ys.astype(float) - cy2])
    cov = np.cov(coords, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    major = 2.18 * math.sqrt(max(evals[0], 1))
    minor = 2.18 * math.sqrt(max(evals[1], 1))
    yy, xx = np.mgrid[0 : gray.shape[0], 0 : gray.shape[1]]
    rel = np.column_stack([(xx.ravel() - cx2), (yy.ravel() - cy2)]).astype(float)
    rot = rel @ evecs.astype(float)
    ellipse = ((rot[:, 0] / major) ** 2 + (rot[:, 1] / minor) ** 2 <= 1).reshape(gray.shape)
    return ndi.binary_fill_holes(ellipse)


def metrics(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return {"area_px2": 0, "equivalent_diameter_mm": 0.0, "perimeter_px": 0.0}
    area = int(mask.sum())
    padded = np.pad(mask.astype(np.int16), 1)
    perimeter = float(np.abs(np.diff(padded, axis=0)).sum() + np.abs(np.diff(padded, axis=1)).sum())
    eqd = math.sqrt(4 * area / math.pi) * MM_PER_PIXEL
    return {"area_px2": area, "equivalent_diameter_mm": eqd, "perimeter_px": perimeter}


def draw_overlay(gray, mask, label, color, line_width=2):
    rgb = Image.fromarray(gray).convert("RGB")
    overlay_arr = np.zeros((gray.shape[0], gray.shape[1], 4), dtype=np.uint8)
    boundary = np.logical_xor(mask, ndi.binary_erosion(mask))
    outer_boundary = ndi.binary_dilation(boundary, iterations=line_width + 1)
    thick_boundary = ndi.binary_dilation(boundary, iterations=line_width)
    overlay_arr[outer_boundary, :3] = (20, 20, 20)
    overlay_arr[outer_boundary, 3] = 190
    overlay_arr[thick_boundary, :3] = color
    overlay_arr[thick_boundary, 3] = 255
    overlay = Image.fromarray(overlay_arr, "RGBA")
    out = Image.alpha_composite(rgb.convert("RGBA"), overlay).convert("RGB")
    canvas = Image.new("RGB", (out.width, out.height + 46), "white")
    canvas.paste(out, (0, 0))
    cd = ImageDraw.Draw(canvas)
    m = metrics(mask)
    cd.text((8, out.height + 6), label, fill=(0, 0, 0))
    cd.text((8, out.height + 25), f"Area={m['area_px2']} px^2, EqD={m['equivalent_diameter_mm']:.2f} mm", fill=(0, 0, 0))
    return canvas


def load_font(size):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def contact_sheet(images, cols):
    cell_w = max(im.width for im in images)
    cell_h = max(im.height for im in images)
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGB", (cell_w * cols, cell_h * rows), (238, 238, 238))
    for i, im in enumerate(images):
        sheet.paste(im, ((i % cols) * cell_w, (i // cols) * cell_h))
    return sheet


def labeled_method_sheet(method_tiles, rows, method_specs):
    cols = len(method_specs)
    cell_w = max(tile.width for tiles in method_tiles for tile in tiles)
    cell_h = max(tile.height for tiles in method_tiles for tile in tiles)
    left_w = 230
    header_h = 72
    sheet = Image.new(
        "RGB",
        (left_w + cell_w * cols, header_h + cell_h * len(rows)),
        (245, 245, 245),
    )
    draw = ImageDraw.Draw(sheet)
    title_font = load_font(22)
    row_font = load_font(18)
    small_font = load_font(15)

    for j, (_, label, color, _) in enumerate(method_specs):
        x = left_w + j * cell_w
        draw.rectangle((x, 0, x + cell_w, header_h), fill=(255, 255, 255))
        draw.line((x, header_h - 6, x + cell_w, header_h - 6), fill=color, width=5)
        draw.text((x + 10, 12), label, fill=(0, 0, 0), font=title_font)

    draw.text((12, 12), "Image / parameters", fill=(0, 0, 0), font=title_font)

    for i, (row, tiles) in enumerate(zip(rows, method_tiles)):
        y = header_h + i * cell_h
        draw.rectangle((0, y, left_w, y + cell_h), fill=(255, 255, 255))
        draw.text((12, y + 18), row["case_id"], fill=(0, 0, 0), font=row_font)
        draw.text(
            (12, y + 48),
            f"Gain={row['gain']}  DR={row['dynamic_range']}",
            fill=(0, 0, 0),
            font=small_font,
        )
        for j, tile in enumerate(tiles):
            sheet.paste(tile, (left_w + j * cell_w, y))
    return sheet


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_rows()
    method_specs = [
        ("region_grow", "region growing + Otsu", (0, 170, 185), mask_region_grow),
        ("radial_active_contour", "radial active contour", (255, 180, 0), radial_active_contour),
        ("edge_snapped_free_contour", "edge-snapped free contour", (255, 255, 255), edge_snapped_free_contour),
        ("kmeans", "preprocessed k-means", (70, 220, 80), segment_kmeans),
        ("ellipse_level_set", "ellipse level-set prior", (255, 70, 80), elliptical_level_set),
    ]

    all_tiles = []
    method_tiles_by_row = []
    radial_tiles = []
    ellipse_tiles = []
    free_tiles = []
    records = []
    for row in rows:
        case_id = row["case_id"]
        gray = np.array(Image.open(ROOT / row["image_path"]).convert("L"))
        cx = float(row["center_x_px"])
        cy = float(row["center_y_px"])
        row_tiles = []
        for method_id, label, color, fn in method_specs:
            if method_id == "kmeans":
                mask = fn(gray, cx, cy, FRAME_SCALE.get(case_id, (1.0, 1.0)))
            else:
                mask = fn(gray, cx, cy)
            m = metrics(mask)
            safe = case_id
            mask_path = OUT_DIR / f"{safe}_{method_id}_mask.png"
            overlay_path = OUT_DIR / f"{safe}_{method_id}_overlay.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
            title = f"{case_id} | {label}"
            tile = draw_overlay(gray, mask, title, color)
            tile.save(overlay_path)
            all_tiles.append(tile)
            row_tiles.append(tile)
            if method_id == "radial_active_contour":
                radial_tiles.append(tile)
            if method_id == "ellipse_level_set":
                ellipse_tiles.append(tile)
            if method_id == "edge_snapped_free_contour":
                free_tiles.append(tile)
            records.append({
                "case_id": case_id,
                "image_path": row["image_path"],
                "gain": row["gain"],
                "dynamic_range": row["dynamic_range"],
                "method": label,
                "estimated_mm_per_pixel": f"{MM_PER_PIXEL:.6f}",
                **{k: f"{v:.3f}" if isinstance(v, float) else v for k, v in m.items()},
                "mask_path": str(mask_path.relative_to(ROOT)),
                "overlay_path": str(overlay_path.relative_to(ROOT)),
            })
        method_tiles_by_row.append(row_tiles)

    compare_path = OUT_DIR / "classical_methods_comparison_sheet.jpg"
    contact_sheet(all_tiles, cols=5).save(compare_path, quality=95)
    labeled_compare_path = OUT_DIR / "classical_methods_comparison_labeled.jpg"
    labeled_method_sheet(method_tiles_by_row, rows, method_specs).save(labeled_compare_path, quality=95)
    radial_path = OUT_DIR / "radial_active_contour_contact_sheet.jpg"
    contact_sheet(radial_tiles, cols=2).save(radial_path, quality=95)
    ellipse_path = OUT_DIR / "ellipse_level_set_contact_sheet.jpg"
    contact_sheet(ellipse_tiles, cols=2).save(ellipse_path, quality=95)
    free_path = OUT_DIR / "edge_snapped_free_contour_contact_sheet.jpg"
    contact_sheet(free_tiles, cols=2).save(free_path, quality=95)
    csv_path = OUT_DIR / "classical_methods_measurements.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(compare_path)
    print(labeled_compare_path)
    print(radial_path)
    print(ellipse_path)
    print(free_path)
    print(csv_path)


if __name__ == "__main__":
    main()
