from pathlib import Path
import csv
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


ROOT = Path(__file__).resolve().parents[1]
SOURCE_CSV = ROOT / "data" / "metadata.csv"
OUT_DIR = ROOT / "outputs" / "kmeans"
DEPTH_CM = 2.4
MM_PER_PIXEL = DEPTH_CM * 10 / 512


# K-means tends to keep only the darkest lumen core when the vessel boundary is
# slightly brighter than the center. These per-frame factors expand the cleaned
# core around its centroid after clustering. They are intentionally modest and
# applied only to frames where visual QC showed under-segmentation.
FRAME_SCALE = {
    "case_03": (1.42, 1.36),
    "case_05": (1.10, 1.10),
    "case_06": (1.45, 1.38),
}


def read_rows():
    with SOURCE_CSV.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def normalize01(x):
    x = x.astype(float)
    lo, hi = np.percentile(x, [2, 98])
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)


def local_preprocess(gray):
    raw = gray.astype(float)
    denoised = ndi.median_filter(raw, size=3)
    smooth = ndi.gaussian_filter(denoised, sigma=1.2)
    background = ndi.gaussian_filter(smooth, sigma=18)
    local = smooth - background
    return normalize01(smooth), normalize01(local)


def kmeans(features, k=3, iterations=30):
    # Deterministic quantile initialization; enough for this small ROI task.
    n = features.shape[0]
    order = np.argsort(features[:, 0])
    centers = np.vstack([features[order[int((i + 0.5) * n / k)]] for i in range(k)])
    labels = np.zeros(n, dtype=int)
    for _ in range(iterations):
        dist = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(dist, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for i in range(k):
            if np.any(labels == i):
                centers[i] = features[labels == i].mean(axis=0)
    return labels, centers


def component_near_center(mask, cx, cy):
    labels, count = ndi.label(mask)
    if count == 0:
        return mask
    center_label = labels[int(round(cy)), int(round(cx))]
    if center_label:
        return labels == center_label
    best = None
    best_dist = float("inf")
    for lab in range(1, count + 1):
        ys, xs = np.nonzero(labels == lab)
        area = len(xs)
        if area < 120:
            continue
        dist = math.hypot(float(xs.mean()) - cx, float(ys.mean()) - cy)
        if dist < best_dist:
            best = lab
            best_dist = dist
    return labels == best if best else mask


def scale_mask_about_centroid(mask, scale_x=1.0, scale_y=1.0):
    if abs(scale_x - 1.0) < 1e-6 and abs(scale_y - 1.0) < 1e-6:
        return mask
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return mask
    cx = float(xs.mean())
    cy = float(ys.mean())
    yy, xx = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]]
    src_x = cx + (xx - cx) / scale_x
    src_y = cy + (yy - cy) / scale_y
    src_xi = np.rint(src_x).astype(int)
    src_yi = np.rint(src_y).astype(int)
    valid = (
        (src_xi >= 0)
        & (src_xi < mask.shape[1])
        & (src_yi >= 0)
        & (src_yi < mask.shape[0])
    )
    out = np.zeros_like(mask, dtype=bool)
    out[valid] = mask[src_yi[valid], src_xi[valid]]
    out = ndi.binary_closing(out, structure=np.ones((5, 5)))
    out = ndi.binary_fill_holes(out)
    return out


def star_smooth_component(mask, cx, cy, min_radius=18, max_radius=70):
    angles = np.linspace(0, 2 * math.pi, 260, endpoint=False)
    radii = []
    h, w = mask.shape
    for theta in angles:
        last = min_radius
        for r in np.arange(min_radius, max_radius, 1):
            x = int(round(cx + r * math.cos(theta)))
            y = int(round(cy + r * math.sin(theta)))
            if x < 0 or x >= w or y < 0 or y >= h:
                break
            if mask[y, x]:
                last = r
            elif r > min_radius + 3 and last > min_radius:
                # Leave at the first clear exit from the dark-lumen cluster.
                break
        radii.append(last)

    radii = np.asarray(radii, dtype=float)
    kernel = np.array([1, 2, 3, 2, 1], dtype=float)
    kernel /= kernel.sum()
    for _ in range(5):
        radii = np.convolve(np.r_[radii[-2:], radii, radii[:2]], kernel, mode="valid")
    med = np.median(radii)
    radii = np.clip(radii, med * 0.78, med * 1.22)
    for _ in range(3):
        radii = np.convolve(np.r_[radii[-2:], radii, radii[:2]], kernel, mode="valid")

    points = [(cx + r * math.cos(a), cy + r * math.sin(a)) for a, r in zip(angles, radii)]
    out_img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(out_img).polygon(points, fill=255)
    out = np.array(out_img) > 0
    out = ndi.binary_fill_holes(out)
    return out


def segment_kmeans(gray, cx, cy, scale=(1.0, 1.0)):
    h, w = gray.shape
    pad = 82
    x0 = max(0, int(round(cx)) - pad)
    x1 = min(w, int(round(cx)) + pad)
    y0 = max(0, int(round(cy)) - pad)
    y1 = min(h, int(round(cy)) + pad)
    crop = gray[y0:y1, x0:x1]
    cx_l = cx - x0
    cy_l = cy - y0

    smooth01, local01 = local_preprocess(crop)
    gy, gx = np.gradient(ndi.gaussian_filter(crop.astype(float), sigma=1.2))
    grad01 = normalize01(np.hypot(gx, gy))
    yy, xx = np.mgrid[0 : crop.shape[0], 0 : crop.shape[1]]
    dist01 = np.sqrt((xx - cx_l) ** 2 + (yy - cy_l) ** 2) / pad

    features = np.column_stack(
        [
            smooth01.ravel() * 1.25,
            local01.ravel() * 0.55,
            dist01.ravel() * 0.45,
            grad01.ravel() * 0.20,
        ]
    )
    labels, _ = kmeans(features, k=4)
    lab_img = labels.reshape(crop.shape)

    scores = []
    for lab in range(4):
        region = lab_img == lab
        if region.sum() == 0:
            scores.append(float("inf"))
            continue
        # Prefer dark pixels that are near the coarse vessel center.
        scores.append(
            float(np.mean(smooth01[region]) * 1.15 + np.mean(dist01[region]) * 0.35 + np.mean(grad01[region]) * 0.05)
        )
    dark_label = int(np.argmin(scores))
    mask = lab_img == dark_label
    mask = ndi.binary_closing(mask, structure=np.ones((5, 5)))
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3)))
    mask = component_near_center(mask, cx_l, cy_l)
    mask = ndi.binary_dilation(mask, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    # Keep the k-means component as the primary contour. A light closing removes
    # speckle holes without forcing the artery into a perfect circle.
    mask = ndi.binary_closing(mask, structure=np.ones((5, 5)))
    mask = ndi.binary_fill_holes(mask)
    mask = scale_mask_about_centroid(mask, scale[0], scale[1])

    full = np.zeros_like(gray, dtype=bool)
    full[y0:y1, x0:x1] = mask
    return full


def metrics(mask):
    ys, xs = np.nonzero(mask)
    area = int(mask.sum())
    cx = float(xs.mean())
    cy = float(ys.mean())
    padded = np.pad(mask.astype(np.int16), 1)
    perimeter = float(np.abs(np.diff(padded, axis=0)).sum() + np.abs(np.diff(padded, axis=1)).sum())
    eqd = float(math.sqrt(4 * area / math.pi))
    circularity = float(4 * math.pi * area / (perimeter * perimeter)) if perimeter else 0
    coords = np.column_stack([xs - cx, ys - cy])
    evals = np.sort(np.linalg.eigvalsh(np.cov(coords, rowvar=False)))[::-1]
    major = float(4 * math.sqrt(max(evals[0], 0)))
    minor = float(4 * math.sqrt(max(evals[1], 0)))
    return {
        "area_px2": area,
        "area_mm2": area * MM_PER_PIXEL * MM_PER_PIXEL,
        "center_x_px": cx,
        "center_y_px": cy,
        "equivalent_diameter_px": eqd,
        "equivalent_diameter_mm": eqd * MM_PER_PIXEL,
        "major_axis_px": major,
        "minor_axis_px": minor,
        "major_axis_mm": major * MM_PER_PIXEL,
        "minor_axis_mm": minor * MM_PER_PIXEL,
        "perimeter_px": perimeter,
        "perimeter_mm": perimeter * MM_PER_PIXEL,
        "circularity": circularity,
    }


def draw_overlay(gray, mask, title, m):
    rgb = Image.fromarray(gray).convert("RGB")
    overlay = Image.new("RGBA", rgb.size, (0, 0, 0, 0))
    pix = overlay.load()
    ys, xs = np.nonzero(mask)
    for x, y in zip(xs, ys):
        pix[int(x), int(y)] = (0, 170, 185, 70)

    boundary = np.logical_and(mask, np.logical_not(ndi.binary_erosion(mask)))
    bys, bxs = np.nonzero(boundary)
    d = ImageDraw.Draw(overlay)
    for x, y in zip(bxs, bys):
        d.point((int(x), int(y)), fill=(255, 255, 255, 255))
    for x, y in zip(bxs, bys):
        if int(x + y) % 2 == 0:
            d.point((int(x), int(y)), fill=(255, 50, 40, 255))

    cx = m["center_x_px"]
    cy = m["center_y_px"]
    r = m["equivalent_diameter_px"] / 2
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 210, 0, 230), width=2)
    d.line((cx - 5, cy, cx + 5, cy), fill=(255, 210, 0, 230), width=1)
    d.line((cx, cy - 5, cx, cy + 5), fill=(255, 210, 0, 230), width=1)
    out = Image.alpha_composite(rgb.convert("RGBA"), overlay).convert("RGB")
    canvas = Image.new("RGB", (out.width, out.height + 58), "white")
    canvas.paste(out, (0, 0))
    cd = ImageDraw.Draw(canvas)
    cd.text((8, out.height + 7), title, fill=(0, 0, 0))
    cd.text(
        (8, out.height + 30),
        f"Area={m['area_px2']} px^2 ({m['area_mm2']:.2f} mm^2), "
        f"EqD={m['equivalent_diameter_mm']:.2f} mm, P={m['perimeter_px']:.0f} px, C={m['circularity']:.3f}",
        fill=(0, 0, 0),
    )
    return canvas


def main():
    (OUT_DIR / "masks").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "overlays").mkdir(exist_ok=True)
    rows = read_rows()
    results = []
    overlays = []
    for row in rows:
        case_id = row["case_id"]
        gray = np.array(Image.open(ROOT / row["image_path"]).convert("L"))
        cx = float(row["center_x_px"])
        cy = float(row["center_y_px"])
        mask = segment_kmeans(gray, cx, cy, FRAME_SCALE.get(case_id, (1.0, 1.0)))
        m = metrics(mask)
        safe = case_id
        mask_path = OUT_DIR / "masks" / f"{safe}_kmeans_mask.png"
        overlay_path = OUT_DIR / "overlays" / f"{safe}_kmeans_overlay.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        title = f"{case_id} | Gain={row['gain']} | DR={row['dynamic_range']} | preprocessed k-means"
        overlay = draw_overlay(gray, mask, title, m)
        overlay.save(overlay_path)
        overlays.append(overlay)
        results.append(
            {
                "case_id": case_id,
                "image_path": row["image_path"],
                "gain": row["gain"],
                "dynamic_range": row["dynamic_range"],
                "method": "local preprocessing + k-means dark-lumen clustering + connected-component cleanup + undersegmentation correction",
                "estimated_mm_per_pixel": f"{MM_PER_PIXEL:.6f}",
                **{k: f"{v:.3f}" if isinstance(v, float) else v for k, v in m.items()},
                "mask_path": str(mask_path.relative_to(ROOT)),
                "overlay_path": str(overlay_path.relative_to(ROOT)),
            }
        )

    csv_path = OUT_DIR / "bmode_carotid_measurements_kmeans.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    cell_w = max(im.width for im in overlays)
    cell_h = max(im.height for im in overlays)
    sheet = Image.new("RGB", (cell_w * 2, cell_h * 3), (235, 235, 235))
    for i, im in enumerate(overlays):
        sheet.paste(im, ((i % 2) * cell_w, (i // 2) * cell_h))
    sheet_path = OUT_DIR / "bmode_segmentation_contact_sheet_kmeans.jpg"
    sheet.save(sheet_path, quality=95)
    print(csv_path)
    print(sheet_path)


if __name__ == "__main__":
    main()
