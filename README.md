# Carotid Ultrasound Segmentation and Measurement

A reproducible classical image-processing pipeline for carotid lumen segmentation and quantitative measurement in transverse B-mode ultrasound images.

## Highlights

- Implements and compares five segmentation approaches in Python.
- Produces binary masks, colored boundary overlays, contact sheets, and geometric measurements.
- Evaluates predictions against manual annotations using Dice, IoU, precision, recall, and area error.
- Uses anonymized case identifiers and excludes course documents and third-party toolbox code.

## Results

![Manual annotations and five-method comparison](results/method_comparison.jpg)

| Method | Mean Dice | Mean IoU | Mean absolute area error |
|---|---:|---:|---:|
| Region growing + Otsu | **0.8953** | **0.8119** | 12.63% |
| Edge-snapped free contour | 0.8647 | 0.7631 | 17.46% |
| Radial active contour | 0.8638 | 0.7644 | **11.27%** |
| Preprocessed K-means | 0.8598 | 0.7622 | 14.79% |
| Ellipse level-set prior | 0.8113 | 0.6829 | 36.18% |

The region-growing method achieved the highest mean Dice score on the six included examples. These results are an educational demonstration, not evidence of clinical performance.

![Performance summary](results/performance_summary.png)

## Repository structure

```text
.
├── data/
│   ├── images/             # six de-identified demonstration images
│   ├── manual_masks/       # manual reference segmentations
│   └── metadata.csv        # centers, acquisition parameters, calibration
├── docs/                       # methodology and publishing checklist
├── results/                    # curated figures and summary metrics
├── src/
│   ├── compare_methods.py # five-method experiment
│   ├── evaluate.py        # mask evaluation
│   └── kmeans.py          # K-means implementation and standalone run
└── tests/                      # smoke tests
```

## Quick start

Python 3.10 or later is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

python3 src/compare_methods.py
python3 src/evaluate.py
python3 -m unittest discover -s tests -v
```

Generated files are written to `outputs/`, which is intentionally ignored by Git.

## Pipeline

```text
B-mode image
  → local denoising and normalization
  → center-guided lumen segmentation
  → connected-component and contour cleanup
  → binary mask and visual overlay
  → area, perimeter, and equivalent-diameter measurement
  → comparison with manual annotation
```

Technical details and limitations are documented in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Data and privacy

The repository includes six small demonstration images under neutral case identifiers. Visible identity fields and common embedded camera metadata were checked before packaging. Before publishing, the repository owner must still confirm that they have permission to share the images and annotations.

Do not use this repository to store DICOM files or identifiable clinical data. See [docs/PUBLISHING_CHECKLIST.md](docs/PUBLISHING_CHECKLIST.md).

## Third-party acknowledgement

The original coursework explored BUSAT, but its source code and compiled binaries are not redistributed here. See [THIRD_PARTY.md](THIRD_PARTY.md) for the citation and boundary between this repository and third-party material.

## Limitations

- Six-image demonstration dataset; no independent test cohort.
- Requires a manually supplied coarse lumen center.
- Parameters were tuned on the included examples.
- Pixel spacing is estimated from the displayed imaging depth.
- Intended for education and research, not clinical diagnosis.

## License

No open-source license has been selected yet. Add a license before publication if you want to grant reuse rights to others.
