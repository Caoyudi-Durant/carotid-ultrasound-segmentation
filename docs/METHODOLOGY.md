# Methodology

## Objective

The project segments the common carotid artery lumen in transverse B-mode ultrasound images and derives basic geometric measurements from the resulting binary mask.

## Input and calibration

Each example contains a grayscale ultrasound image, a manually supplied coarse lumen center, acquisition Gain and Dynamic Range values, and a manual reference mask. The approximate pixel spacing is calculated as:

```text
24 mm imaging depth / 512 pixels = 0.046875 mm per pixel
```

This assumes that the exported image height corresponds to the full displayed imaging depth. Measurements are therefore estimates rather than calibrated clinical measurements.

## Compared methods

1. **Region growing + Otsu**: denoises a local crop, estimates a threshold, and retains the connected component nearest the supplied center.
2. **Radial active contour**: samples intensity profiles along radial directions and smooths the detected wall radius around the lumen.
3. **Edge-snapped free contour**: combines threshold transitions with local gradients and angular regularization.
4. **Preprocessed K-means**: clusters local intensity, background-corrected intensity, spatial distance, and gradient features.
5. **Ellipse level-set prior**: estimates an elliptical mask from the radial contour covariance.

## Evaluation

Predicted masks are evaluated against manual reference masks with Dice coefficient, intersection over union, precision, recall, and absolute area error. On the six included examples, region growing + Otsu achieved the highest mean Dice score (0.8953).

## Limitations

- The dataset contains only six demonstration images.
- A coarse lumen center is supplied rather than detected automatically.
- Method parameters were tuned on these examples, so the reported values do not establish external generalization.
- Ultrasound acquisition and pixel calibration assumptions may affect physical measurements.
- The code is for education and research only, not clinical diagnosis.
