# Object Detection with YOLO

A ZeroCourse project for Course 15.2: Computer Vision.

## What You'll Build

Implement a simplified object detection pipeline from scratch in plain Python. You'll build the core algorithms behind systems like YOLO: bounding box operations, anchor generation, Intersection over Union, Non-Maximum Suppression, and detection evaluation (precision, recall, mAP).

No external libraries required -- just Python. The goal is to deeply understand the *ideas* behind object detection, not to call someone else's library.

## Classes and Methods

### `BoundingBox`

| Method | Description |
|--------|-------------|
| `__init__(x_min, y_min, x_max, y_max, class_id, confidence)` | Store coordinates. Raises `ValueError` if invalid. |
| `width()` | Return box width. |
| `height()` | Return box height. |
| `area()` | Return box area (width * height). |
| `center()` | Return `(center_x, center_y)` tuple. |
| `from_center(cx, cy, w, h, class_id, confidence)` | Class method: create box from center + dimensions. |

### `IoUCalculator`

| Method | Description |
|--------|-------------|
| `intersection_area(box_a, box_b)` | Compute intersection area of two boxes. |
| `union_area(box_a, box_b)` | Compute union area: area_a + area_b - intersection. |
| `iou(box_a, box_b)` | Compute Intersection over Union (0 to 1). |
| `iou_matrix(boxes_a, boxes_b)` | Compute NxM IoU matrix between two lists. |

### `AnchorGenerator`

| Method | Description |
|--------|-------------|
| `__init__(image_width, image_height, grid_size, scales, aspect_ratios)` | Configure anchor generation parameters. |
| `generate()` | Generate anchors at each grid cell center, clipped to image. |
| `total_anchors()` | Return total anchor count: grid_size^2 * scales * ratios. |

### `NonMaxSuppression`

| Method | Description |
|--------|-------------|
| `__init__(iou_threshold, confidence_threshold)` | Store thresholds. |
| `suppress(detections)` | Apply NMS: filter, sort, greedily keep best boxes. |
| `suppress_per_class(detections)` | Apply NMS independently per class, then merge. |

### `DetectionEvaluator`

| Method | Description |
|--------|-------------|
| `__init__(iou_threshold)` | Store IoU threshold for matching. |
| `match_detections(predictions, ground_truths)` | Match predictions to GTs, return (TP, FP, FN). |
| `precision(predictions, ground_truths)` | Precision = TP / (TP + FP). |
| `recall(predictions, ground_truths)` | Recall = TP / (TP + FN). |
| `average_precision(predictions, ground_truths, class_id)` | AP for one class using 11-point interpolation. |
| `mean_average_precision(predictions, ground_truths, class_ids)` | mAP across multiple classes. |

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the tests (they will all fail initially):
   ```bash
   python -m pytest tests/ -v
   ```

3. Open `lib/object_detection.py` and implement each class and method.

4. Run the tests again to check your progress.

## Tips

- Start with `BoundingBox` -- every other class depends on it.
- Implement `IoUCalculator` next -- NMS and the evaluator both need IoU.
- For `AnchorGenerator`, think about grid cell centers first, then apply scales and aspect ratios.
- `NonMaxSuppression.suppress()` is a greedy algorithm: pick the highest-confidence box, remove anything that overlaps too much, repeat.
- For `average_precision`, the 11-point interpolation samples precision at recall thresholds [0.0, 0.1, 0.2, ..., 1.0] and takes the maximum precision at or above each threshold.
- Draw boxes on paper! Object detection is deeply geometric -- sketching helps.

## Running Tests

```bash
python -m pytest tests/ -v                              # Run all tests
python -m pytest tests/ -v -k "BoundingBox"             # Run only BoundingBox tests
python -m pytest tests/ -v -k "test_iou_partial"        # Run a specific test
python -m pytest tests/ -v --tb=short                   # Shorter tracebacks
```
