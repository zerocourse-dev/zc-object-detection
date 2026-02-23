"""
Object Detection with YOLO — Core Algorithms

Implement the classes below to build a simplified object detection pipeline.
Run `python -m pytest tests/ -v` to check your solutions.

Suggested implementation order:
  1. BoundingBox (everything depends on this)
  2. IoUCalculator (NMS and evaluator need IoU)
  3. AnchorGenerator (standalone, uses BoundingBox)
  4. NonMaxSuppression (uses IoUCalculator)
  5. DetectionEvaluator (uses IoUCalculator)
"""


class BoundingBox:
    """Represents a bounding box with optional class label and confidence score.

    Coordinates use the (x_min, y_min, x_max, y_max) format where
    (x_min, y_min) is the top-left corner and (x_max, y_max) is the bottom-right.

    Examples:
        >>> box = BoundingBox(0, 0, 100, 100)
        >>> box.area()
        10000
        >>> box.center()
        (50.0, 50.0)
        >>> BoundingBox.from_center(50, 50, 100, 100)
        BoundingBox(0.0, 0.0, 100.0, 100.0)
    """

    def __init__(self, x_min, y_min, x_max, y_max, class_id=None, confidence=None):
        """Store bounding box coordinates and optional metadata.

        Args:
            x_min (float): Left edge x-coordinate.
            y_min (float): Top edge y-coordinate.
            x_max (float): Right edge x-coordinate.
            y_max (float): Bottom edge y-coordinate.
            class_id (int, optional): Class label for this detection.
            confidence (float, optional): Confidence score (0 to 1).

        Raises:
            ValueError: If x_min >= x_max or y_min >= y_max.
        """
        if x_min >= x_max:
            raise ValueError(f"x_min ({x_min}) must be less than x_max ({x_max})")
        if y_min >= y_max:
            raise ValueError(f"y_min ({y_min}) must be less than y_max ({y_max})")
        self.x_min = x_min
        self.y_min = y_min
        self.x_max = x_max
        self.y_max = y_max
        self.class_id = class_id
        self.confidence = confidence

    def width(self):
        """Return the width of the bounding box.

        Returns:
            float: Width (x_max - x_min).

        Example:
            >>> BoundingBox(10, 20, 50, 80).width()
            40
        """
        raise NotImplementedError("Implement width")

    def height(self):
        """Return the height of the bounding box.

        Returns:
            float: Height (y_max - y_min).

        Example:
            >>> BoundingBox(10, 20, 50, 80).height()
            60
        """
        raise NotImplementedError("Implement height")

    def area(self):
        """Return the area of the bounding box.

        Returns:
            float: Area (width * height).

        Example:
            >>> BoundingBox(0, 0, 10, 10).area()
            100
        """
        raise NotImplementedError("Implement area")

    def center(self):
        """Return the center point of the bounding box.

        Returns:
            tuple: (center_x, center_y).

        Example:
            >>> BoundingBox(0, 0, 100, 200).center()
            (50.0, 100.0)
        """
        raise NotImplementedError("Implement center")

    def __repr__(self):
        return f"BoundingBox({self.x_min}, {self.y_min}, {self.x_max}, {self.y_max})"

    @classmethod
    def from_center(cls, cx, cy, w, h, class_id=None, confidence=None):
        """Create a BoundingBox from center coordinates and dimensions.

        Args:
            cx (float): Center x-coordinate.
            cy (float): Center y-coordinate.
            w (float): Width of the box.
            h (float): Height of the box.
            class_id (int, optional): Class label.
            confidence (float, optional): Confidence score.

        Returns:
            BoundingBox: A new bounding box.

        Example:
            >>> BoundingBox.from_center(50, 50, 20, 30)
            BoundingBox(40.0, 35.0, 60.0, 65.0)
        """
        raise NotImplementedError("Implement from_center")


class IoUCalculator:
    """Computes Intersection over Union (IoU) between bounding boxes.

    IoU measures how much two boxes overlap, ranging from 0 (no overlap)
    to 1 (perfect overlap). It is the key metric in object detection.

    Examples:
        >>> calc = IoUCalculator()
        >>> box_a = BoundingBox(0, 0, 10, 10)
        >>> box_b = BoundingBox(5, 5, 15, 15)
        >>> calc.intersection_area(box_a, box_b)
        25
        >>> calc.iou(box_a, box_b)  # 25 / (100 + 100 - 25)
        0.14285714285714285
    """

    def intersection_area(self, box_a, box_b):
        """Compute the intersection area of two bounding boxes.

        Args:
            box_a (BoundingBox): First box.
            box_b (BoundingBox): Second box.

        Returns:
            float: Intersection area. Returns 0 if boxes don't overlap.

        Example:
            >>> calc = IoUCalculator()
            >>> calc.intersection_area(BoundingBox(0, 0, 10, 10), BoundingBox(5, 5, 15, 15))
            25
        """
        raise NotImplementedError("Implement intersection_area")

    def union_area(self, box_a, box_b):
        """Compute the union area of two bounding boxes.

        Union = area_a + area_b - intersection_area.

        Args:
            box_a (BoundingBox): First box.
            box_b (BoundingBox): Second box.

        Returns:
            float: Union area.

        Example:
            >>> calc = IoUCalculator()
            >>> calc.union_area(BoundingBox(0, 0, 10, 10), BoundingBox(5, 5, 15, 15))
            175
        """
        raise NotImplementedError("Implement union_area")

    def iou(self, box_a, box_b):
        """Compute Intersection over Union between two boxes.

        IoU = intersection_area / union_area.

        Args:
            box_a (BoundingBox): First box.
            box_b (BoundingBox): Second box.

        Returns:
            float: IoU value between 0 and 1. Returns 0 if union is 0.

        Example:
            >>> calc = IoUCalculator()
            >>> calc.iou(BoundingBox(0, 0, 10, 10), BoundingBox(0, 0, 10, 10))
            1.0
        """
        raise NotImplementedError("Implement iou")

    def iou_matrix(self, boxes_a, boxes_b):
        """Compute an NxM IoU matrix between two lists of boxes.

        Args:
            boxes_a (list[BoundingBox]): First list of N boxes.
            boxes_b (list[BoundingBox]): Second list of M boxes.

        Returns:
            list[list[float]]: NxM matrix where element [i][j] is IoU(boxes_a[i], boxes_b[j]).

        Example:
            >>> calc = IoUCalculator()
            >>> a = [BoundingBox(0, 0, 10, 10)]
            >>> b = [BoundingBox(0, 0, 10, 10), BoundingBox(20, 20, 30, 30)]
            >>> calc.iou_matrix(a, b)
            [[1.0, 0.0]]
        """
        raise NotImplementedError("Implement iou_matrix")


class AnchorGenerator:
    """Generates anchor boxes at grid positions across an image.

    Anchors are pre-defined boxes placed at regular intervals. Object detectors
    like YOLO predict offsets from these anchors rather than raw coordinates.

    Examples:
        >>> gen = AnchorGenerator(100, 100, grid_size=2)
        >>> anchors = gen.generate()
        >>> len(anchors)
        4
        >>> gen.total_anchors()
        4
    """

    def __init__(self, image_width, image_height, grid_size, scales=None, aspect_ratios=None):
        """Initialize the anchor generator.

        Args:
            image_width (int): Width of the image in pixels.
            image_height (int): Height of the image in pixels.
            grid_size (int): Number of grid cells along each dimension.
            scales (list[float], optional): Scale multipliers for base anchor size.
                Defaults to [1.0].
            aspect_ratios (list[float], optional): Width/height aspect ratios.
                Defaults to [1.0].

        Example:
            >>> gen = AnchorGenerator(416, 416, grid_size=13, scales=[0.5, 1.0, 2.0])
        """
        raise NotImplementedError("Implement __init__")

    def generate(self):
        """Generate anchor boxes at each grid cell center.

        For each grid cell, generates one anchor per (scale, aspect_ratio) combination.
        Base anchor size = image_width / grid_size.
        Anchor width = base_size * scale * sqrt(aspect_ratio).
        Anchor height = base_size * scale / sqrt(aspect_ratio).
        Anchors are clipped to image boundaries (no coordinates < 0 or > image size).

        Returns:
            list[BoundingBox]: All generated anchor boxes.

        Example:
            >>> gen = AnchorGenerator(100, 100, grid_size=2, scales=[1.0])
            >>> anchors = gen.generate()
            >>> len(anchors)
            4
        """
        raise NotImplementedError("Implement generate")

    def total_anchors(self):
        """Return the total number of anchors that will be generated.

        Total = grid_size^2 * len(scales) * len(aspect_ratios).

        Returns:
            int: Total anchor count.

        Example:
            >>> AnchorGenerator(100, 100, 4, scales=[0.5, 1.0], aspect_ratios=[0.5, 1.0, 2.0]).total_anchors()
            96
        """
        raise NotImplementedError("Implement total_anchors")


class NonMaxSuppression:
    """Filters overlapping detections to keep only the best ones.

    After a detector produces many candidate boxes, NMS removes duplicates
    by suppressing lower-confidence boxes that overlap significantly with
    higher-confidence ones.

    Examples:
        >>> nms = NonMaxSuppression(iou_threshold=0.5)
        >>> detections = [
        ...     BoundingBox(0, 0, 10, 10, class_id=0, confidence=0.9),
        ...     BoundingBox(1, 1, 11, 11, class_id=0, confidence=0.8),
        ... ]
        >>> kept = nms.suppress(detections)
        >>> len(kept)  # Second box suppressed (high IoU with first)
        1
    """

    def __init__(self, iou_threshold=0.5, confidence_threshold=0.0):
        """Store NMS thresholds.

        Args:
            iou_threshold (float): Boxes with IoU above this are suppressed. Default 0.5.
            confidence_threshold (float): Boxes below this confidence are filtered. Default 0.0.
        """
        raise NotImplementedError("Implement __init__")

    def suppress(self, detections):
        """Apply Non-Maximum Suppression to a list of detections.

        Algorithm:
            1. Filter out detections below confidence_threshold.
            2. Sort remaining detections by confidence (descending).
            3. Greedily: take the highest-confidence box, remove all boxes
               with IoU > iou_threshold relative to it, repeat.

        Args:
            detections (list[BoundingBox]): Candidate detections with confidence scores.

        Returns:
            list[BoundingBox]: Kept detections after suppression.

        Example:
            >>> nms = NonMaxSuppression(iou_threshold=0.5)
            >>> nms.suppress([])
            []
        """
        raise NotImplementedError("Implement suppress")

    def suppress_per_class(self, detections):
        """Apply NMS independently per class, then merge results.

        Groups detections by class_id, applies suppress() to each group,
        and returns the combined list.

        Args:
            detections (list[BoundingBox]): Candidate detections with class_id and confidence.

        Returns:
            list[BoundingBox]: Kept detections after per-class suppression.

        Example:
            >>> nms = NonMaxSuppression(iou_threshold=0.5)
            >>> nms.suppress_per_class([])
            []
        """
        raise NotImplementedError("Implement suppress_per_class")


class DetectionEvaluator:
    """Evaluates object detection quality using standard metrics.

    Computes precision, recall, and mean Average Precision (mAP) by matching
    predicted bounding boxes to ground truth annotations.

    Examples:
        >>> evaluator = DetectionEvaluator(iou_threshold=0.5)
        >>> pred = [BoundingBox(0, 0, 10, 10, class_id=0, confidence=0.9)]
        >>> gt = [BoundingBox(0, 0, 10, 10, class_id=0)]
        >>> evaluator.match_detections(pred, gt)
        (1, 0, 0)
    """

    def __init__(self, iou_threshold=0.5):
        """Store the IoU threshold for matching predictions to ground truths.

        Args:
            iou_threshold (float): Minimum IoU to consider a prediction as matching
                a ground truth. Default 0.5.
        """
        raise NotImplementedError("Implement __init__")

    def match_detections(self, predictions, ground_truths):
        """Match predicted boxes to ground truth boxes using greedy matching.

        Sort predictions by confidence (descending). For each prediction, find
        the ground truth with the highest IoU that is:
          - Not yet matched
          - Has the same class_id
          - Has IoU > iou_threshold

        Args:
            predictions (list[BoundingBox]): Predicted boxes with class_id and confidence.
            ground_truths (list[BoundingBox]): Ground truth boxes with class_id.

        Returns:
            tuple: (true_positives, false_positives, false_negatives) as int counts.

        Example:
            >>> evaluator = DetectionEvaluator(iou_threshold=0.5)
            >>> preds = [BoundingBox(0, 0, 10, 10, class_id=0, confidence=0.9)]
            >>> gts = [BoundingBox(0, 0, 10, 10, class_id=0)]
            >>> evaluator.match_detections(preds, gts)
            (1, 0, 0)
        """
        raise NotImplementedError("Implement match_detections")

    def precision(self, predictions, ground_truths):
        """Compute precision: TP / (TP + FP).

        Args:
            predictions (list[BoundingBox]): Predicted boxes.
            ground_truths (list[BoundingBox]): Ground truth boxes.

        Returns:
            float: Precision value. Returns 0.0 if no predictions.

        Example:
            >>> evaluator = DetectionEvaluator(iou_threshold=0.5)
            >>> evaluator.precision([], [BoundingBox(0, 0, 10, 10, class_id=0)])
            0.0
        """
        raise NotImplementedError("Implement precision")

    def recall(self, predictions, ground_truths):
        """Compute recall: TP / (TP + FN).

        Args:
            predictions (list[BoundingBox]): Predicted boxes.
            ground_truths (list[BoundingBox]): Ground truth boxes.

        Returns:
            float: Recall value. Returns 0.0 if no ground truths.

        Example:
            >>> evaluator = DetectionEvaluator(iou_threshold=0.5)
            >>> evaluator.recall([BoundingBox(0, 0, 10, 10, class_id=0, confidence=0.9)],
            ...                  [BoundingBox(0, 0, 10, 10, class_id=0)])
            1.0
        """
        raise NotImplementedError("Implement recall")

    def average_precision(self, predictions, ground_truths, class_id):
        """Compute Average Precision for a single class using 11-point interpolation.

        Algorithm:
            1. Filter predictions and ground truths for the given class_id.
            2. Sort predictions by confidence (descending).
            3. Walk through predictions, computing cumulative TP and FP.
            4. At each step, compute precision and recall.
            5. Interpolate: for 11 recall thresholds [0, 0.1, ..., 1.0],
               take the maximum precision at recall >= threshold.
            6. AP = mean of these 11 interpolated precision values.

        Args:
            predictions (list[BoundingBox]): All predicted boxes (any class).
            ground_truths (list[BoundingBox]): All ground truth boxes (any class).
            class_id (int): The class to compute AP for.

        Returns:
            float: Average Precision value between 0 and 1.

        Example:
            >>> evaluator = DetectionEvaluator(iou_threshold=0.5)
            >>> pred = [BoundingBox(0, 0, 10, 10, class_id=0, confidence=0.9)]
            >>> gt = [BoundingBox(0, 0, 10, 10, class_id=0)]
            >>> evaluator.average_precision(pred, gt, class_id=0)
            1.0
        """
        raise NotImplementedError("Implement average_precision")

    def mean_average_precision(self, predictions, ground_truths, class_ids):
        """Compute mean Average Precision (mAP) across multiple classes.

        mAP is the mean of per-class AP values.

        Args:
            predictions (list[BoundingBox]): All predicted boxes.
            ground_truths (list[BoundingBox]): All ground truth boxes.
            class_ids (list[int]): List of class IDs to evaluate.

        Returns:
            dict: {
                'per_class_ap': {class_id: ap_value, ...},
                'mAP': float
            }

        Example:
            >>> evaluator = DetectionEvaluator(iou_threshold=0.5)
            >>> result = evaluator.mean_average_precision([], [], [0, 1])
            >>> result['mAP']
            0.0
        """
        raise NotImplementedError("Implement mean_average_precision")
