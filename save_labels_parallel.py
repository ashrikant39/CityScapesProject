import cv2
import os
import glob
import numpy as np
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from autodistill_grounded_sam import GroundedSAM
from autodistill.detection import CaptionOntology


def process_and_save(args):
    image_path, detections, image_out_dir, label_out_dir, mask_out_dir = args

    image = cv2.imread(str(image_path))
    h, w = image.shape[:2]
    image_path = Path(image_path)

    out_img_path = image_out_dir / image_path.name
    
    if out_img_path.exists():
        return out_img_path
    
    cv2.imwrite(str(out_img_path), image)

    label_lines = []

    for i in range(len(detections.xyxy)):
        box = detections.xyxy[i]
        x1, y1, x2, y2 = box
        box_area = (x2 - x1) * (y2 - y1) / 1e6
        if box_area > 0.5:
            continue

        class_id = detections.class_id[i]
        mask = detections.mask[i].astype(np.uint8)

        mask_filename = f"{image_path.stem}_{i}.png"
        mask_path = mask_out_dir / mask_filename
        cv2.imwrite(str(mask_path), mask * 255)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        polygon = contours[0].squeeze()
        if polygon.ndim != 2 or polygon.shape[0] < 3:
            continue

        polygon = polygon.astype(float)
        polygon[:, 0] /= w
        polygon[:, 1] /= h
        polygon_flat = polygon.flatten().clip(0, 1)

        x_c = ((x1 + x2) / 2) / w
        y_c = ((y1 + y2) / 2) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h

        line = f"{class_id} {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f} " + \
               " ".join([f"{pt:.6f}" for pt in polygon_flat])
        label_lines.append(line)

    label_path = label_out_dir / image_path.with_suffix(".txt").name
    with open(label_path, "w") as f:
        f.write("\n".join(label_lines))

    return image_path.name


# --- Setup ---
image_paths = glob.glob("leftImg8bit/test/**/*.png", recursive=True)

output_dir = Path("yolo_dataset")
image_out_dir = output_dir / "images" / "test"
label_out_dir = output_dir / "labels" / "test"
mask_out_dir = output_dir / "masks" / "test"
image_out_dir.mkdir(parents=True, exist_ok=True)
label_out_dir.mkdir(parents=True, exist_ok=True)
mask_out_dir.mkdir(parents=True, exist_ok=True)

# Your ontology
ontology = CaptionOntology({
    "white road line": "marking",
})

# Load model
model = GroundedSAM(
    ontology=ontology,
    box_threshold=0.05,
    text_threshold=0.1,
)

# Generate detection tasks
args_list = []
for image_path in tqdm(image_paths, desc="Running model inference"):
    detections = model.predict(str(image_path)).with_nms(threshold=0.5)
    args_list.append((image_path, detections, image_out_dir, label_out_dir, mask_out_dir))

# Process and save outputs in parallel
with Pool(processes=cpu_count()) as pool:
    for _ in tqdm(pool.imap_unordered(process_and_save, args_list), total=len(args_list), desc="Saving labels & masks"):
        pass
