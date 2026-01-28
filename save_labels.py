import cv2
import os, glob
import numpy as np
from pathlib import Path
import supervision as sv
from autodistill_grounded_sam import GroundedSAM
from autodistill.detection import CaptionOntology
from tqdm import tqdm
import pdb

# --- Setup ---
# Path to your directory of input images
# Get list of images
image_paths = glob.glob("yolo_project/leftImg8bit/train/**/*.png")


output_dir = Path("yolo_project/data")
image_out_dir = output_dir / "images" / "train"
label_out_dir = output_dir / "labels" / "train"
image_out_dir.mkdir(parents=True, exist_ok=True)
label_out_dir.mkdir(parents=True, exist_ok=True)

# Load model

# marking
rm_model = GroundedSAM(
    ontology=CaptionOntology({
        "white road line": "marking",
        }),
    box_threshold=0.05,
    text_threshold=0.1,
)


# pedestrian
ped_model = GroundedSAM(
    ontology=CaptionOntology({
        "all pedestrians": "pedestrian",
    }),
    box_threshold=0.19,
    text_threshold=0.35,
)


# sidewalk
sw_model = GroundedSAM(
    ontology=CaptionOntology({
        "sidewalk": "sidewalk"
    }),
    box_threshold=0.10,
    text_threshold=0.25,
)

# --- Process each image ---
for image_path in tqdm(image_paths, total=len(image_paths)):
    
    image_path = Path(image_path)
    # Save the image to dataset
    out_img_path = image_out_dir / image_path.name
    out_img_path = image_out_dir / image_path.name
    
     # Write labels to file
    label_path = label_out_dir / image_path.with_suffix(".txt").name
    if out_img_path.exists() and label_path.exists():
        continue
    
    image = cv2.imread(str(image_path))
    h, w = image.shape[:2]

    # Predict + NMS
    rm_dets = rm_model.predict(str(image_path)).with_nms(threshold=0.5)
    ped_dets = ped_model.predict(str(image_path)).with_nms(threshold=0.5)
    sw_dets = sw_model.predict(str(image_path)).with_nms(threshold=0.5)
    
    all_xyxy = np.concatenate([rm_dets.xyxy, ped_dets.xyxy, sw_dets.xyxy], axis=0)
    all_masks = np.concatenate([rm_dets.mask, ped_dets.mask, sw_dets.mask], axis=0)
    all_confs = np.concatenate([rm_dets.confidence, ped_dets.confidence, sw_dets.confidence], axis=0)
    all_cls_ids = np.concatenate([np.zeros_like(rm_dets.class_id), np.ones_like(ped_dets.class_id), 2*np.ones_like(sw_dets.class_id)], axis=0)
        
    detections = sv.Detections(
        xyxy=all_xyxy,
        mask=all_masks,
        confidence=all_confs,
        class_id=all_cls_ids
    )
    
   
    
    cv2.imwrite(str(out_img_path), image)

    # Prepare label file
    label_lines = []
    for i in range(len(detections.xyxy)):
        
        box = detections.xyxy[i]
        
        class_id = detections.class_id[i]
        
        with open("class_id.txt", 'w') as fp:
            print(class_id, file=fp)
            
        mask = detections.mask[i].astype(np.uint8)

        # Convert mask to polygon (YOLO expects polygon)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue  # skip if no mask

        polygon = contours[0].squeeze()
        if polygon.ndim != 2 or polygon.shape[0] < 3:
            continue  # invalid polygon

        # Normalize polygon
        polygon_norm = polygon.astype(float)
        polygon_norm[:, 0] /= w
        polygon_norm[:, 1] /= h
        polygon_flat = polygon_norm.flatten().clip(0, 1)

        # YOLOv8/11-seg line
        line = f"{class_id} " + " ".join([f"{pt:.6f}" for pt in polygon_flat])
        label_lines.append(line)

    
    with open(label_path, "w") as f:
        f.write("\n".join(label_lines))
