import cv2
import os, glob
import numpy as np
from pathlib import Path
import supervision as sv
from autodistill_grounded_sam import GroundedSAM
from autodistill.detection import CaptionOntology
from tqdm import tqdm
from supervision.detection.core import Detections


def get_detections(image, class_thresholds, nms_thresholds):
    
    all_boxes = []
    all_masks = []
    all_confidences = []
    all_class_ids = []

    
    for class_id, (prompt, details) in enumerate(class_thresholds.items()):
        
        base_model = GroundedSAM(
            ontology = CaptionOntology({
                prompt: details['name']
            }),
            text_threshold=details['text'],
            box_threshold=details['box']
        )

        detections:Detections = base_model.predict(image).with_nms(threshold=nms_thresholds[class_id])
        
        if class_id == 2:
            conf_thresh = detections.confidence < 0.10
            all_boxes.extend(detections.xyxy[conf_thresh])
                
            all_masks.extend(detections.mask[conf_thresh])
            all_confidences.extend(detections.confidence[conf_thresh])
            all_class_ids.extend([class_id]*conf_thresh.sum())
            # breakpoint()
        else:    
            all_boxes.extend(detections.xyxy)
            all_masks.extend(detections.mask)
            all_confidences.extend(detections.confidence)
            all_class_ids.extend([class_id]*len(detections))
            # breakpoint()


    all_boxes = np.stack(all_boxes)
    all_masks = np.stack(all_masks)
    all_confidences = np.stack(all_confidences)
    all_class_ids = np.stack(all_class_ids)

    detections = Detections(xyxy=all_boxes, mask=all_masks, confidence=all_confidences, class_id=all_class_ids)
    return detections



if __name__ == "__main__":
    # --- Setup ---
    # Path to your directory of input images
    # Get list of images
    image_paths = glob.glob("leftImg8bit/val/**/*.png")

    output_dir = Path("yolo_project/data")
    image_out_dir = output_dir / "images" / "val"
    label_out_dir = output_dir / "labels" / "val"
    
    image_out_dir.mkdir(parents=True, exist_ok=True)
    label_out_dir.mkdir(parents=True, exist_ok=True)

    class_thresholds = {
        "all cars": {"name": "cars", "box": 0.15, "text": 0.25},
        "road": {"name": "road", "box": 0.35, "text": 0.35},
        "white road line": {"name": "marking", "box": 0.05, "text": 0.1}
    } 

    nms_thresholds = [0.5, 0.5, 0.5]

    # --- Process each image ---
    for image_path in tqdm(image_paths, total=len(image_paths)):
        
        image_path = Path(image_path)
        image = cv2.imread(str(image_path))
        h, w = image.shape[:2]

        detections = get_detections(image, class_thresholds, nms_thresholds)

        # Save the image to dataset
        out_img_path = image_out_dir / image_path.name
                    
        # Write labels to file
        label_path = label_out_dir / image_path.with_suffix(".txt").name
    
        if out_img_path.exists() is False:
            
            cv2.imwrite(str(out_img_path), image)

            # Prepare label file
            label_lines = []
            for i in range(len(detections.xyxy)):
                
                box = detections.xyxy[i]
                
                # Compute normalized bbox
                x1, y1, x2, y2 = box
                
                box_area = (x2 - x1)*(y2 - y1)/1e6
                
                if box_area > 0.5:
                    continue
                
                class_id = detections.class_id[i]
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

                
                x_c = ((x1 + x2) / 2) / w
                y_c = ((y1 + y2) / 2) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h

                # YOLOv8/11-seg line
                line = f"{class_id} {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f} " + \
                    " ".join([f"{pt:.6f}" for pt in polygon_flat])
                label_lines.append(line)

            
            with open(label_path, "w") as f:
                f.write("\n".join(label_lines))

            