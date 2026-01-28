from autodistill_grounded_sam import GroundedSAM
from autodistill.detection import CaptionOntology
from autodistill.utils import plot
import cv2, matplotlib.pyplot as plt
import supervision as sv
from pathlib import Path
from supervision.detection.core import Detections
from tqdm import tqdm
import os, random, numpy as np

def fill_holes(mask):
    """
    Fill holes in a binary mask using OpenCV flood fill.
    Input:
        mask: binary mask (dtype=uint8, values 0 and 255 or 0 and 1)
    Output:
        filled_mask: same shape, with internal holes filled
    """
    # Ensure mask is 0/255
    if mask.max() == 1:
        mask = (mask * 255).astype(np.uint8)

    # breakpoint()
    # Invert mask to find external background
    inv_mask = cv2.bitwise_not(mask)

    # Create mask for floodFill (must be 2 pixels larger)
    h, w = inv_mask.shape[:2]
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)

    # Flood fill background from top-left corner
    cv2.floodFill(inv_mask, flood_mask, (0, 0), 255)

    # Invert flood-filled background to get the hole mask
    hole_mask = cv2.bitwise_not(inv_mask)

    # Combine original + hole mask to fill holes
    filled = cv2.bitwise_or(mask, hole_mask)

    return filled


# define an ontology to map class names to our GroundedSAM prompt
# the ontology dictionary has the format {caption: class}
# where caption is the prompt sent to the base model, and class is the label that will
# be saved for that caption in the generated annotations
# then, load the model

# # "white road line": "road_marking",
#             # "road": "road",
#             "all cars": "vehicle"
#             # "lane divider": "road_marking",
#             # "dashed road marking": "road_marking"
#         }),
#         text_threshold=0.25,
#         box_threshold=0.15

class_thresholds = {
    "all cars": {"name": "cars", "box": 0.15, "text": 0.25},
    "road": {"name": "road", "box": 0.35, "text": 0.35},
    "white road line": {"name": "marking", "box": 0.05, "text": 0.1}
}
nms_thresholds = [0.5, 0.5, 0.5]

all_boxes = []
all_masks = []
all_confidences = []
all_class_ids = []

image_dir = Path("yolo_dataset/images/val")
all_names = list(image_dir.glob("*.png"))
idx = random.randint(0, len(all_names))
path = all_names[idx]
image = cv2.imread(path)

# run inference on a single image

for class_id, (prompt, details) in enumerate(class_thresholds.items()):
    
    base_model = GroundedSAM(
        ontology = CaptionOntology({
            prompt: details['name']
        }),
        text_threshold=details['text'],
        box_threshold=details['box']
    )

    detections:Detections = base_model.predict(path).with_nms(threshold=nms_thresholds[class_id])
    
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

# breakpoint()
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()
mask_annotator = sv.MaskAnnotator()

# annotated_image = box_annotator.annotate(
#     scene=image.copy(),
#     detections=results
# )

# plot(
#     image=cv2.imread(path),
#     classes=base_model.ontology.classes(),
#     detections=results
# )

# plt.savefig("detection_output.png", bbox_inches='tight', dpi=300)
output_dir = Path("annotated_single_mask_random")
output_dir.mkdir(exist_ok=True)

total_dets = len(detections)

# Loop through detections and plot one box at a time
# for i in range(total_dets):
    
#     # import pdb; pdb.set_trace()
#     x1, y1, x2, y2 = detections.xyxy[i]
#     box_area = (x2 - x1)*(y2 - y1)/1e6
    
#     if box_area < 0.4:
#         print(box_area)

for i in tqdm(range(total_dets), total=total_dets):
    
    # import pdb; pdb.set_trace()
    x1, y1, x2, y2 = detections.xyxy[i]
    box_area = (x2 - x1)*(y2 - y1)/1e6
    
    if box_area < 0.4:

        # Create a DetectionResult with just one detection
        single_detection = Detections(
            xyxy=detections.xyxy[i:i+1],
            class_id=detections.class_id[i:i+1],
            confidence=detections.confidence[i:i+1],
            mask=detections.mask[i:i+1]
        )
        
        confidence = single_detection.confidence[0]
        
        label = f"({confidence:.2f})"

        # Draw this single box on a copy of the original image
        annotated_image = box_annotator.annotate(
            scene=image.copy(),
            detections=single_detection,
        )
        
        annotated_image = mask_annotator.annotate(
            scene=image.copy(),
            detections=single_detection,
            
        )

        annotated_image = label_annotator.annotate(
            scene=annotated_image,
            detections=single_detection,
            labels=[label]
        )

        # Save the result
        filename = f"{i}.jpg"
        cv2.imwrite(str(output_dir / filename), annotated_image)