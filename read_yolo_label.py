import numpy as np
import cv2, os, random, pdb
from tqdm import tqdm

COLORMAP = {
    0: (0, 0, 255),    # Class 0 -> Red     -> road marking
    1: (0, 255, 0),    # Class 1 -> Green   -> pedestrian
    2: (255, 0, 0),    # Class 2 -> Blue    -> side walk
}

def get_random_pair(image_dir, label_dir):
    label_files = os.listdir(label_dir)
    while label_files:
        label_file = random.choice(label_files)
        image_file = label_file.replace(".txt", ".png")
        image_path = os.path.join(image_dir, image_file)
        label_path = os.path.join(label_dir, label_file)

        if os.path.exists(image_path):
            return image_path, label_path
        else:
            label_files.remove(label_file)  # skip invalid

    raise FileNotFoundError("No matching image-label pair found.")


def read_yolo_segmentation_label(label_path, image_width, image_height):
    """
    Reads a YOLO segmentation label file and returns bounding boxes and polygons in pixel coordinates.

    Returns:
        boxes: List of (x1, y1, x2, y2)
        masks: List of polygons (list of [x, y] points)
        classes: List of class IDs
    """
    boxes = []
    masks = []
    classes = []

    with open(label_path, 'r') as f:
        for line in f:
            parts = list(map(float, line.strip().split()))
            class_id = int(parts[0])
            x_c, y_c, w, h = parts[1:5]
            poly_coords = parts[5:]

            # Convert bbox to pixel format
            x1 = (x_c - w / 2) * image_width
            y1 = (y_c - h / 2) * image_height
            x2 = (x_c + w / 2) * image_width
            y2 = (y_c + h / 2) * image_height
            boxes.append([x1, y1, x2, y2])
            classes.append(class_id)

            # Convert polygon to pixel format
            polygon = []
            for i in range(0, len(poly_coords), 2):
                px = poly_coords[i] * image_width
                py = poly_coords[i + 1] * image_height
                polygon.append([px, py])
            masks.append(np.array(polygon, dtype=np.int32))

    return boxes, masks, classes


def draw_boxes_and_masks(image, boxes, masks, classes, class_names=None):
    for box, mask, cls in zip(boxes, masks, classes):
        # Draw polygon mask
        cv2.polylines(image, [mask], isClosed=True, color=COLORMAP[cls], thickness=2)
        cv2.fillPoly(image, [mask], color=COLORMAP[cls])

        # # Draw bounding box
        x1, y1, x2, y2 = box
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        # cv2.rectangle(image, (x1, y1), (x2, y2), color=(255, 0, 0), thickness=1)

        # Draw class label
        label = str(cls) if class_names is None else class_names[cls]
        cv2.putText(image, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return image



if __name__ == "__main__":
    
    image_dir = "yolo_project/data/images/train"
    label_dir = "yolo_project/data/labels/train"
    save_dir  = "yolo_project/labels_drawn/labeled_train"
    
    # image_path, label_path = get_random_pair(image_dir, label_dir)
    assert os.path.exists(image_dir) and os.path.isdir(image_dir)
    assert os.path.exists(label_dir) and os.path.isdir(label_dir)
    
    os.makedirs(save_dir, exist_ok=True)
    
    images_files = sorted(os.listdir(image_dir))
    label_files = sorted(os.listdir(label_dir))
        
    for image_name, label_name in tqdm(zip(images_files, label_files), total=len(images_files)):
        
        image_path = os.path.join(image_dir, image_name)
        label_path = os.path.join(label_dir, label_name)
        
        image = cv2.imread((image_path))
        h, w = image.shape[:2]

        boxes, masks, classes = read_yolo_segmentation_label(label_path, w, h)
        image_with_overlay = draw_boxes_and_masks(image.copy(), boxes, masks, classes)

        cv2.imwrite(os.path.join(save_dir, image_name), image_with_overlay)