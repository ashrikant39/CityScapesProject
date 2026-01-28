from ultralytics import YOLO
import onnxruntime as ort
import numpy as np
import pdb
import cv2


# # Export both variants
# m = YOLO("yolo_project/finetuning_yolov11n/weights/last.pt")
# m.export(format="onnx", imgsz=(512,1024), half=True, batch=1, nms=False, device=0)  # raw
# m.export(format="onnx", imgsz=(512,1024), half=True, batch=1, nms=True,  device=0)  # post-NMS

# im = np.zeros((1,3,512,1024), dtype=np.float16)
im = cv2.imread("yolo_project/data/images/train/aachen_000005_000019_leftImg8bit.png", cv2.IMREAD_COLOR)
im = cv2.resize(im, (1024, 512))
im = (np.asarray(im)/255.0).astype(np.float16)
im = np.repeat(im[None], repeats=16, axis=0)
im = np.transpose(im, (0, 3, 1, 2))
# Load and run
sess_raw = ort.InferenceSession("yolo_project/finetuning_yolov11n/weights/last_nmsFalse.onnx", providers=["CPUExecutionProvider"])
sess_nms = ort.InferenceSession("yolo_project/finetuning_yolov11n/weights/last_nmsTrue.onnx",  providers=["CPUExecutionProvider"])


inp_name = sess_raw.get_inputs()[0].name
raw_outs = sess_raw.run(None, {inp_name: im})
nms_outs = sess_nms.run(None, {inp_name: im})

raw_pred  = raw_outs[0]     # [1, N, 4+C+nm]
raw_proto = raw_outs[1]     # [1, nm, H, W]

nms_pred  = nms_outs[0]     # [1, max_det, 4+1+1+nm]
nms_proto = nms_outs[1]     # [1, nm, H, W]

# Heuristic checks:
raw_xywh = raw_pred[0, :, :4]
nms_xyxy = nms_pred[0, :, :4]

# For raw (xywh): widths/heights should be >=0 and centers within image range
print("raw widths/heights min:", raw_xywh[:, 2:4].min(), "max:", raw_xywh[:, 2:4].max())

# For nms (xyxy): x2>=x1 and y2>=y1
xy_ok = np.all(nms_xyxy[:, 2] >= nms_xyxy[:, 0]) and np.all(nms_xyxy[:, 3] >= nms_xyxy[:, 1])
print("nms boxes look like xyxy:", bool(xy_ok))

print("nms last-dim length:", nms_pred.shape[-1], " (should be 4 + 1 + 1 + nm)")
