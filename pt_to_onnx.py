from ultralytics import YOLO
from ultralytics.utils.export import export_onnx
from ultralytics.engine.exporter import Exporter
from ultralytics.nn.modules.head import Segment
# Load a model
model = YOLO("yolo_project/finetuning_yolov11n/weights/best.pt")  # load an official model
# Export the model
# model.export(format="onnx", imgsz=(512, 1024), half=True, batch=16, device=0, data='yolo_project/data.yaml', nms=True)
model.export(format="onnx", imgsz=(512,1024), half=True, batch=4, device=0, nms=True, data='yolo_project/data.yaml')
