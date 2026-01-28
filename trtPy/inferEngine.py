import tensorrt as trt
import cv2
import numpy as np

if __name__ == "__main__":
    
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    trt_runtime = trt.Runtime(TRT_LOGGER)
    
    image = cv2.imread("yolo_project/data/images/val/frankfurt_000000_000294_leftImg8bit.png", cv2.IMREAD_COLOR)
    image = (np.asarray(image)/255.0).astype(np.float16)
    
    engine_path = "yolo_project/finetuning_yolov11n/weights/last_nmsTrue.engine" # Replace with the actual path to your .engine file
    
    with open(engine_path, 'rb') as f:
        engine_data = f.read()

    trt_engine = trt_runtime.deserialize_cuda_engine(engine_data)
    trt_engine.get