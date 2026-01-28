from ultralytics import YOLO
import warnings
from ultralytics.data import load_inference_source
from ultralytics.engine.predictor import BasePredictor
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.modules import Segment
from ultralytics.utils.ops import non_max_suppression
from ultralytics.engine.trainer import BaseTrainer


warnings.filterwarnings("ignore")
# Load a model
# model = YOLO("yolo_project/training_yolov8x/weights/last.pt")  # build from YAML and transfer weights
model = YOLO("yolo_project/finetuning_yolov11m/weights/last.pt")  # build from YAML and transfer weights

# Train the model
results = model.train(
    data="yolo_project/data.yaml",
    epochs=200,
    device=0,
    imgsz=(512, 1024),
    batch=32,
    workers=4,
    project="yolo_project",
    name="finetuning_yolov11m",
    exist_ok=True,
    patience=0,
    warmup_epochs=20,
    resume=True
)

"""
    Input image is pre-processed by load_inference_source
    Dataset: LoadImagesAndVideos
    Image Loader: cv2 imread.
    preprocess from BasePredictor.preprocess -> 
    1.  Convert list of imgs to RGB then to tensor,
    2.  send to device and set data type (half or float) 
    3.  Div by 255.0 to make it [0,1]
    
        
    Forward through BasePredictor.inference which uses model.predictor.model(), where model.predictor.model is an AutoBackend
    AutoBackend loads the model using attempt_load_weights
    model.predictor.model.model -> SegmentationModel
    Running 
    im = model.predictor.preprocess(im0s) im0s is from the dataset's next
    im -> torch.Size([1, 3, 320, 640])
    out = model(im)
    len(out) = 2, out[0] -> Tensor, out[1] -> tuple
    out[0].shape -> torch.Size([1, 116, 4200])
    len(out[1]) = 3
    out[1][0] = list of len 3 
    out[1][0][0] = torch.Tensor -> torch.Size([1, 144, 40, 80])
    out[1][0][1] = torch.Tensor -> torch.Size([1, 144, 20, 40])
    out[1][0][2] = torch.Tensor -> torch.Size([1, 144, 10, 20])
    out[1][1] = torch.Tensor -> torch.Size([1, 32, 4200])
    out[1][2] = torch.Tensor -> torch.Size([1, 32, 80, 160])
    model.predictor.model.model.model -> nn.Sequential of 23 modules  
    model.predictor.model.model.model[-1] -> ultralytics.nn.modules.head.Segment
    protos = preds[1][-1] = outs[1][2]
    When using AutoBackend, we get out as a list() of the same objs eg. auto_backend_out instead of tuples
    auto_backend_out[0].shape = torch.Size([1, 116, 4200]) which is the same as preds in SegmentationModel.postprocess
    protos = Tensor of shape torch.Size([1, 32, 80, 160])
    protos -> The prototype masks (from SegmentationModel.construct_results)
    
    NMS is done using ultralytics.utils.ops.non_max_suppression
    According to NMS docs, preds[0] -> prediction (torch.Tensor): A tensor of shape ((batch_size, num_classes + 4 + num_masks, num_boxes) -> [1, 116, 4200]
    
    Mask processing is done using ultralytics.utils.ops.process_mask
    Each example
        proto -> torch.Size([32, 80, 160]) : A tensor of shape [mask_dim, mask_h, mask_w]
        pred -> preds[0], pred.shape -> torch.Size([4, 38])
        masks_in ->  pred[:, 6:] passed to function : A tensor of shape [n, mask_dim], where n is the number of masks after NMS.
        bboxes -> pred[:, :4] passed to function :  bboxes (torch.Tensor): A tensor of shape [n, 4], where n is the number of masks after NMS.
        
    Main operations: ultralytics.utils.ops.process_mask
        masks = (masks_in @ protos.float().view(c, -1)).view(-1, mh, mw)  # CHW
        masks = (number of boxes after NMS, h, w) 

    Result obj is constructed in SegmentationModel.postprocess by calling SegmentationModel.construct_results
    
    Post NMS:
        output0->   [b, max_dets, 4 + 1 + 1 + nm] (4) + confidence (1) + class_id (1) + mask coeffs (nm)
        output1->   [b, nm, H, W]



output0 = onnx_model.output0 # (16, 300, 38) 
output1 = onnx_model.output1 # (16, 32, H, W) 

boxes = zeros_like(output0[:, :, :4])
class_id = zeros_like(output0[:, :, 4:5])
conf = zeros_like(output0[:, :, 5:6])
mask = zeros_like((16, 300, H, W))


for batch_idx in range(total_batches): 
    for box_idx in range(300): 
        #output0-> [x0, y0, x1, y1, class_id, confidence, *mask_coeffs]
        if output0[batch_idx, box_idx, 5] != 0:
            boxes[batch_idx, box_idx] = output0[batch_idx, box_idx, :4]
            class_id[batch_idx, box_idx] = output0[batch_idx, box_idx, 4:5]
            conf[batch_idx, box_idx] = output0[:, :, 5:6]
            mask[batch_idx, box_idx] = einsum("N, (N H W) -> (1 H W)", boxes[batch_idx, box_idx, 6:], output1[batch_idx, box_idx])
"""
