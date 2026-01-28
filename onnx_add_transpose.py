# onnx_add_transpose_output0.py
import hashlib
import numpy as np
import onnx
import onnx_graphsurgeon as gs
from onnx import shape_inference

SRC = "yolo_project/finetuning_yolov11n/weights/last_nmsFalse.onnx"
DST = "yolo_project/finetuning_yolov11n/weights/last_nmsFalse_withTranspose.onnx"

# Load + import
model = onnx.load(SRC)
graph = gs.import_onnx(model)

# Find the two outputs
out0 = next(t for t in graph.outputs if "output0" in t.name)
out1 = next(t for t in graph.outputs if "output1" in t.name)

# Create the transpose node: [B, 39, 10752] -> [B, 10752, 39]
# perm indices refer to current dims: 0=batch, 1=channels(39), 2=cells(10752)

for out in graph.outputs:
    if "output1" in out.name:
        out.name = "protoMasks"
        
out0_T = gs.Variable(
    name="boxFeatures",
    dtype=out0.dtype,
    shape=[out0.shape[0], out0.shape[2], out0.shape[1]] if out0.shape else None,
)
graph.nodes.append(gs.Node(
    op="Transpose",
    name="transpose_output0_b_2_1",
    attrs={"perm": [0, 2, 1]},
    inputs=[out0],
    outputs=[out0_T],
))

# Replace outputs: use the transposed tensor instead of original out0
graph.outputs = [out0_T, out1]

# Export + (optional) shape inference so tools show shapes nicely
onnx_model = gs.export_onnx(graph)
onnx_model = shape_inference.infer_shapes(onnx_model)
onnx.save(onnx_model, DST)