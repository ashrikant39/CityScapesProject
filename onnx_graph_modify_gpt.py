# onnx_graph_modify_gpt.py
import hashlib
import numpy as np
import onnx
import onnx_graphsurgeon as gs
from onnx import shape_inference

# ---- constants from your export ----
B = 16           # batch
N = 300          # max detections (post-NMS)
P = 32           # mask prototype channels
H = 128
W = 256
HW = H * W       # 32768

SRC = "yolo_project/finetuning_yolov11n/weights/last_nmsTrue.onnx"
DST = "yolo_project/finetuning_yolov11n/weights/last_modified_gpt.onnx"

# ---- Load and import
model = onnx.load(SRC)
graph = gs.import_onnx(model)

# ---- Locate original outputs
# Expect: output0 [B,N,38] = [x1,y1,x2,y2, conf, classId, coeffs(32)]
#         output1 [B,P,H,W] = prototypes
output0 = next(t for t in graph.outputs if "output0" in t.name)
output1 = next(t for t in graph.outputs if "output1" in t.name)

# ---- 1) Split output0 into fixed chunks (hard 32 for coeffs)
boxes_gpt    = gs.Variable("boxes_gpt",    dtype=output0.dtype, shape=[B, N, 4])
conf_gpt     = gs.Variable("conf_gpt",     dtype=output0.dtype, shape=[B, N, 1])
class_gpt    = gs.Variable("class_gpt",    dtype=output0.dtype, shape=[B, N, 1])
coeffs_gpt32 = gs.Variable("coeffs_gpt32", dtype=output0.dtype, shape=[B, N, P])

graph.nodes.append(gs.Node(
    op="Split",
    name="node_of_split_o0_gpt",
    inputs=[output0],
    outputs=[boxes_gpt, conf_gpt, class_gpt, coeffs_gpt32],
    attrs={"axis": 2, "split": [4, 1, 1, P]},
))

# ---- 2) Reshape prototypes to [B,P,HW] using a CONSTANT shape (TRT-friendly)
P_flat_gpt = gs.Variable("P_flat_gpt", dtype=output1.dtype, shape=[B, P, HW])
graph.nodes.append(gs.Node(
    op="Reshape",
    name="node_of_P_flat_gpt",
    inputs=[output1, gs.Constant("shape_b_p_hw_gpt", np.array([B, P, HW], dtype=np.int64))],
    outputs=[P_flat_gpt],
))

# ---- 3) MatMul: [B,N,P] x [B,P,HW] -> [B,N,HW]
Y_gpt = gs.Variable("Y_gpt", dtype=output0.dtype, shape=[B, N, HW])
graph.nodes.append(gs.Node(
    op="MatMul",
    name="node_of_Y_gpt",
    inputs=[coeffs_gpt32, P_flat_gpt],
    outputs=[Y_gpt],
))

# ---- 4) Reshape to masks [B,N,H,W] using a CONSTANT shape
masks_gpt = gs.Variable("masks_gpt", dtype=output0.dtype, shape=[B, N, H, W])
graph.nodes.append(gs.Node(
    op="Reshape",
    name="node_of_masks_gpt",
    inputs=[Y_gpt, gs.Constant("shape_b_n_h_w_gpt", np.array([B, N, H, W], dtype=np.int64))],
    outputs=[masks_gpt],
))

# ---- Replace outputs (drop originals to save bandwidth)
graph.outputs = [boxes_gpt, class_gpt, conf_gpt, masks_gpt]

# ---- Export + (optional) shape inference for nicer value_info
mo = gs.export_onnx(graph)
mo = shape_inference.infer_shapes(mo)
onnx.save(mo, DST)

# ---- Print checksum + key shapes so you can verify you're building same bytes
data = open(DST, "rb").read()
print("SAVED:", DST)
print("SHA256:", hashlib.sha256(data).hexdigest())

def vi_shape(g, name):
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        if vi.name == name and vi.type.tensor_type.HasField("shape"):
            dims = vi.type.tensor_type.shape.dim
            return [d.dim_value if d.HasField("dim_value") else d.dim_param for d in dims]
    return None

gg = mo.graph
print("boxes_gpt    :", vi_shape(gg, "boxes_gpt"))
print("class_gpt    :", vi_shape(gg, "class_gpt"))
print("conf_gpt     :", vi_shape(gg, "conf_gpt"))
print("coeffs_gpt32 :", vi_shape(gg, "coeffs_gpt32"))
print("P_flat_gpt   :", vi_shape(gg, "P_flat_gpt"))
print("Y_gpt        :", vi_shape(gg, "Y_gpt"))
print("masks_gpt    :", vi_shape(gg, "masks_gpt"))
