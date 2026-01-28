import onnx, numpy as np, onnx_graphsurgeon as gs
from onnx_graphsurgeon.exporters.onnx_exporter import dtype_to_onnx
import pdb

model = onnx.load("yolo_project/finetuning_yolov11n/weights/best_nmsTrue.onnx")
graph = gs.import_onnx(model)

# Grab original outputs by name (adjust names if different)
output0 = [t for t in graph.outputs if "output0" in t.name][0]  # [B,N,38]
output1 = [t for t in graph.outputs if "output1" in t.name][0]  # [B,32,H,W]


nms_nodes = [node for node in graph.nodes if 'NonMaxSuppression' in node.name]
pdb.set_trace()

# 1) Split output0 -> boxes, conf, cls, coeffs
boxes  = gs.Variable("boxes",  dtype=output0.dtype, shape=[output0.shape[0], output0.shape[1], 4])
conf   = gs.Variable("conf",   dtype=output0.dtype, shape=[output0.shape[0], output0.shape[1], 1])
clsid  = gs.Variable("classId",  dtype=output0.dtype, shape=[output0.shape[0], output0.shape[1], 1])
coeffs = gs.Variable("coeffs", dtype=output0.dtype, shape=[output0.shape[0], output0.shape[1], 32])

graph.nodes.append(gs.Node(
    op="Split",
    attrs={"axis": 2, "split": [4,1,1,32]},
    inputs=[output0],
    outputs=[boxes, conf, clsid, coeffs]
))

# 2) Flatten prototypes: [B,32,H,W] -> [B,32,HW]
shape_p = gs.Node(op="Shape", inputs=[output1], outputs=[gs.Variable("shape_p", dtype=np.int64)])
graph.nodes.append(shape_p)
# Gather H (idx=2) and W (idx=3), then Mul -> HW
h = gs.Variable("H", dtype=np.int64); w = gs.Variable("W", dtype=np.int64); hw = gs.Variable("HW", dtype=np.int64)
graph.nodes += [
    gs.Node(op="Gather", attrs={"axis":0}, inputs=[shape_p.outputs[0], gs.Constant("", np.array(2, np.int64))], outputs=[h]),
    gs.Node(op="Gather", attrs={"axis":0}, inputs=[shape_p.outputs[0], gs.Constant("", np.array(3, np.int64))], outputs=[w]),
    gs.Node(op="Mul", inputs=[h, w], outputs=[hw])
]
# Make reshape shape [B,32,HW]
B = gs.Variable("B", dtype=np.int64)
P = gs.Variable("P", dtype=np.int64)

graph.nodes += [
    gs.Node(op="Gather", attrs={"axis":0}, inputs=[shape_p.outputs[0], gs.Constant("", np.array(0, np.int64))], outputs=[B]),
    gs.Node(op="Gather", attrs={"axis":0}, inputs=[shape_p.outputs[0], gs.Constant("", np.array(1, np.int64))], outputs=[P]),
]
shape_bph = gs.Variable("shape_bph", dtype=np.int64)
graph.nodes.append(gs.Node(
    op="Concat", attrs={"axis":0},
    inputs=[B, P, hw],
    outputs=[shape_bph]
))
p_flat = gs.Variable("P_flat", dtype=output1.dtype, shape=None)
graph.nodes.append(gs.Node(op="Reshape", inputs=[output1, shape_bph], outputs=[p_flat]))

# 3) MatMul: [B,N,32] x [B,32,HW] -> [B,N,HW]
y = gs.Variable("Y", dtype=output0.dtype, shape=None)
graph.nodes.append(gs.Node(op="MatMul", inputs=[coeffs, p_flat], outputs=[y]))

# Reshape back to [B,N,H,W]
shape_output0 = gs.Variable("shape_output0", dtype=np.int64)
shape_bnhw = gs.Variable("shape_bnhw", dtype=np.int64)
# Build [B, N, H, W] from known dims
n = gs.Variable("N", dtype=np.int64)

graph.nodes += [
    gs.Node(op="Gather", attrs={"axis":0}, inputs=[gs.Node(op="Shape", inputs=[output0], outputs=[shape_output0]).outputs[0], gs.Constant("", np.array(1, np.int64))], outputs=[n]),
    gs.Node(op="Concat", attrs={"axis":0}, inputs=[B, n, h, w], outputs=[shape_bnhw]),
]
masks = gs.Variable("masks", dtype=output0.dtype, shape=None)
graph.nodes.append(gs.Node(op="Reshape", inputs=[y, shape_bnhw], outputs=[masks]))

# Optional sigmoid
masks_sig = gs.Variable("masks_sig", dtype=output0.dtype, shape=[output0.shape[0], output0.shape[1], output1.shape[2], output1.shape[3]])
graph.nodes.append(gs.Node(op="Sigmoid", inputs=[masks], outputs=[masks_sig]))


# Expose as new outputs (keep old ones too if you want)
graph.outputs = [boxes, clsid, conf, masks_sig]

onnx.save(gs.export_onnx(graph), "yolo_project/finetuning_yolov11n/weights/last_modified.onnx")
