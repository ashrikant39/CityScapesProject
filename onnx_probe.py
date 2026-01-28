# onnx_probe_coeffs.py
import onnx, numpy as np, onnx_graphsurgeon as gs
from onnx import shape_inference, numpy_helper as nh

SRC = "yolo_project/finetuning_yolov11n/weights/last_nmsTrue.onnx"
DST = "yolo_project/finetuning_yolov11n/weights/probe_coeffs.onnx"

m = onnx.load(SRC); g = gs.import_onnx(m)

o0 = next(t for t in g.outputs if "output0" in t.name)  # [B,N,38]
# Hard split: [4,1,1,32]
boxes_gpt    = gs.Variable("boxes_gpt",    dtype=o0.dtype)
conf_gpt     = gs.Variable("conf_gpt",     dtype=o0.dtype)
class_gpt    = gs.Variable("class_gpt",    dtype=o0.dtype)
coeffs_gpt32 = gs.Variable("coeffs_gpt32", dtype=o0.dtype)

g.nodes.append(gs.Node(
    "Split", name="node_of_split_probe",
    inputs=[o0],
    outputs=[boxes_gpt, conf_gpt, class_gpt, coeffs_gpt32],
    attrs={"axis": 2, "split": [4, 1, 1, 32]},
))

# Expose just these four
g.outputs = [boxes_gpt, class_gpt, conf_gpt, coeffs_gpt32]

mo = gs.export_onnx(g)
mo = shape_inference.infer_shapes(mo)
onnx.save(mo, DST)
print("Saved probe:", DST)
