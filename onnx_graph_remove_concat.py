import onnx, numpy as np, onnx_graphsurgeon as gs
from onnx_graphsurgeon.exporters.onnx_exporter import dtype_to_onnx
import pdb

model = onnx.load("yolo_project/finetuning_yolov11n/weights/best_nmsFalse.onnx")
graph = gs.import_onnx(model)

# Grab original outputs by name (adjust names if different)
output0 = [t for t in graph.outputs if "output0" in t.name][0]  # [B,N,38]
output1 = [t for t in graph.outputs if "output1" in t.name][0]  # [B,32,H,W]


concat_nodes = [node for node in graph.nodes if node.op == "Concat"]
final_concat_node = concat_nodes[-1]
# pdb.set_trace()

boxes, cls_scores, mask_coeffs = final_concat_node.inputs

# Remove the concat
graph.nodes.remove(final_concat_node)

# Make those inputs new graph outputs
graph.outputs = [
    gs.Variable("boxes",      dtype=boxes.dtype,      shape=boxes.shape),
    gs.Variable("cls_scores", dtype=cls_scores.dtype, shape=cls_scores.shape),
    gs.Variable("mask_coeffs",dtype=mask_coeffs.dtype,shape=mask_coeffs.shape),
]

# Connect the variables to the actual tensors
graph.outputs[0].inputs = [boxes]
graph.outputs[1].inputs = [cls_scores]
graph.outputs[2].inputs = [mask_coeffs]

pdb.set_trace()
# Clean up and save
graph.cleanup().toposort()
onnx.save(gs.export_onnx(graph), "yolo_project/finetuning_yolov11n/weights/best_nmsFalse_concat_removed.onnx")