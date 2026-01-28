import onnx, numpy as np, onnx_graphsurgeon as gs
from onnx import shape_inference

SRC = "yolo_project/finetuning_yolov11n/weights/last_nmsTrue.onnx"
DST = "yolo_project/finetuning_yolov11n/weights/last_modified_preNMS_masks.onnx"

# ---- Load with shapes inferred so dim_params are available
model = onnx.load(SRC)
model = shape_inference.infer_shapes(model)
graph = gs.import_onnx(model)

# Grab original outputs (for H,W and prototypes); DON'T rely on output0 for coeffs when nms=True
output1 = [t for t in graph.outputs if "output1" in t.name][0]   # [B, 32, H, W] prototypes

# Helper: make a rank-1 int64 Slice of one dim from a Shape() tensor
def slice_dim(shape_tensor, idx, name):
    starts = gs.Constant("", np.array([idx], np.int64))
    ends   = gs.Constant("", np.array([idx+1], np.int64))
    axes   = gs.Constant("", np.array([0], np.int64))
    steps  = gs.Constant("", np.array([1], np.int64))
    out = gs.Variable(name, dtype=np.int64, shape=[1])
    graph.nodes.append(gs.Node("Slice", inputs=[shape_tensor, starts, ends, axes, steps], outputs=[out]))
    return out

# Helper: build GatherND indices [M,3] from columns (b, c, i)
def build_gathernd_indices(b_col, c_col, i_col, name):
    # b_col, c_col, i_col are [M,1] INT64
    return gs.Node(
        "Concat", attrs={"axis": 1},
        inputs=[b_col, c_col, i_col],
        outputs=[gs.Variable(name, dtype=np.int64)]
    )

# ---- Find NMS nodes (per image)
nms_nodes = [n for n in graph.nodes if n.op == "NonMaxSuppression"]

# ---- For each NMS node, wire: gather boxes/scores/classes/coeffs and compute masks
new_outputs = []

# Shapes for proto (H, W)
shape_o1 = gs.Variable("shape_o1", dtype=np.int64)
graph.nodes.append(gs.Node("Shape", inputs=[output1], outputs=[shape_o1]))
H1 = slice_dim(shape_o1, 2, "H")   # [1]
W1 = slice_dim(shape_o1, 3, "W")   # [1]

for b, nms in enumerate(nms_nodes):
    # NMS inputs:
    #   boxes_in  : [1, S, 4]
    #   scores_in : [1, C, S]
    import pdb; pdb.set_trace()
    boxes_in  = nms.inputs[0]
    scores_in = nms.inputs[1]
    idx_out   = nms.outputs[0]     # [M,3] (b, class, box)

    # 0) Split indices columns: [M,3] -> [M,1] each
    bci = [gs.Variable(f"nms{b}_col{i}", dtype=np.int64) for i in range(3)]
    graph.nodes.append(gs.Node("Split", attrs={"axis": 1, "split": [1,1,1]},
                               inputs=[idx_out], outputs=bci))
    b_col, c_col, i_col = bci  # [M,1], [M,1], [M,1]

    # 1) Gather KEPT BOXES: Gather along axis=1 on boxes_in [1,S,4] with i_col (squeeze indices to 1D)
    i_1d = gs.Variable(f"nms{b}_i_1d", dtype=np.int64)
    graph.nodes.append(gs.Node("Squeeze", attrs={"axes": [1]}, inputs=[i_col], outputs=[i_1d]))  # [M]
    kept_boxes = gs.Variable(f"kept_boxes_b{b}", dtype=boxes_in.dtype)  # [1,M,4]
    graph.nodes.append(gs.Node("Gather", attrs={"axis": 1}, inputs=[boxes_in, i_1d], outputs=[kept_boxes]))
    # Optional: squeeze batch dim -> [M,4]
    kept_boxes_s = gs.Variable(f"kept_boxes_b{b}_s", dtype=boxes_in.dtype)
    graph.nodes.append(gs.Node("Squeeze", attrs={"axes": [0]}, inputs=[kept_boxes], outputs=[kept_boxes_s]))
    new_outputs.append(kept_boxes_s)

    # 2) Gather KEPT SCORES (scalar per det): scores_in is [1,C,S], need GatherND with indices [M,3] = [0,c,i]
    # Build a zeros column for batch=0 (since per-image NMS uses batch=1)
    zeros_b = gs.Constant(f"zeros_b{b}", np.zeros((1,), dtype=np.int64))  # broadcast later
    # Tile zeros to [M,1] via Add with 0*i_col (cheap trick using Add with itself)
    # Simpler: Create a Shape(M) path—TRT-friendly alternative is to use b_col (which is already [M,1] with zeros)
    b_for_gnd = b_col  # already [M,1], value 0
    idx_nd = gs.Variable(f"gnd_idx_b{b}", dtype=np.int64)
    graph.nodes.append(build_gathernd_indices(b_for_gnd, c_col, i_col, f"gnd_idx_b{b}"))
    kept_scores = gs.Variable(f"kept_scores_b{b}", dtype=scores_in.dtype)
    graph.nodes.append(gs.Node("GatherND", inputs=[scores_in, idx_nd], outputs=[kept_scores]))  # [M]

    # 3) KEPT CLASSES: we already have c_col; squeeze to [M] INT64 (or cast to INT32/FP32 later)
    kept_classes = gs.Variable(f"kept_classes_b{b}", dtype=np.int64)
    graph.nodes.append(gs.Node("Squeeze", attrs={"axes": [1]}, inputs=[c_col], outputs=[kept_classes]))
    new_outputs.append(kept_scores)
    new_outputs.append(kept_classes)

    # 4) Find PRE-NMS COEFFS aligned to boxes_in's candidate axis (S)
    #    Strategy: scan tensors for a rank-3 variable with shape [1, S, 32] or [1, S, >=32] (we'll slice last 32).
    cand_dim = boxes_in.shape[1]  # symbolic like 'NonZero_...__d1'
    coeff_src = None
    big_src   = None
    for v in graph.tensors().values():
        s = v.shape
        if not s or len(s) != 3:  # want [1, S, *]
            continue
        if s[0] != 1:  # per-image tensors
            continue
        # match the candidate axis by symbolic name
        if s[1] == cand_dim:
            # exact 32
            if s[2] == 32:
                coeff_src = v
                break
            # larger vector; remember to slice later
            if isinstance(s[2], (int, np.integer)) and s[2] >= 32:
                big_src = v
    if coeff_src is None:
        if big_src is None:
            raise RuntimeError(f"[b{b}] Could not find a pre-NMS coeffs tensor shaped [1,{cand_dim},32] or [1,{cand_dim},>=32].")
        # slice last 32 channels along last axis from big_src
        last32 = gs.Variable(f"coeffs_pre_b{b}", dtype=big_src.dtype)
        axis_last = len(big_src.shape) - 1
        # dynamic end via Shape/Gather can upset TRT; try negative indices is unsupported in ONNX Slice.
        # We assume YOLO head packs [4 | C | 32] so coeffs start at known offset = 4+C.
        # Try to infer C from scores_in second dim:
        C = scores_in.shape[1]  # should be int (e.g., 3)
        if not isinstance(C, (int, np.integer)):
            raise RuntimeError(f"[b{b}] Class count is dynamic; please set C explicitly.")
        start = 4 + int(C)
        end   = start + 32
        graph.nodes.append(gs.Node(
            "Slice",
            inputs=[
                big_src,
                gs.Constant("", np.array([start], np.int64)),
                gs.Constant("", np.array([end],   np.int64)),
                gs.Constant("", np.array([axis_last], np.int64)),
                gs.Constant("", np.array([1], np.int64)),
            ],
            outputs=[last32]
        ))
        coeff_src = last32  # [1,S,32]

    # 5) Gather KEPT COEFFS along candidate axis with i_1d: [1,S,32] -> [1,M,32]
    kept_coeffs = gs.Variable(f"kept_coeffs_b{b}", dtype=coeff_src.dtype)
    graph.nodes.append(gs.Node("Gather", attrs={"axis": 1}, inputs=[coeff_src, i_1d], outputs=[kept_coeffs]))

    # 6) Slice prototypes for batch b: output1[b:b+1] -> [1,32,H,W] -> [1,32,HW]
    proto_b = gs.Variable(f"proto_b{b}", dtype=output1.dtype)
    graph.nodes.append(gs.Node(
        "Slice",
        inputs=[output1,
                gs.Constant("", np.array([b], np.int64)),
                gs.Constant("", np.array([b+1], np.int64)),
                gs.Constant("", np.array([0], np.int64)),
                gs.Constant("", np.array([1], np.int64))],
        outputs=[proto_b]
    ))
    proto_flat = gs.Variable(f"proto_flat_b{b}", dtype=output1.dtype)
    # safer for TRT: constant reshape [1,32,H*W] requires H & W known; if dynamic, use [0,0,-1]
    # Here H/W are usually static from your export; we still build [0,0,-1]
    graph.nodes.append(gs.Node(
        "Reshape",
        inputs=[proto_b, gs.Constant("", np.array([0, 0, -1], np.int64))],
        outputs=[proto_flat]
    ))  # [1,32,HW]

    # 7) Mix masks: [1,M,32] x [1,32,HW] -> [1,M,HW] -> [1,M,H,W] -> squeeze to [M,H,W]
    y_hw = gs.Variable(f"Y_hw_b{b}", dtype=coeff_src.dtype)
    graph.nodes.append(gs.Node("MatMul", inputs=[kept_coeffs, proto_flat], outputs=[y_hw]))  # [1,M,HW]
    # reshape to [1,M,H,W]
    shape_bmhwb = gs.Variable(f"shape_bmhwb{b}", dtype=np.int64)
    graph.nodes.append(gs.Node("Concat", attrs={"axis": 0}, inputs=[gs.Constant("", np.array([1], np.int64)),
                                                                    gs.Variable(f"M_dim_placeholder_b{b}", dtype=np.int64),  # left as unknown; reshape can still take [-1]
                                                                    H1, W1], outputs=[shape_bmhwb]))
    # Simpler: use [-1] trick to avoid building M explicitly
    kept_masks_4d = gs.Variable(f"kept_masks_4d_b{b}", dtype=coeff_src.dtype)
    graph.nodes.append(gs.Node("Reshape",
                               inputs=[y_hw, gs.Constant("", np.array([0, -1, 0, 0], np.int64))],
                               outputs=[kept_masks_4d]))
    kept_masks = gs.Variable(f"kept_masks_b{b}", dtype=coeff_src.dtype)
    graph.nodes.append(gs.Node("Squeeze", attrs={"axes": [0]}, inputs=[kept_masks_4d], outputs=[kept_masks]))  # [M,H,W]
    new_outputs.append(kept_masks)

# Expose the per-batch outputs; you can keep original outputs too if desired
graph.outputs = new_outputs

onnx.save(gs.export_onnx(graph), DST)
print("Saved to", DST)
