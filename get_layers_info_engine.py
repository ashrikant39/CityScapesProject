import tensorrt as trt
import sys
import json


logger = trt.Logger(trt.Logger.INFO)
with open(sys.argv[1], "rb") as f, trt.Runtime(logger) as runtime:
    engine = runtime.deserialize_cuda_engine(f.read())
    
inspector = engine.create_engine_inspector()

# You can also pretty-print JSON if you want structured access:
json_str = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
layers_info = json.loads(json_str)
breakpoint()

for i, layer in enumerate(layers_info["Layers"]):
    print(f"{i}: {layer['name']} | type={layer['type']}")