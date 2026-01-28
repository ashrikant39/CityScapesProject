import tensorrt as trt
import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit  # Automatically initializes CUDA driver

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

# 1. Create builder, network, config
builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(flags=1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

layers = [obj for obj in dir(network) if 'add' in obj]
config = builder.create_builder_config()

# 2. Define input tensor
input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1,))

# 3. Add constant +1
const_1 = np.array([1.0], dtype=np.float32)
const_layer = network.add_constant(shape=(1,), weights=const_1)

# 4. Add elementwise sum: input + 1
add_layer = network.add_elementwise(input_tensor, const_layer.get_output(0), trt.ElementWiseOperation.SUM)
add_layer.get_output(0).name = "output"
network.mark_output(add_layer.get_output(0))

# 5. Build engine and create context
engine = builder.build_engine_with_config(network, config)
context = engine.create_execution_context()

# 6. Allocate device memory
h_input = np.array([42.0], dtype=np.float32)
h_output = np.empty_like(h_input)

d_input = cuda.mem_alloc(h_input.nbytes)
d_output = cuda.mem_alloc(h_output.nbytes)

# 7. Transfer input to device
cuda.memcpy_htod(d_input, h_input)

# 8. Execute inference
bindings = [int(d_input), int(d_output)]
context.execute_v2(bindings)

# 9. Transfer output back
cuda.memcpy_dtoh(h_output, d_output)
print(f"Input: {h_input[0]}, Output: {h_output[0]}")
