import tensorrt as trt
import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit  # Automatically initializes CUDA driver

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

# 1. Create builder, network, config
builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(flags=1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
config = builder.create_builder_config()

# 2. Define input tensor
input_tensor = network.add_input(name="input", dtype=trt.float16, shape=(1,5,128,128))

# 3. Add constant +1
kernel = trt.Weights(np.random.randn(10,5,3,3).astype(np.float16))
bias = trt.Weights(np.zeros(10, dtype=np.float16))
# const_layer = network.add_constant(shape=(1,), weights=const_1)
conv_layer = network.add_convolution_nd(
    input=input_tensor,
    num_output_maps=10,
    kernel_shape=trt.Dims([3, 3]),
    kernel=kernel,
    bias=bias
    )
conv_layer.stride_nd = (1,1)
# 4. Add elementwise sum: input + 1
conv_layer.get_output(0).name = "output"
network.mark_output(conv_layer.get_output(0))

# 5. Build engine and create context
engine = builder.build_engine_with_config(network, config)
context = engine.create_execution_context()

# 6. Allocate device memory
h_input = np.random.randn(1,5,128,128).astype(np.float16)

output_shape = context.get_tensor_shape("output")

h_output = np.empty(output_shape, dtype=np.float16)

d_input = cuda.mem_alloc(h_input.nbytes)
d_output = cuda.mem_alloc(h_output.nbytes)

# 7. Transfer input to device   
cuda.memcpy_htod(d_input, h_input)

# 8. Execute inference
bindings = [int(d_input), int(d_output)]
context.set_input_shape("input", h_input.shape)
context.execute_v2(bindings)

# 9. Transfer output back
cuda.memcpy_dtoh(h_output, d_output)
print(f"Input: {h_input[0]}, Output: {h_output[0]}")
