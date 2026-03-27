// Simple elementwise operations for smoke-testing IREE end-to-end.
// Compile with: iree-compile simple_add.mlir --iree-hal-target-backends=llvm-cpu \
//               --iree-input-type=linalg-on-tensors -o simple_add.vmfb
// Run with: iree-run-module --module=simple_add.vmfb --function=add_f32 \
//           --input="4xf32=[1,2,3,4]" --input="4xf32=[10,20,30,40]"

module @simple_ops {

  // Element-wise float32 addition
  func.func @add_f32(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %empty = tensor.empty() : tensor<4xf32>
    %result = linalg.map { arith.addf }
        ins(%a, %b : tensor<4xf32>, tensor<4xf32>)
        outs(%empty : tensor<4xf32>)
    return %result : tensor<4xf32>
  }

  // Element-wise float32 multiply-add: c = a * b + c
  func.func @muladd_f32(%a: tensor<256xf32>,
                         %b: tensor<256xf32>,
                         %c: tensor<256xf32>) -> tensor<256xf32> {
    %mul = tensor.empty() : tensor<256xf32>
    %product = linalg.map { arith.mulf }
        ins(%a, %b : tensor<256xf32>, tensor<256xf32>)
        outs(%mul : tensor<256xf32>)
    %result_buf = tensor.empty() : tensor<256xf32>
    %result = linalg.map { arith.addf }
        ins(%product, %c : tensor<256xf32>, tensor<256xf32>)
        outs(%result_buf : tensor<256xf32>)
    return %result : tensor<256xf32>
  }

  // ReLU: max(x, 0)
  func.func @relu_f32(%x: tensor<256xf32>) -> tensor<256xf32> {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<256xf32>
    %result = linalg.map
        ins(%x : tensor<256xf32>)
        outs(%empty : tensor<256xf32>)
        (%in: f32) {
          %cmp = arith.maximumf %in, %zero : f32
          linalg.yield %cmp : f32
        }
    return %result : tensor<256xf32>
  }

}
