# mnist.cu

A small autograd tensor library written from scratch in CUDA C++, used to train a 784-128-10 MLP on MNIST. There is no PyTorch or cuBLAS: every forward kernel, every backward kernel and the SGD update are hand-written in `tensor.cu`, and the backward pass is a recursive walk over a graph of `Tensor` nodes. It is a compact way to see what a framework does between `loss.backward()` and the weight update.

## How it works

**Tensors.** `Arr` holds a host `std::vector<float>` and a device buffer (`unique_ptr` with a `cudaFree` deleter), plus shape and row-major strides. `Tensor` pairs a `data` and a `grad` `Arr` with an `OpType` and up to three pointers to its parent tensors. Each op function (`matmul`, `relu`, ...) runs a kernel and returns a new `Tensor` that records its op and parents.

**Ops with backward support** (wired into `backward()`):

| Op | Forward kernel | Backward |
| --- | --- | --- |
| `matmul` | `matmul_kernel`, naive one thread per output element, 32x32 blocks | `matmul_transpose` for dA = dC * B^T and `transpose_matmul` for dB = A^T * dC |
| `relu` | `relu_kernel` | `relu_backward_kernel`, accumulates `dout` where the output is positive |
| `logsoftmax` | `logsoftmax_kernel`, one thread per row, max-subtracted | `logsoftmax_backward_kernel`: `dout - softmax * sum(dout)` per row |
| `mul` | `mul_kernel`, elementwise | two `mul_kernel` launches, one per parent |
| `mean` | `mean_kernel`, one block with a shared-memory `atomicAdd` | `mean_backward_kernel`, `dout / n` |
| SGD | `update_weights_kernel`: `w -= lr * grad`, then zeroes the gradient | none |

`backward(t)` switches on `t->op`, runs that op's backward, then recurses into each parent. It does not do a topological sort, so it is correct only for graphs where each node has one consumer, which holds for this MLP.

**Standalone ops, not part of autograd.** `softmax` (forward-only, `softmax_kernel`, used by the accuracy helper), and `im2col`, `col2im`, `conv2d` (im2col followed by `matmul`, plus bias), `conv_transpose` and `max_pool_kernel`. None of these record an `OpType` or have a backward. `max_pool`, `cat` and `argmax` are declared in `tensor.cuh` but have no implementation, and `max_pool_kernel` has no host wrapper. The convolution functions compile but were not run (see Limitations).

**Training loop (`main.cpp`).**

- Data: `mnist_train.csv` (60000 rows) and `mnist_test.csv` (10000 rows), 785 columns each: label then 784 pixels, pixels divided by 255. Labels are stored as one-hot rows with `-1` at the label position.
- Model: `w1` is 784x128, `w2` is 128x10, no biases. Weights use a Kaiming-uniform initialization with seed 42.
- Forward: `matmul -> relu -> matmul -> logsoftmax -> mul(labels) -> mean`. Because the labels are `-1`, the mean of the product is the negative log-likelihood averaged over all `B * 10` entries, which is the usual cross-entropy divided by 10.
- Hyperparameters, fixed in `main()`: batch size 128, learning rate 0.2, 5000 iterations, plain SGD. The loss is a mean over all B x 10 entries of `logsoftmax * target`, which scales the gradient down by 1/1280, so the step size is larger than usual.
- Batches: sampled on the host without replacement within a batch (fixed seed 0) and copied to the GPU each iteration.
- Output: prints `batch: <i> loss: <value>` every 100 iterations, then the total training time.

## Build and run

Requires the CUDA toolkit and an NVIDIA GPU.

```sh
./download.sh                 # fetches mnist_train.csv and mnist_test.csv with curl
./build.sh                    # nvcc -std=c++17 -o train tensor.cu main.cpp -O3 --expt-relaxed-constexpr
./train
```

`build.sh` does not set an architecture. To target a specific GPU, add a flag, for example for sm_86:

```sh
nvcc -std=c++17 -arch=sm_86 -O3 --expt-relaxed-constexpr -o train tensor.cu main.cpp
```

Run `./train` from the directory that contains the two CSV files.

After training, `main()` evaluates the 784-128-10 MLP on the 10,000 test images.

## Results

RTX 3090, CUDA 12.8, `-arch=sm_86`, 5000 iterations of batch 128 (about 10.7 epochs):

| Learning rate | Test accuracy | Training time |
| --- | --- | --- |
| 0.005 (previous default) | 81.19% | 8.1 s |
| 0.05 | 90.99% | 6.6 s |
| 0.2 (default) | 94.05% | 6.7 s |

The model has no biases and uses plain SGD, so it stays below the 97-98% a tuned MLP of this size reaches.

## File layout

| File | Contents |
| --- | --- |
| `tensor.cuh` | `Arr`, `Tensor`, `OpType`, kernel and op declarations |
| `tensor.cu` | Kernels, forward ops, backward ops, SGD update, softmax, im2col/col2im/conv/max-pool kernels |
| `main.cpp` | CSV loading, batching, initialization, training loop, accuracy helper, timer |
| `build.sh` | One-line `nvcc` build |
| `download.sh` | Downloads the MNIST CSVs from python-course.eu |

## Limitations

- Kernels are naive: no tiling, no shared-memory matmul, `mean` uses a single block, `logsoftmax` uses one thread per row.
- Memory: each iteration allocates new tensors and device buffers for the whole graph.
- Convolution, transposed convolution and max-pool are not differentiable and are untested. `col2im` is a block-reshape, not the scatter-add inverse of `im2col`, so it is not the gradient of `im2col`.
- Hyperparameters are compile-time constants in `main.cpp`.
- `download.sh` depends on a third-party host for the CSV files.
