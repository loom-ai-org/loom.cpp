# The NPU program

`gemm_bfp16_m512.pdi` (the configuration of the array: cores, routes, DMAs) and `gemm_bfp16_m512.insts.bin`
(the instruction stream of one dispatch) are embedded in `libggml-xdna2.so`. Together they compute
`out[m][n] = sum_k a[m][k] * w[n][k]` on eight columns of four AIE2P cores: activations and weights in BFP16,
the result in FP32, up to 512 rows for each pass over the weights.

They are unmodified files of the [ggml-xdna](https://github.com/jeff-roche/ggml-xdna) v0.9.1 release
(`share/ggml-xdna/kernels/bfp16-4x8-v4-m512/q4_xdna2_gemm_runtime.{pdi,insts.bin}`), Copyright (c) ggml-xdna
contributors, MIT OR Apache-2.0, used under MIT (`LICENSE-ggml-xdna`).

| file | sha256 |
|---|---|
| `gemm_bfp16_m512.pdi` | `a7a26515b122dd31ce46301399d2d6abb13da74390cddd8e957004fea488aa13` |
| `gemm_bfp16_m512.insts.bin` | `8bcd5b63559b9181df825ed52296a32777502de3a3586e4acd7ae23d87d61e5c` |

The sources are in `kernels/aie2p` of that repository (`q4_xdna2_array.py`, `q4_xdna2_gemm_kernel.cc`,
`build_catalog.py`); they build with MLIR-AIE and Peano in the container its `Containerfile` describes. Nothing
here needs those tools.
