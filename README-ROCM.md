# Qwen3.8-27B QSA on ROCm

This tree is [kuraneko1/Qwen3.8-27B-QSA-llama.cpp](https://github.com/kuraneko1/Qwen3.8-27B-QSA-llama.cpp)
(at `7b3daac`) ported to build and run on ROCm/HIP. It runs the
`Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf` model on an RX 7900 XT (gfx1100) and on CPU.

## Build

```sh
cmake -B build-hip -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 \
      -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip -j3 --target llama
```

The `llama` library is the supported target here. The fork's `llama-server` embeds a Web UI whose asset
fetch does not resolve against the current upstream UI build, so the server is not part of this port yet.

## What the port changes

- `a7-route.cuh` includes the ROCm runtime instead of `cuda_runtime.h`.
- `__ldcg` and `__dp4a` have HIP fallbacks (`ldcg_compat`, `qsa_dp4a`).
- Every `__shfl*_sync` / `__ballot_sync` call uses a 64-bit mask and an explicit width, which is what HIP requires.
- `allreduce-p2p.cu`, `a7-gdn.cu` and `moe-f16tc.cu` are CUDA-only; they are excluded from the HIP build and
  their symbols are stubbed in `hip-stubs.cpp`. None of them is used by the dense Qwen3.8-27B path.
- `tools/CMakeLists.txt` no longer adds the UI subdirectory.

## Measured on RX 7900 XT (gfx1100), UD-Q4_K_M

Prefill of a 684-token Finnish prompt, one ubatch:

| configuration | prefill |
| --- | --- |
| CPU, 4 threads | 55.6 tok/s |
| ROCm, ubatch 512, portable dp4a | 385 tok/s |
| ROCm, ubatch 512, `v_dot4_i32_i8` via `__builtin_amdgcn_sdot4` | 568 tok/s |
| ROCm, ubatch 1024 | 857 tok/s |
| ROCm, ubatch 2048 | 1634 tok/s |

The QSA indexer's int8 dot product now uses the RDNA3 integer dot instruction when it is available, and
falls back to the portable unpack otherwise.

## Additions over the upstream fork

- `llama_model_get_token_embd(model, id, out, n)` returns one row of the token embedding matrix as f32,
  dequantised by the engine, so callers never need to reimplement block dequantisation.

## Known issue: 4-bit fine-tuning on ROCm

`bitsandbytes` 0.50.2 builds and runs on this stack, but its **NF4 4-bit path returns wrong values**: against a
bf16 reference on a real `q_proj` weight (5120x2560), `Linear4bit` has a relative error of **0.97**, while
`Linear8bitLt` has **0.014** and HQQ 4-bit has **0.09**. A 4-bit model loaded through bnb therefore generates
gibberish. Use HQQ or int8 for quantised inference or training on ROCm.

## Verified

`libllama` loads the model and produces a token on both backends:

```
n_params 27.0B
tokens 7
next token 198 = '\n'
```
