# MS (Mad Shift) quantization

MS (Mad Shift) is a GGUF weight format for llama.cpp created by **Matthew Priester**
([GitHub](https://github.com/devvexus), [ORCID 0009-0000-0032-5292](https://orcid.org/0009-0000-0032-5292)). At the same file
size, MS files stay much closer to the original model than standard K-/I-quants and unsloth's dynamic quants: on Qwen3.5-2B,
4.5-9.4x lower KL divergence to the BF16 model than unsloth's smallest file of the same or larger size; on
Qwen3.8-27B, 1.61-2.31x lower than unsloth's UD3 file of about the same size (revision 4ca72078, August 2026).

Models: [huggingface.co/devvexus](https://huggingface.co/devvexus) ("MS Quants" collection).

## Format

- **Types:** `MS_C1` ... `MS_C6` (k = 1..6 bits per weight; type ids 201..206, the block 200..215 is reserved for MS), file type 200.
  These are the "Gen 2" ids. Files made for release 1 (ms-v1.0) use 43..48 and file type 42 ("Gen 1"), ids upstream now gives to
  other types. They keep loading: in a file with `msffn.*` keys the loader reads 43..48 as MS_C1..MS_C6 and file type 42 as 200
  (files without `msffn.*` keys are read as upstream reads them). `python gguf-py/gguf/scripts/gguf_ms_migrate.py <gen1.gguf>
  <gen2.gguf>` can also rewrite the header of a copy for good (the data stays byte-identical); it is optional.
- **Block:** 512 weights along a row: fp16 scale `d`, 16-bit field holding the 14-bit start state `s0`, then 511 k-bit symbols
  (MSB first, k zero pad bits): k + 0.0625 bits per weight.
- **Decode** (the bitshift-trellis construction and the computed "1MAD" decoding function described in QTIP): for each weight, `s = ((s << k) | symbol) & 0x3FFF`
  (the first weight uses `s0`); `x = 34038481 * s + 76625530 (mod 2^32)`; `w = (byte0(x) + byte1(x) + byte2(x) + byte3(x) - 510) * d`.
  Every weight's state is the 14-bit window of the block's bit stream that ends at its symbol, so weights decode independently.
- **Rotation:** each MS tensor stores the codes of `W R`, where `R` is a random Hadamard rotation given by `prism.hadamard.*`
  metadata (block sizes, sign vectors); the graph rotates the input instead (`(W R)(R^T x) = W x`).
- **Split tables / heads:** an embedding table or output head may be stored as two tensors (`token_embd` + `token_embd_lo`,
  `output` + `output_lo`): the most frequent tokens at a higher k, the rest lower (the stored-row order is in
  `msffn.emb_split_order`); logits come out in vocabulary order.
- **Attribution keys** in released files: `general.author`, `general.url`, `general.description`.

## Run

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release   # or without -DGGML_CUDA=ON for CPU only
cmake --build build --config Release -j
./build/bin/llama-cli -m <MS file>.gguf -ngl 99
```

On ARM CPUs the default fast path rounds activations to 8 bits, as llama.cpp does for its own quantized types, which raises the KL divergence slightly; `--no-repack` selects the exact path, which matched the CUDA build in our test.

## MSX8: INT8 prompt processing (CUDA)

MSX8 runs MS prompt processing on the GPU's INT8 tensor cores. It covers the dense matmuls of batches of more than 64 tokens. MS weights are decoded on the fly; no INT8 copy of the model is stored, and the GGUF file is unchanged.

- **What changes numerically:** each decoded weight row and each activation column is rounded to int8 with a per-row or per-column scale. Products are summed exactly in int32.
  - KL divergence on Qwen3.8-27B MS4.3 goes from 0.0031 to 0.0038. For comparison, NVFP4 is at 0.0422.
  - Token generation (batches of 64 tokens or fewer) is unchanged.
- **Where it is on by default:** GPUs of compute capability 8.9 (RTX 40 series and other Ada GPUs) and 12.1 (GB10 / DGX Spark). It was measured on these: bit-exact against a CPU reference of the same arithmetic, clean under compute-sanitizer, and faster than the default path.
  - On other NVIDIA GPUs with compute capability 8.0 or newer (RTX 30, A100, H100, RTX 50, B200), `GGML_CUDA_MMMS_INT8=1` turns it on. It is not on by default there until it has been measured.
  - B300 is meant to run MSX8 as FP8 and stays off unless forced.
  - With verbose logging (`-lv 4` in llama-cli/server/perplexity, `-v` in llama-bench), the log shows the state of each GPU (`mmms_use_int8: ...`, `mmms_i8_fused_max_n: ...`).
- **Speed (RTX 4080 SUPER, Qwen3.8-27B MS2.7, llama-bench):** pp512 1997 -> 3075 t/s, pp2048 1965 -> 2999 t/s.
- **Environment variables:**

  | Variable | Effect |
  |---|---|
  | `GGML_CUDA_MMMS_INT8=0` / `=1` | Off everywhere / on wherever supported. |
  | `GGML_CUDA_MMMS_INT8_MIN=<n>` | Batches of more than n tokens use it (default 64). |
  | `GGML_CUDA_MMMS_INT8_FUSED_MAX_N=<n>` | Batches up to n use the fused kernel and larger ones the sliced pipeline. Default: 512 on GB10, 0 elsewhere. |
  | `GGML_CUDA_MMMS_INT8_PIPE=0` | Fused kernel only. |
  | `GGML_CUDA_MMMS_INT8_GRAPHS=0` / `=1` | CUDA graphs inside the pipeline off / on. Default: on, except on cc 12.1. |
  | `GGML_CUDA_MMMS_INT8_SERIAL=1` / `=0` | Run the pipeline on the compute stream only / on its side streams too. Default: side streams, except on cc 12.1. |

  On cc 12.1 (CUDA 13.4), full-model runs of the multi-stream pipeline showed rare, tiny run-to-run differences (about 1e-5 in perplexity). There it runs on one stream and without its graphs by default. That was measured: identical results in 24/24 runs. It costs up to about 5 % at pp2048 (still +45 % over the A16 path) and nothing at pp1024; batches of 512 tokens or fewer use the fused kernel there.
  | `GGML_CUDA_MMMS_INT8_LT_TIME=1`, `_LT_LOG=1` | cuBLASLt algorithm: time the candidates (default: the heuristic's first) / log the choice. |

- **Memory:** the pipeline needs some extra VRAM for its working buffers (see below). If a model only just fits, lower `-ngl` or set `GGML_CUDA_MMMS_INT8=0`.
- **Not covered:** MoE expert matmuls of MS models (`MUL_MAT_ID`) keep the existing MS kernels. Multi-GPU splits and Linux builds have not been tested yet. On Ada GPUs it was measured on an RTX 4080 SUPER (64 MB L2); other Ada GPUs run the same path, so far unmeasured.
- **Known limitation:** the per-row weight scales of model weights are computed at first use and cached. If a program rewrites a loaded model's weight buffers in place after prompts have run (llama.cpp's tools do not), ggml CUDA graphs captured before the rewrite would still read the old scales. Use `GGML_CUDA_MMMS_INT8=0` or `GGML_CUDA_DISABLE_GRAPHS=1` for that case.

## Credit

MS uses the bitshift-trellis construction and the 1MAD decoding function described in QTIP: A. Tseng, Q. Sun, D. Hou, C. De Sa, *QTIP: Quantization with Trellises and Incoherence
Processing*, NeurIPS 2024, [arXiv:2406.11235](https://arxiv.org/abs/2406.11235). The MS format, its llama.cpp integration and
the MS files are by Matthew Priester; see `NOTICE`. The Qwen3.8-27B MS files also contain some tensors taken unchanged from
unsloth's GGUFs (see their model card).
