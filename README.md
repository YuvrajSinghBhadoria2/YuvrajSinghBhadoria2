# Yuvraj Singh Bhadoria

**LLM Inference & GPU Kernel Engineer** · Gurgaon, India · open to remote/global roles

I work on making LLM serving faster, cheaper, and measurable — from Triton/CUDA kernels and KV-cache paths to from-scratch CPU inference engines. 4+ years across production ML, LLM serving, and GPU performance work. Merged upstream fixes in **vLLM**, **LightLLM**, and **rekursiv-ai/priml**.

[LinkedIn](https://linkedin.com/in/yuvraj-singh-bhadoria) · [Email](mailto:yuvrajsinghbhado2030@gmail.com) · [Inference Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/) · [GitHub](https://github.com/YuvrajSinghBhadoria2)

**Stack:** Python, C/C++, CUDA, Triton, PyTorch · vLLM, SGLang, TensorRT-LLM, llama.cpp · PagedAttention, continuous batching, KV-cache, speculative decoding, FP8/INT8/INT4 · Nsight Systems/Compute, roofline analysis, Kubernetes/Docker.

---

## Selected Work

| Project | What it is | Evidence |
|---|---|---|
| **[Triton Attention Kernels](https://github.com/YuvrajSinghBhadoria2/triton-attention-kernels)** | Fused FlashAttention-2-style prefill, split-KV flash decoding, and paged-KV attention (GQA-aware), validated against PyTorch SDPA from 1K to 16K context. | ~10.2× less prefill memory at 4K (4.46 GB → 0.44 GB); split-KV decode 1.14 ms → 0.40 ms on T4; naive attention OOMs at 8K. |
| **[Grammar-Aware Speculative Decoding](https://github.com/YuvrajSinghBhadoria2/grammar-spec-decode)** | Diagnosed why speculative decoding collapses under JSON-schema constraints and fixed it by masking EAGLE3 draft logits with the xgrammar bitmask. | Acceptance 1.44 → 1.97 tokens/proposal (+36.5%); TPOT up to 1.31× vs unmasked; restores output validity on hard schemas. |
| **[LLM Serving Performance: Roofline to SLO](https://github.com/YuvrajSinghBhadoria2/vllm-inference-profiling)** | Roofline-to-SLO profiling of vLLM serving for Qwen2.5-7B on A100 80GB. | Prefill 84% MFU at 8K; decode 12.5 ms ITL (~60% of HBM peak); at concurrency 64, 18 of 26 ms/step was CPU engine overhead. |
| **[Ternary](https://github.com/YuvrajSinghBhadoria2/ternary)** | From-scratch BitNet b1.58 2B inference engine in C + AVX2: GGUF I2_S parser, ternary GEMV, full transformer forward pass, no PyTorch/ggml/GPU. | 13.79 tok/s on i7-9750H; 16.24 GB/s effective (~85% of measured DRAM wall); parity `r=1.000000000000`, max \|Δ\|=4.77e-7. |
| **[Torchless](https://github.com/YuvrajSinghBhadoria2/torchless)** | From-scratch CPU AVX2 Q8_0/Q4_0 decode engine in ~1k lines of C, no torch/ggml/BLAS. | 64/64 and 62/64 greedy-parity checks; ~1.10–1.16× vs llama.cpp CPU (135M); Q4_0 1.60× over Q8_0. |

Also: **[inferlast](https://github.com/YuvrajSinghBhadoria2/inferlast)** — CPU-first inference optimizer with honest benchmarking (91 tests, PyPI); **[speculative-decoding-engine](https://github.com/YuvrajSinghBhadoria2/speculative-decoding-engine)** — distribution-preserving speculative decoding with n-gram drafting.

## Benchmarks

| Metric | Baseline | Result | Context |
|---|---:|---:|---|
| Prefill memory, 4K context | 4.46 GB (naive) | 0.44 GB (~10.2× less) | Triton FA2-style prefill, T4 |
| Decode latency, 1K context | 1.14 ms (1 split) | 0.40 ms | Split-KV flash decoding, 32 splits, T4 |
| Spec decode under JSON schema | 0.97× vs no-spec | 1.44 → 1.97 accept/proposal; up to 1.31× TPOT | xgrammar-masked EAGLE3, A100 80GB |
| vLLM serving, Qwen2.5-7B | — | 84% MFU prefill @8K; 12.5 ms ITL decode (~60% HBM) | A100 80GB, roofline analysis |
| BitNet b1.58 CPU decode | — | 13.79 tok/s; 16.24 GB/s; ~85% DRAM wall | i7-9750H, 1.18 GB/token |
| CPU decode vs llama.cpp | llama.cpp | ~1.10–1.16× (135M); Q4_0 1.60× over Q8_0 | Torchless, C + AVX2, 4 threads |

> **Hardware context:** kernel benchmarks on NVIDIA T4; serving and speculative-decoding experiments on A100 80GB and 2×T4; CPU engines on an i7-9750H. Results are measured unless marked otherwise.

## Open Source

| Project | Contribution | Status |
|---|---|---|
| vLLM | [#57035](https://github.com/vllm-project/vllm/pull/57035) — treat `max_tokens` as an output upper bound, not an input-space reservation | Merged |
| LightLLM | [#1547](https://github.com/ModelTC/LightLLM/pull/1547) — guard `thinker_config` text-config lookup | Merged |
| rekursiv-ai/priml | [#556](https://github.com/rekursiv-ai/priml/pull/556) — FP4 (E2M1) KV-cache rows, token-agreement metric, measured KV-cache results | Merged |
| vLLM | [#62873](https://github.com/vllm-project/vllm/pull/62873), [#63479](https://github.com/vllm-project/vllm/pull/63479), [#63798](https://github.com/vllm-project/vllm/pull/63798) — grammar-masked draft logits, TP MoE collective sharding, sliding-window prefix-cache fix | Closed after review |
| KTransformers | [#2259](https://github.com/kvcache-ai/ktransformers/pull/2259), [#2261](https://github.com/kvcache-ai/ktransformers/pull/2261), [#2263](https://github.com/kvcache-ai/ktransformers/pull/2263), [#2262](https://github.com/kvcache-ai/ktransformers/pull/2262), [#2265](https://github.com/kvcache-ai/ktransformers/pull/2265), [#2267](https://github.com/kvcache-ai/ktransformers/pull/2267) — AVX2 FP8/INT4 MoE kernels, MXFP4/MXFP8/RAWINT4 conversion, macOS CPU detection, MoE fixes | 3 open · 3 closed |

## Writing

- [BitNet b1.58 on a laptop CPU: a ternary inference engine in C and AVX2](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/ternary-bitnet/) — format, kernel, roofline, thread scaling, parity, and limitations.
- [LLM Inference Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/) — KV-cache quantization, Triton attention kernels, and inference optimization notes.
- [Triton attention kernel walkthrough](https://github.com/YuvrajSinghBhadoria2/triton-attention-kernels) — online softmax, split-KV decoding, and paged attention.
- [Honest benchmarking methodology](https://github.com/YuvrajSinghBhadoria2/inferlast) — framework overhead, quantization quality, and false-win detection.

## Experience

**Kipi.ai (WNS) — client: Cisco** · LLM Inference & GPU Kernel Engineer · Jun 2026 – Present  
Multi-GPU serving, GPU scheduling, and Triton kernels for enterprise LLM inference.

**Bank of America** · ML Engineer, LLM Inference · Jun 2025 – May 2026  
vLLM scheduler/KV-cache optimization, latency/cost reduction, and production benchmarking.

**PolicyBazaar** · ML Engineer · Feb 2025 – May 2025  
LLM fine-tuning and low-latency deployment for insurance support workflows.

**Infosys** · Data Scientist · Dec 2022 – Feb 2025  
Production ML pipelines and model benchmarking for enterprise clients.

## Currently

Open to **LLM Inference Engineer / GPU Kernel Engineer / ML Systems Engineer** roles — remote or hybrid/global.  
If you're building inference infrastructure, I'd be glad to connect.
