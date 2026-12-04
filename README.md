# Yuvraj Singh Bhadoria

**LLM Inference & GPU Kernel Engineer** · Gurgaon, India · open to remote/global roles

I optimize production LLM serving and write low-level kernels. 4+ years across vLLM, SGLang, TensorRT-LLM, CUDA/Triton, KV-cache, quantization, and speculative decoding. I care about measurable wins, reproducible benchmarks, and explicit caveats.

[Resume](https://github.com/YuvrajSinghBhadoria2/YuvrajSinghBhadoria2/blob/main/Yuvraj_Singh_Bhadoria_Resume.pdf) · [LinkedIn](https://linkedin.com/in/yuvraj-singh-bhadoria) · [Email](mailto:yuvrajsinghbhado2030@gmail.com) · [Inference Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/) · [GitHub](https://github.com/YuvrajSinghBhadoria2)

**Stack:** Python, C/C++, CUDA, Triton, PyTorch · vLLM, SGLang, TensorRT-LLM, llama.cpp · PagedAttention, continuous batching, KV-cache, speculative decoding, FP8/INT8/INT4 · Nsight Systems/Compute, roofline analysis, Kubernetes/Docker.

---

## Selected Impact

| Area | Result | Context |
|---|---:|---|
| Production latency & cost | **p95 800 ms → <300 ms (−62%)**; serving cost **−25%** | vLLM scheduler + KV-cache work for a 10k+ user assistant, Bank of America |
| GPU fleet efficiency | **32-GPU utilization 36% → 74%** | Kubernetes bin-packing and workload scheduling, Kipi.ai / Cisco |
| Multi-GPU decode | **p95 decode latency −42%** vs TP=2 | Llama-3.3-70B, TP=4, H100 + NVLink |
| Kernel latency | **0.42 ms → 0.14 ms (3.0×)** | Fused Triton RMSNorm + RoPE, H100 |
| Disaggregated serving | **TPOT p99 −34%**; SLO goodput **1.6×** | TP=4 prefill + TP=4 decode, TPOT ≤40 ms SLO |
| Throughput & occupancy | **peak throughput +40%**; SM occupancy **48% → 70%**; L2 hit rate **52% → 84%** | chunked prefill, CUDA graphs, FP8, Nsight profiling |

## Selected Projects

| Project | What it is | Evidence |
|---|---|---|
| **[Triton Attention Kernels](https://github.com/YuvrajSinghBhadoria2/triton-attention-kernels)** | Fused FlashAttention-2-style prefill, split-KV flash decoding, and paged-KV attention (GQA-aware), validated against PyTorch SDPA from 1K to 16K context. | ~10.2× less prefill memory at 4K (4.46 GB → 0.44 GB); split-KV decode 1.14 ms → 0.40 ms on T4; naive attention OOMs at 8K. |
| **[Grammar-Aware Speculative Decoding](https://github.com/YuvrajSinghBhadoria2/grammar-spec-decode)** | Diagnosed why speculative decoding collapses under JSON-schema constraints and fixed it by masking EAGLE3 draft logits with the xgrammar bitmask. | Acceptance 1.44 → 1.97 tokens/proposal (+36.5%); TPOT up to 1.31× vs unmasked; restores output validity on hard schemas. |
| **[LLM Serving Performance: Roofline to SLO](https://github.com/YuvrajSinghBhadoria2/vllm-inference-profiling)** | Roofline-to-SLO profiling of vLLM serving for Qwen2.5-7B on A100 80GB. | Prefill 84% MFU at 8K; decode 12.5 ms ITL (~60% of HBM peak); at concurrency 64, 18 of 26 ms/step was CPU engine overhead. |
| **[Ternary](https://github.com/YuvrajSinghBhadoria2/ternary)** | From-scratch BitNet b1.58 2B inference engine in C + AVX2: GGUF I2_S parser, ternary GEMV, full transformer forward pass, no PyTorch/ggml/GPU. | 13.79 tok/s on i7-9750H; 16.24 GB/s effective (~85% of measured DRAM wall); parity `r=1.000000000000`, max \|Δ\|=4.77e-7. |
| **[Torchless](https://github.com/YuvrajSinghBhadoria2/torchless)** | From-scratch CPU AVX2 Q8_0/Q4_0 decode engine in ~1k lines of C, no torch/ggml/BLAS. | 64/64 and 62/64 greedy-parity checks; ~1.10–1.16× vs llama.cpp CPU (135M); Q4_0 1.60× over Q8_0. |

Also: **[inferlast](https://github.com/YuvrajSinghBhadoria2/inferlast)** — CPU-first inference optimizer with honest benchmarking (91 tests, PyPI); **[speculative-decoding-engine](https://github.com/YuvrajSinghBhadoria2/speculative-decoding-engine)** — distribution-preserving speculative decoding with n-gram drafting.

> **Hardware context:** kernel benchmarks on NVIDIA T4; serving and speculative-decoding experiments on A100 80GB and 2×T4; CPU engines on an i7-9750H. Results are measured unless marked otherwise.

## Open Source

| Project | Contribution | Status |
|---|---|---|
| vLLM | [#57035](https://github.com/vllm-project/vllm/pull/57035) — treat `max_tokens` as an output upper bound, not an input-space reservation | Merged |
| LightLLM | [#1547](https://github.com/ModelTC/LightLLM/pull/1547) — guard `thinker_config` text-config lookup | Merged |
| rekursiv-ai/priml | [#556](https://github.com/rekursiv-ai/priml/pull/556) — FP4 (E2M1) KV-cache rows, token-agreement metric, measured KV-cache results | Merged |
| KTransformers | [#2259](https://github.com/kvcache-ai/ktransformers/pull/2259), [#2261](https://github.com/kvcache-ai/ktransformers/pull/2261), [#2263](https://github.com/kvcache-ai/ktransformers/pull/2263) — macOS CPU feature detection, MoE wrapper fix, expert discovery fix | Open |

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

**Education:** B.Tech in Computer Science and Engineering, Rustamji Institute of Technology (2018–2022), CGPA 8.57/10.

## Currently

Open to **LLM Inference Engineer / GPU Kernel Engineer / ML Systems Engineer** roles — remote or hybrid/global.  
If you're building inference infrastructure, I'd be glad to connect.
