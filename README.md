# Yuvraj Singh Bhadoria

**LLM Inference / Serving Engineer** · Triton/CUDA Kernels · Gurgaon, India · open to remote/global roles

I optimize production LLM serving and write low-level kernels. 4+ years across vLLM, SGLang, TensorRT-LLM, CUDA/Triton, KV-cache, quantization, and speculative decoding. I care about measurable wins, reproducible benchmarks, and explicit caveats.

[Resume](https://github.com/YuvrajSinghBhadoria2/YuvrajSinghBhadoria2/blob/main/Yuvraj_Singh_Bhadoria_Resume.pdf) · [LinkedIn](https://linkedin.com/in/yuvraj-singh-bhadoria) · [Email](mailto:yuvrajsinghbhado2030@gmail.com) · [Inference Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/) · [GitHub](https://github.com/YuvrajSinghBhadoria2)

**Stack:** Python, C/C++, CUDA, Triton, PyTorch · vLLM, SGLang, TensorRT-LLM, llama.cpp · PagedAttention, continuous batching, KV-cache, speculative decoding, FP8/INT8/INT4 · Nsight Systems/Compute, roofline analysis, Kubernetes/Docker.

## Focus

- **Serving performance:** TTFT/TPOT/throughput, continuous batching, KV-cache behavior, quantization, speculative decoding.
- **Low-level kernels/systems:** Triton/CUDA attention kernels, CPU AVX2 inference paths, roofline-driven optimization.
- **Working style:** baseline first, fixed setup, measured before/after, reproducible artifacts, explicit limits.

---

## Selected Impact

| Area | Result | Context |
|---|---:|---|
| Production latency & cost | **p95 800 ms → <300 ms (−62%)**; serving cost **−25%** | vLLM scheduler/KV-cache tuning with prefix caching for a 10k+ user internal assistant, Bank of America |
| GPU fleet efficiency | **32-GPU utilization 36% → 74%** | Bin-packing model replicas and scheduling workloads on Kubernetes, Kipi.ai (WNS), client: Cisco |
| Multi-GPU decode | **p95 decode latency −42%** vs TP=2 | Llama-3.3-70B, TP=4, H100, tuned NCCL over NVLink |
| Fused kernel latency | **0.42 ms → 0.14 ms (3.0×)** | Fused RMSNorm + RoPE Triton kernel, AMD MI300X, `[4, 2048, 8192]` FP16, versus PyTorch eager; verified against reference |
| Disaggregated serving | **TPOT p99 −34%** at 40 ms SLO; **TTFT p99 overhead <5%** | vLLM prefill/decode disaggregation, 8× AMD MI300X, TP=4 prefill + TP=4 decode, BF16, Llama-3.3-70B |
| Throughput | **Peak throughput +40%** | H100 SXM5, chunked prefill + CUDA graphs + FP8, validated with Nsight profiling |

## Flagship Projects

| Project | What it is | Evidence | Write-up |
|---|---|---|---|
| **[Torchless](https://github.com/YuvrajSinghBhadoria2/torchless)** | From-scratch CPU AVX2 Q8_0/Q4_0 LLM decode engine in C (no PyTorch/ggml/BLAS). | 64/64 and 62/64 greedy-parity checks; ~1.10–1.16× vs llama.cpp CPU (135M); Q4_0 1.60× over Q8_0. | [Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/torchless/) |
| **[Grammar-Aware Speculative Decoding](https://github.com/YuvrajSinghBhadoria2/grammar-spec-decode)** | Diagnosed why speculative decoding collapses under JSON-schema constraints and fixed it by masking EAGLE3 draft logits with the xgrammar bitmask. | Acceptance 1.44 → 1.97 tok/proposal (+37%); TPOT up to 1.31× vs unmasked at K=3, 5, 7. | [Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/grammar-spec-decode/) |
| **[LLM Serving Performance: Roofline to SLO](https://github.com/YuvrajSinghBhadoria2/vllm-inference-profiling)** | Roofline-to-SLO profiling of vLLM serving for Qwen2.5-7B on A100 80GB. | Prefill 84% MFU at 8K; decode 12.5 ms ITL (~60% of HBM peak); at c=64, 18 of 26 ms/step was CPU engine overhead. | [Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/vllm-inference-profiling/) |
| **[Ternary](https://github.com/YuvrajSinghBhadoria2/ternary)** | From-scratch BitNet b1.58 2B inference engine in C + AVX2 (GGUF I2_S, ternary GEMV, full forward pass). | 13.79 tok/s on i7-9750H; 16.24 GB/s effective (~85% of measured DRAM wall); parity `r=1.000000000000`, max \|Δ\|=4.77e-7. | [Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/ternary-bitnet/) |
| **[Triton Attention Kernels](https://github.com/YuvrajSinghBhadoria2/triton-attention-kernels)** | Fused FlashAttention-2-style prefill, split-KV flash decoding, and paged-KV attention (GQA-aware), validated against PyTorch SDPA from 1K to 16K. | ~10.2× less prefill memory at 4K (4.46 GB → 0.44 GB); split-KV decode 1.14 ms → 0.40 ms on T4; naive attention OOMs at 8K. | [Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/triton-attention-kernels/) |

Also: **[inferlast](https://github.com/YuvrajSinghBhadoria2/inferlast)** — CPU-first inference optimizer with honest benchmarking (91 tests, PyPI); **[speculative-decoding-engine](https://github.com/YuvrajSinghBhadoria2/speculative-decoding-engine)** — distribution-preserving speculative decoding with n-gram drafting.

> **Hardware context:** kernel benchmarks on NVIDIA T4; fused RMSNorm + RoPE on AMD MI300X; serving experiments on A100 80GB, H100, and 8× AMD MI300X; CPU engines on an i7-9750H. Results are measured unless marked otherwise.

## Open Source

### Merged upstream PRs (9)

| Repo | PR | Contribution |
|---|---|---|
| vllm-project/vllm | [#57035](https://github.com/vllm-project/vllm/pull/57035) | Treat `max_tokens` as an output upper bound, not an input-space reservation |
| ModelTC/LightLLM | [#1547](https://github.com/ModelTC/LightLLM/pull/1547) | Guard `thinker_config` text-config lookup |
| fla-org/flash-linear-attention | [#1837](https://github.com/fla-org/flash-linear-attention/pull/1837) | Correct `prepare_sequence_ids` for zero-length sequences |
| rekursiv-ai/priml | [#556](https://github.com/rekursiv-ai/priml/pull/556) | FP4 (E2M1) KV-cache rows, token agreement, cache-ladder results |
| rekursiv-ai/priml | [#557](https://github.com/rekursiv-ai/priml/pull/557) | Fused Triton attention over packed FP4 cache |
| rekursiv-ai/priml | [#516](https://github.com/rekursiv-ai/priml/pull/516) | INT8 KV-cache experiment |
| rekursiv-ai/priml | [#485](https://github.com/rekursiv-ai/priml/pull/485) | Inference baseline experiment |
| rekursiv-ai/priml | [#379](https://github.com/rekursiv-ai/priml/pull/379) | Price a decode step from KV-cache geometry |
| rekursiv-ai/priml | [#378](https://github.com/rekursiv-ai/priml/pull/378) | Name PCIe form factors in the cost device table |

### Open upstream PRs (inference / kernels)

| Repo | PR | Focus | Status |
|---|---|---|---|
| NVIDIA/TransformerEngine | [#3988](https://github.com/NVIDIA/TransformerEngine/pull/3988) | Validate `num_cols` divisibility in permutation index kernels; 4 regression tests | MERGEABLE |
| flashinfer-ai/flashinfer | [#10328](https://github.com/flashinfer-ai/flashinfer/pull/10328) | Treat `+inf` as non-sentinel in `OnlineSoftmax`; regression test | MERGEABLE |
| flashinfer-ai/flashinfer | [#10488](https://github.com/flashinfer-ai/flashinfer/pull/10488) | Make CUTLASS fused MoE tuning config call-local; CPU regression test | Open |
| ModelTC/LightLLM | [#1782](https://github.com/ModelTC/LightLLM/pull/1782) | Honor `x_stride1` in RMSNorm normalize pass | MERGEABLE |
| sgl-project/sglang | [#55794](https://github.com/sgl-project/sglang/pull/55794) | Fix Mamba `extra_buffer_lazy` peak slot ratio | Open |

Also open: LiteLLM [#56275](https://github.com/BerriAI/litellm/pull/56275) (accept `24:00` as end of day in off-peak pricing hours).

## Writing

**Blog series:** [yuvrajsinghbhadoria2.github.io/llm-inference-blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/)

- [Torchless: Q8_0/Q4_0 CPU inference in C + AVX2](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/torchless/) — from-scratch decode path, memory-bandwidth roofline, parity checks, and limits.
- [BitNet b1.58 on a laptop CPU](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/ternary-bitnet/) — GGUF I2_S format, AVX2 ternary GEMV, roofline, thread scaling, parity.
- [Grammar-aware speculative decoding](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/grammar-spec-decode/) — xgrammar-masked EAGLE3 drafting for JSON/tool-calling; measured gains and negative results.
- [LLM serving performance: roofline to SLO](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/vllm-inference-profiling/) — prefill/decode roofline, concurrency scaling, and CPU overhead on A100 + vLLM.
- [The three attention kernels behind LLM inference](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/triton-attention-kernels/) — fused prefill, split-KV decode, paged-KV attention in Triton.
- [KV-cache quantization: the experiments](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/kv-cache-quant/) — FP16/INT8/INT4/2-bit tradeoffs, KIVI-style layout, quality checks.
- [Why LLM inference is expensive](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/inference-basics/) — prefill vs decode, memory bandwidth, and KV cache.

**Notes:** I include setup, raw measurements/artifacts where available, and explicit limits.

## Experience

**Kipi.ai (WNS) — client: Cisco** · LLM Inference / Serving Engineer · Jun 2026 – Present  
Multi-GPU serving, GPU scheduling, and Triton kernels for enterprise LLM inference.

**Bank of America** · ML Engineer, LLM Inference · Jun 2025 – May 2026  
vLLM scheduler/KV-cache optimization, latency/cost reduction, and production benchmarking.

**PolicyBazaar** · ML Engineer · Feb 2025 – May 2025  
LLM fine-tuning and low-latency deployment for insurance support workflows.

**Infosys** · Data Scientist · Dec 2022 – Feb 2025  
Production ML pipelines and model benchmarking for enterprise clients.

**Education:** B.Tech in Computer Science and Engineering, Rustamji Institute of Technology (2018–2022), CGPA 8.57/10.

## Currently

Open to **LLM Inference Engineer / LLM Inference Optimization / AI Infra (Inference) / ML Systems Engineer** roles — remote or hybrid/global.  
I focus on measurable performance wins, reproducible benchmarks, and clear limits. If you're building inference infrastructure, send a role link and one PR that matters to your team.
