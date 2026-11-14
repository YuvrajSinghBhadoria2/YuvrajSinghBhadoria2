# Yuvraj Singh Bhadoria
LLM Inference Optimization Engineer: kernels, serving, and quantization for production LLM systems.

---

## Work That Matters

| Project | What It Is | Stack | Result |
|---------|------------|-------|--------|
| **[Triton Attention Kernels](https://github.com/YuvrajSinghBhadoria2/triton-attention-kernels)** | Fused FA2-style prefill, split-KV flash decoding, and paged-KV attention (GQA-aware), verified against PyTorch SDPA from 1K to 16K context | Triton, Nsight Compute, NVIDIA T4 | ~10× less prefill memory than naive attention at 4K (4.46 GB to 0.44 GB); decode 1.14 to 0.40 ms at 1K context (1 to 32 KV splits) |
| **Grammar-Aware Speculative Decoding** | Masks EAGLE3 draft logits with the xgrammar bitmask so speculation survives JSON schemas | vLLM, xgrammar, EAGLE3, Qwen2.5-7B, A100 | Acceptance 1.44 to 1.97 tokens per proposal (+37%); TPOT up to 1.19× vs unmasked |
| **LLM Serving Performance: Roofline to SLO** | Roofline analysis of vLLM serving on A100 80GB and 2×T4 (TP-2) | vLLM, NCCL, Nsight | Prefill 84% MFU at 8K; decode at 60% of HBM peak; 18 of 26 ms/step was CPU engine overhead at concurrency 64 |
| **[FP4 KV-Cache for llama.cpp](https://github.com/YuvrajSinghBhadoria2/fp4-kvcache-llama-cpp)** (design / prototype) | ~3.5× KV compression targeting Blackwell via FP4 E2M1 + MXFP4 conversion for native FP4 MMA | CUDA, PTX, MXFP4, llama.cpp internals | ~1152 vs 4096 B/token (~3.5×); FP16-dequantize fallback runs at ~40-60% of FP16 speed; native FP4 throughput projected (simulated), hardware validation pending. Upstream PR: [llama.cpp #31291](https://github.com/ggml-org/llama.cpp/pull/31291) |
| **[Speculative Decoding Engine](https://github.com/YuvrajSinghBhadoria2/speculative-decoding-engine)** | From-scratch n-gram + EAGLE-style drafters with distribution-preserving verification | Python, PyTorch | 1.5-2× speedup train-free; 2-3× with a trained drafter |
| **[inferlast](https://github.com/YuvrajSinghBhadoria2/inferlast)** | CPU-first optimizer with honest benchmarking, quantization quality auditing, and GPU-worthiness estimation | Python, llama.cpp, vLLM | Catches false wins from noise; emits deploy-ready configs |
| **[Flash Attention Benchmark](https://github.com/YuvrajSinghBhadoria2/flash-attention-triton-cuda-benchmark)** | Reproducible, roofline-grounded comparison: Triton vs CUDA vs SDPA | Triton, CUDA, Nsight Compute | Benchmark methodology reused across projects |

---

## Measured Results

| Metric | Baseline | Optimized | Method |
|--------|----------|-----------|--------|
| KV-cache memory | 4096 B/token (FP16) | ~1152 B/token (~3.5×) | FP4 E2M1 quantization (prototype) |
| Prefill memory, 4K context | 4.46 GB (naive attention) | 0.44 GB (~10× less) | Triton FA2 online softmax; naive attention runs out of memory at 8K |
| Decode latency, 1K context | 1.14 ms (1 KV split) | 0.40 ms (~2.8×) | Split-KV flash decoding, 32 splits |
| Decode latency vs PyTorch SDPA (T4) | 1.0× (SDPA) | 0.78× at 2K; 1.16 to 1.34× at 4K-16K | Triton split-KV decode; faster only at 2K, slower at longer context |
| Speculative decoding under JSON schema | 0.97× (unmasked EAGLE3 vs no speculation) | Acceptance 1.44 to 1.97 tokens/proposal; TPOT up to 1.19× vs unmasked | xgrammar bitmask on draft logits |
| A100 80GB serving (vLLM) | n/a | Prefill 84% MFU at 8K; decode 12.5 ms ITL (60% of HBM peak) | Roofline analysis |
| 2×T4 TP-2, Qwen2.5-7B | n/a | TTFT p50/p99 60.5 / 78.9 ms; TPOT 51.7 ms | 100 streaming requests × 128 tokens |
| Speculative decoding (own engine) | 1.0× | 1.5-2× | n-gram drafter + rejection sampling |
| CPU llama.cpp decode | baseline | ~4× faster | Thread, quantization and batch tuning |

---

## Technical Stack

**Kernels & Quantization**
CUDA • PTX (MMA) • Triton • ROCm • FP4 E2M1 • MXFP4 • UE8M0 • FlashAttention-2 • Paged Attention • Split-KV

**Frameworks & Serving**
vLLM • SGLang • TensorRT-LLM • llama.cpp • NCCL • Ray Serve • FastAPI • Docker • Kubernetes

**Profiling & Methodology**
Nsight Systems / Compute • Roofline Analysis • Memory Bandwidth Optimization • Quantization Quality Auditing • Reproducible Benchmarking

**Core ML**
PyTorch • torch.compile • Hugging Face • Speculative Decoding (EAGLE3) • GQA • KV-Cache Management • Prefix Caching

> **Hardware context:** Kernel benchmarks were run on an NVIDIA T4. Serving and speculative-decoding experiments used an A100 80GB and 2×T4. The FP4 KV-cache work is a design/prototype pending Blackwell hardware access.

---

## Open Source Contributions

| Project | PR | Change | Status |
|---------|----|--------|--------|
| vLLM | [#57035](https://github.com/vllm-project/vllm/pull/57035) | Treat `max_tokens` as an output upper bound, not an input-space reservation | Merged |
| vLLM | [#63479](https://github.com/vllm-project/vllm/pull/63479) | MoE tensor-parallel collective optimization via output-projection sharding | Submitted |
| vLLM | [#63798](https://github.com/vllm-project/vllm/pull/63798) | Sliding-window prefix cache fix (right-expansion for stride-based probing) | Submitted |
| vLLM | [#64912](https://github.com/vllm-project/vllm/pull/64912) | Triton MoE fix: naive block assignment only at batch=1 (8-52% decode speedup on bandwidth-limited GPUs) | Submitted |
| rekursiv-ai/priml | [#556](https://github.com/rekursiv-ai/priml/pull/556) | FP4 (E2M1) KV-cache rows, token-agreement metric, and measured KV-cache results | Merged |
| llama.cpp | [#31291](https://github.com/ggml-org/llama.cpp/pull/31291) | FP4 E2M1 KV-cache quantization targeting Blackwell | Submitted |
| KTransformers | [#2259](https://github.com/kvcache-ai/ktransformers/pull/2259), [#2261](https://github.com/kvcache-ai/ktransformers/pull/2261), [#2262](https://github.com/kvcache-ai/ktransformers/pull/2262), [#2263](https://github.com/kvcache-ai/ktransformers/pull/2263), [#2265](https://github.com/kvcache-ai/ktransformers/pull/2265), [#2267](https://github.com/kvcache-ai/ktransformers/pull/2267) | AVX2 FP8 / INT4 MoE kernels, MXFP4 / MXFP8 / RAWINT4 conversion, macOS CPU detection, MoE wrapper fixes | Submitted |

---

## Writing

- [FP4 E2M1 to MXFP4 Conversion Mathematics](https://github.com/YuvrajSinghBhadoria2/fp4-kvcache-llama-cpp/blob/main/upstream-pr/MXFP4_CONVERSION_MATH.md): why Blackwell requires MXFP4 for native FP4 MMA, UE8M0 scale encoding, conversion algorithms
- [Triton Flash Attention Kernel Walkthrough](https://github.com/YuvrajSinghBhadoria2/triton-attention-kernels): kernel structure, online softmax, split-KV parallelism, paged attention block tables
- [Honest Benchmarking Methodology](https://github.com/YuvrajSinghBhadoria2/inferlast): framework overhead measurement, quantization quality via logit cosine, trust-check for false wins

---

## Experience

**Kipi.ai (a WNS company)**: LLM Inference & GPU Kernel Engineer (Jun 2026 - Present)
Multi-GPU serving, GPU scheduling, and Triton kernels for an enterprise client.

**Bank of America**: ML Engineer, LLM Inference (Jun 2025 - May 2026)
LLM serving optimization: vLLM / TensorRT-LLM deployment, quantization, latency and cost reduction.

**PolicyBazaar**: ML Engineer (Feb 2025 - May 2025)
LLM fine-tuning and low-latency deployment for insurance support.

**Infosys**: Data Scientist (Dec 2022 - Feb 2025)
Production ML pipelines and model benchmarking for enterprise clients.

---

## Seeking

**Senior / Staff Inference Optimization Engineer** at companies building LLM serving infrastructure, custom AI silicon, or compiler stacks. Remote / Hybrid.

---

## Connect

[LinkedIn](https://linkedin.com/in/yuvraj-singh-bhadoria) • [Email](mailto:yuvrajsinghbhado2030@gmail.com)
