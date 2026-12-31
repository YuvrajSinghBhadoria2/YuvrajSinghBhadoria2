# Yuvraj Singh Bhadoria

**LLM Post-Training / RL Systems Engineer** · SFT · GRPO/RLVR · Verifiers & Evals · Inference Systems · Gurgaon, India (open to remote/global)

I build and evaluate post-training pipelines for LLMs (SFT/GRPO, verifier-driven RL) and optimize LLM inference systems (vLLM, CUDA/Triton, KV cache, speculative decoding). I care about measurable results, reproducible runs, and explicit caveats.

[Resume](https://github.com/YuvrajSinghBhadoria2/YuvrajSinghBhadoria2/blob/main/Yuvraj_Singh_Bhadoria_LLM_Inference_resume_posttraining.pdf) · [LinkedIn](https://linkedin.com/in/yuvraj-singh-bhadoria) · [Email](mailto:yuvrajsinghbhado2030@gmail.com) · [Inference Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/) · [GitHub](https://github.com/YuvrajSinghBhadoria2)

**Core stack:** Python, PyTorch, Hugging Face Transformers, TRL, PEFT/LoRA, FSDP · SFT, DPO, GRPO, RLVR · deterministic verifiers/evals, reward design, dataset curation · vLLM, KV cache, continuous batching, speculative decoding, quantization (FP8/INT8) · CUDA, Triton, Nsight, roofline profiling · Linux, Docker, Kubernetes · lm-eval, pytest, Git

## Focus

- **Post-training / RLVR:** SFT/DPO/GRPO pipelines with deterministic verifiers, reward shaping, SFT quality gates, and fixed evals (reproducible, no LLM judge).
- **RL systems & evaluation:** trajectory/data generation, per-case failure analysis, regression gates, and honest run reporting.
- **Inference systems:** vLLM serving performance (TTFT/TPOT/throughput), KV-cache/prefix caching, batching, speculative decoding, quantization.
- **GPU / systems:** CUDA/Triton kernels, Nsight profiling, and performance debugging.
- **Working style:** baseline first, fixed setup, measured before/after, reproducible artifacts, explicit limits.

---

## Selected Projects

| Project | What it is | Measured evidence |
|---|---|---|
| **[Verifiable Support-Agent Post-Training (RLVR)](https://github.com/YuvrajSinghBhadoria2/grpo-verifiable-rewards)** | Deterministic-verifier post-training for a tool-using support agent (SFT → GRPO, no LLM judge). | Base **0%** (100% invalid actions) → SFT **93%** → **GRPO 95%** on fixed 100-case eval (A100-40GB, Qwen2.5-1.5B-Instruct, same checkpoint/eval); escalate recall 0.788→0.848, invalid/policy 7%→5%, no refund/replacement regression. Failed GRPO attempts logged. |
| **[Grammar-Aware Speculative Decoding](https://github.com/YuvrajSinghBhadoria2/grammar-spec-decode)** | Diagnosed speculative-decoding collapse under JSON-schema constraints; fixed by masking EAGLE3 draft logits with xgrammar bitmask. | Acceptance 1.44 → 1.97 tok/proposal (+37%); TPOT up to 1.31× vs unmasked at K=3,5,7. [Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/grammar-spec-decode/) |
| **[LLM Serving Performance: Roofline to SLO](https://github.com/YuvrajSinghBhadoria2/vllm-inference-profiling)** | Roofline-to-SLO profiling of vLLM serving for Qwen2.5-7B on A100 80GB. | Prefill 84% MFU at 8K; decode 12.5 ms ITL (~60% of HBM peak); at c=64, 18 of 26 ms/step was CPU engine overhead. [Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/vllm-inference-profiling/) |
| **[MOSAIC](https://github.com/YuvrajSinghBhadoria2/mosaic)** | Adaptive KV-cache tiering for CPU LLM inference (C++17 block manager + Python serving scheduler over patched llama.cpp). | 213 C++ checks pass; adaptive 0.80× vs best lossless static under workload shift (CI [0.646, 0.952]); token-exact 64/64; negative results kept. [Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/mosaic/) |
| **[Kernelwright](https://github.com/YuvrajSinghBhadoria2/kernelwright)** | Evolutionary Triton kernel search gated by bootstrap CI (accept only statistically real wins). | Real T4 run (72 candidates, 8 generations): `softmax_rows` 1.54× (CI 1.07–2.07, accepted); `silu_mul` rejected; `rmsnorm` no all-shapes-correct candidate. [Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/kernelwright/) |
| **[Torchless](https://github.com/YuvrajSinghBhadoria2/torchless)** | From-scratch CPU AVX2 Q8_0/Q4_0 LLM decode engine in C (no PyTorch/ggml/BLAS). | 64/64 and 62/64 greedy-parity checks; ~1.10–1.16× vs llama.cpp CPU (135M); Q4_0 1.60× over Q8_0. [Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/torchless/) |
| **[Triton Attention Kernels](https://github.com/YuvrajSinghBhadoria2/triton-attention-kernels)** | Fused FlashAttention-2-style prefill, split-KV decode, paged-KV attention (GQA-aware). | ~10.2× less prefill memory at 4K; split-KV decode 1.14 ms → 0.40 ms on T4; naive attention OOMs at 8K. [Blog](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/triton-attention-kernels/) |

## Selected Open Source

- [vLLM #57035](https://github.com/vllm-project/vllm/pull/57035) — treat `max_tokens` as an output upper bound, not an input-space reservation.
- [LightLLM #1547](https://github.com/ModelTC/LightLLM/pull/1547) — guard `thinker_config` text-config lookup.
- [flash-linear-attention #1837](https://github.com/fla-org/flash-linear-attention/pull/1837) — correct `prepare_sequence_ids` for zero-length sequences.
- [priml #556](https://github.com/rekursiv-ai/priml/pull/556) / [#557](https://github.com/rekursiv-ai/priml/pull/557) — FP4/INT8 KV-cache experiments, fused Triton FP4 attention, and cost utilities (5 merged PRs).

## Selected Impact

| Area | Result | Context |
|---|---:|---|
| Production latency & cost | **p95 800 ms → <300 ms (−62%)**; serving cost **−25%** | vLLM scheduler/KV-cache tuning with prefix caching for a 10k+ user internal assistant, Bank of America |
| GPU fleet efficiency | **32-GPU utilization 36% → 74%** | Bin-packing model replicas and scheduling workloads on Kubernetes, Kipi.ai (WNS), client: Cisco |
| Multi-GPU decode | **p95 decode latency −42%** vs TP=2 | Llama-3.3-70B, TP=4, H100, tuned NCCL over NVLink |
| Fused kernel latency | **0.42 ms → 0.14 ms (3.0×)** | Fused RMSNorm + RoPE Triton kernel, AMD MI300X, `[4, 2048, 8192]` FP16, vs PyTorch eager |
| Disaggregated serving | **TPOT p99 −34%** at 40 ms SLO; **TTFT p99 overhead <5%** | vLLM prefill/decode disaggregation, 8× AMD MI300X, TP=4 prefill + TP=4 decode, BF16, Llama-3.3-70B |
| Throughput | **Peak throughput +40%** | H100 SXM5, chunked prefill + CUDA graphs + FP8, validated with Nsight profiling |

## Writing

- [Blog series: LLM Inference Notes](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/)
- [MOSAIC: lossless KV memory tiers for CPU LLM inference](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/mosaic/)
- [Kernelwright: evolutionary Triton kernel search, gated by statistics](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/kernelwright/)
- [Torchless: Q8_0/Q4_0 CPU inference in C + AVX2](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/torchless/)
- [Grammar-aware speculative decoding](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/grammar-spec-decode/)
- [LLM serving performance: roofline to SLO](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/vllm-inference-profiling/)
- [The three attention kernels behind LLM inference](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/triton-attention-kernels/)

## Experience

**Kipi.ai (WNS) — client: Cisco** · LLM Inference / Serving Engineer · Jun 2026 – Present  
Multi-GPU serving, GPU scheduling, and Triton kernels for enterprise LLM inference.

**Bank of America** · ML Engineer, LLM Inference · Jun 2025 – May 2026  
vLLM scheduler/KV-cache optimization, latency/cost reduction, and production benchmarking.

**PolicyBazaar** · ML Engineer · Feb 2025 – May 2025  
LLM fine-tuning and low-latency deployment for insurance support workflows.

**Infosys** · Data Scientist · Dec 2022 – Feb 2025  
Production ML pipelines and model benchmarking for enterprise clients.

**Education:** B.Tech, Computer Science and Engineering, Rustamji Institute of Technology (2018–2022), CGPA 8.57/10.

## Currently

Open to **LLM Post-Training / RL Systems / LLM Inference & ML Systems** roles (remote or hybrid/global).  
I’m especially interested in work involving SFT/GRPO/RLVR, evals and verifiers, and high-performance LLM serving.
