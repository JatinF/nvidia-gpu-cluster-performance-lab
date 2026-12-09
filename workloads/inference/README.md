# Inference workloads

Start a small open-weight model first, then point `gpulab benchmark --suite inference` at it.

```bash
# vLLM (OpenAI-compatible server)
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000 --max-num-seqs 64
gpulab benchmark --suite inference --engine vllm --endpoint http://localhost:8000 \
  --model Qwen/Qwen2.5-0.5B-Instruct --concurrency 1 4 16 64 --requests 128 --cost-per-gpu-hour 2.5

# TensorRT-LLM (trtllm-serve exposes the same OpenAI-compatible API)
trtllm-serve Qwen/Qwen2.5-0.5B-Instruct --port 8000
gpulab benchmark --suite inference --engine tensorrt-llm --endpoint http://localhost:8000

# NVIDIA NIM container (OpenAI-compatible on port 8000)
gpulab benchmark --suite inference --engine nim --endpoint http://localhost:8000 --model <nim-model-name>

# Triton Inference Server with a TensorRT-LLM/vLLM backend (generate_stream endpoint)
gpulab benchmark --suite inference --engine triton --endpoint http://localhost:8000 --model ensemble
```

If the endpoint is not reachable the result is recorded as `SKIPPED` with the reason. The
`simulated` engine is a latency model for exercising the pipeline; its output is always tagged
`synthetic_fixture`. KV-cache utilization and preemption counts come from the engine's own
`/metrics` endpoint (for vLLM: `vllm:gpu_cache_usage_perc`, `vllm:num_preemptions_total`).
