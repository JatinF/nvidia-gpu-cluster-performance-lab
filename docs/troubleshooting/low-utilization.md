# Low GPU utilization, storage, memory and inference saturation

- **GPU-UTIL-001 (input pipeline):** low GPU utilization while CPU is high and data-wait time dominates.
  Raise DataLoader `num_workers`, use pinned memory and prefetch, or use DALI; check storage throughput.
- **GPU-STOR-001 (checkpoint/storage):** slow checkpoint write or read, or fio below target. Use parallel or
  asynchronous checkpointing, a local NVMe staging tier, or GPUDirect Storage where supported.
- **GPU-MEM-001 (memory pressure):** OOMs or framebuffer near full. Use activation checkpointing, FSDP
  sharding, smaller micro-batches with accumulation, or lower precision.
- **GPU-INF-001 (KV-cache saturation):** P95 latency climbs as concurrency grows, with high KV-cache use and
  queueing. Tune `max_num_seqs` and `gpu_memory_utilization`, use quantized KV cache, or add replicas.
