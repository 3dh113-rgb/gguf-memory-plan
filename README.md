# gguf-memory-plan

Python CLI for **rough** local-LLM / GGUF memory planning from parameter count and a named quant.

根据参数量与量化名称，做本地大模型 / GGUF **粗略**显存/内存规划的 Python 命令行工具。

## What this is / 这是什么

Planning estimates using commonly cited approximate bytes-per-parameter factors.  
**Not** measurements from a particular GPU, APU, or run. No token/s claims.

使用社区常见的约略“每参数字节数”因子做规划估算。  
**不是**某块 GPU/APU 或某次运行的实测。不给出 token/s。

## Quant factors used / 使用的量化因子

| Quant   | Approx. bytes / param |
|---------|------------------------|
| Q2_K    | 0.28 |
| Q3_K_M  | 0.40 |
| Q4_0    | 0.50 |
| Q4_K_M  | 0.55 |
| Q5_K_M  | 0.65 |
| Q6_K    | 0.75 |
| Q8_0    | 1.00 |
| FP16 / BF16 | 2.00 |
| FP32    | 4.00 |

Real GGUF files also include metadata and padding; runtime needs extra headroom. The CLI adds a configurable overhead allowance (default 0.5 GiB).

实际 GGUF 还有元数据与对齐；运行时需要额外余量。CLI 可配置开销余量（默认 0.5 GiB）。

## Optional KV-cache estimate / 可选 KV 缓存估算

```
KV ≈ 2 × layers × n_kv_heads × head_dim × seq_len × bytes_per_elem
```

Also a ballpark; paged/cache layouts vary by runtime.

同样只是量级估算；分页/缓存布局因运行时而异。

## Requirements / 依赖

Python 3.9+ (stdlib only).

## Usage / 用法

```bash
python3 gguf_memory_plan.py --params 7B --quant Q4_K_M
python3 gguf_memory_plan.py --params 13B --quant Q8_0 --overhead-gib 1

# With KV ballpark (example architecture numbers only)
python3 gguf_memory_plan.py --params 7B --quant FP16 \
  --layers 32 --n-kv-heads 8 --head-dim 128 --seq-len 4096
```

## Tests / 测试

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT © 2026 Steven Yu
