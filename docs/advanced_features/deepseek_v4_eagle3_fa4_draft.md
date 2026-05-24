# DeepSeek V4 with Llama EAGLE3 FA4 Draft

This note covers the intended path for serving a DeepSeek V4 target model with a
Llama EAGLE3 draft model on Blackwell GPUs while using `fa4` for the draft
attention backend.

## Why the draft needs separate settings

DeepSeek V4 forces target-side settings that are correct for the verifier:

- `--attention-backend dsv4`
- `--page-size 256`
- `--kv-cache-dtype fp8_e4m3`

Those settings should remain target-side. The Llama EAGLE3 draft model is a
separate model with its own KV cache, and the FA4 path should not inherit the
target FP8 KV cache dtype because FA4 does not currently support FP8 KV descale
in this path.

Use a draft-specific backend and KV dtype:

```bash
python -m sglang.launch_server \
  --model-path <deepseek-v4-pro> \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path <llama-eagle3-draft> \
  --speculative-draft-attention-backend fa4 \
  --speculative-draft-kv-cache-dtype bfloat16 \
  --speculative-eagle-topk 1 \
  --speculative-num-steps <N> \
  --speculative-num-draft-tokens <N_PLUS_1> \
  --speculative-draft-window-size <WINDOW>
```

DeepSeek V4 still requires `topk=1` for this path.

## Required Llama EAGLE3 model support

The Llama EAGLE3 draft model must pass both features down to
`RadixAttention.forward`:

- sliding-window size, usually via `--speculative-draft-window-size`
- per-head attention sink tensor via `sinks=...`

When `--speculative-draft-window-size` is unset, Llama EAGLE3 also reads
`sliding_window_size` or `sliding_window` from the draft config. Attention sinks
are enabled by config flags such as `attention_sink_bias`,
`add_swa_attention_sink_bias`, `attention_sink`, or `use_attention_sink`. Sink
weights named `sinks`, `attention_sink_bias`, or `attn_sink` are mapped to the
draft attention module.

Check the attention sink shape after tensor parallel sharding. The sink tensor
is sliced by query-head rank and should match the local query-head count consumed
by the draft attention layer.

## Page size

Do not change DeepSeek V4's global `--page-size 256` to tune the draft. The
allocator and radix cache use that global page size, and EAGLE draft workers
share the target request/token allocator.

Keep the draft page size the same as the target by default. EAGLE draft workers
share the target allocator's token-slot ids, and many EAGLE code paths derive
page alignment from that shared allocator.

Use `--speculative-draft-page-size` only when the draft attention backend has a
hard, validated page-size requirement. The draft page size must divide the target
page size because the draft worker shares the target allocator's token-slot ids.
For the DeepSeek V4 default of 256, valid smaller draft values include 128 and
64, but those should be treated as opt-in backend compatibility overrides rather
than the default FA4 path.

## Current implementation notes

The draft worker receives a local copy of `ServerArgs`. The copy preserves the
target settings except for explicit draft overrides such as
`--speculative-draft-kv-cache-dtype` and `--speculative-draft-page-size`. This
keeps the target model on DeepSeek V4 defaults while allowing the draft backend
to use FA4 with a compatible KV cache dtype.

## Validation checklist

- Boot with CUDA graph disabled and compare outputs against non-speculative
  DeepSeek V4 for a short prompt set.
- Boot with CUDA graph enabled and repeat the same correctness check.
- Confirm logs show target KV cache dtype as `fp8_e4m3` and draft KV cache dtype
  as `bfloat16` or `auto`.
- Confirm logs show target page size as 256 and draft page size as 256 unless
  `--speculative-draft-page-size` is explicitly set.
- Confirm draft attention backend is `fa4`, not inherited `dsv4`.
- Test prompts longer than the draft sliding window to validate attention sink
  behavior.
