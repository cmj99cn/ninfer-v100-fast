# NInfer CLI

> **本分支现状（2026-10，fork 维护者注）**：本仓库仅维护 `qwen3.8-27b`（NVFP4）在
> 2×V100-SXM2-32GB / TP2 上的部署。下文中的 `qwen3.6-27b`/`qwen3.6-35b-a3b` 示例、上游路径
> 及性能/兼容性结论**均未在本分支重新验证**，仅作引擎接口参考。

`build/apps/ninfer` runs one request against one registered `.ninfer` artifact. Build NInfer and
download an artifact using the [project README](../README.md) before following this guide.

## Text input

```bash
build/apps/ninfer models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Summarize the difference between prefill and decode." \
  --max-context 16384 \
  --max-new 256
```

Exactly one of `--prompt` and `--messages` is required.

Answer content is streamed to stdout. Reasoning, model loading (including the registered target and
canonical `weights_id`), timings, throughput, GPU memory, and speculative-decoding statistics are
written to stderr, so stdout can be redirected independently:

```bash
build/apps/ninfer models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Return one sentence." --max-new 64 \
  > answer.txt 2> run.log
```

Thinking is enabled by default. If the chat template embedded in the loaded artifact exposes
reasoning effort, `--reasoning-effort low|medium|xhigh` selects it; omitting the option uses the
template's default. An artifact whose template does not expose effort rejects the option. Add
`--no-thinking` for direct-response prompt rendering; it cannot be combined with
`--reasoning-effort`. `--greedy` selects exact argmax decoding independently.

## Startup memory profile

GPU residency is frozen when the Engine starts:

- no `--spec` (or `--spec none`) omits all speculative weights and state and the optimized
  proposal head;
- `--spec mtp` loads only MTP, `--spec dflash` loads the artifact's optional text-only DFlash
  package, and `--spec dflash2` loads the standalone companion named by `--draft-model`; each
  omits the other speculative weights;
- a speculative backend with the full proposal head omits the optimized proposal head;
- Vision is disabled by default, omitting its weights, Vision scratch phase, and frozen
  request-transient allocation;
- `--vision` loads those allocations and enables image/video input. The current self-converted
  NVFP4 27B artifact includes Vision; the GGUF Q4_K_M identity rejects `--vision`.

The complete `.ninfer` inventory is still validated. These choices are not lazy loading: a
text-only Engine rejects media and cannot enable Vision later. DFlash and Vision are mutually
exclusive. The default speculative and Vision settings produce the smallest resident profile.

## Structured messages

`--messages` accepts either a non-empty JSON message array or an object containing `messages`
and an optional `tools` array.

```json
[
  {
    "role": "system",
    "content": "Answer concisely."
  },
  {
    "role": "user",
    "content": [
      {
        "type": "image",
        "image": "examples/cli/media/visual_chart.png"
      },
      {
        "type": "text",
        "text": "Describe the chart."
      }
    ]
  }
]
```

Run message files from the repository root when they contain repository-relative media paths:

```bash
build/apps/ninfer models/qwen3_8_27b_nvfp4.ninfer \
  --messages examples/cli/messages/image_chart.json \
  --max-context 8192 \
  --max-new 128 \
  --vision
```

Supported roles are `system`, `developer`, `user`, `assistant`, and `tool`.
System and developer messages retain their array positions; the Qwen family frontend renders both
as system-class ChatML turns rather than moving later instructions to the beginning.

Message content may be a string or an ordered array containing:

| Content type | Source field | Accepted source |
|---|---|---|
| text | `text` | string |
| image / image_url | `image` or `image_url` | local path, HTTP(S) URL, or base64 data URI |
| video / video_url | `video` or `video_url` | local path, HTTP(S) URL, or base64 data URI |

`image_url` and `video_url` may be strings or objects containing a string `url`. Assistant
history may include `reasoning_content` and `tool_calls`; a tool result uses role `tool` and
`tool_call_id`.

See [`examples/cli/`](../examples/cli/) for committed text, image, video, mixed-media, thinking,
long-decode, and long-context inputs.

## Speculative decoding

Speculative decoding is disabled by default; `--spec none` is equivalent to omitting it. Select
MTP with one to five draft positions; the V100X2 profile qualifies at most three. Text-only DFlash
supports one to fifteen on 35B-A3B, or one to seven on Qwen3.8-27B artifacts containing the
optional DFlash2 package. The official NVFP4 v3 container includes that package. The standalone
Flash-Next DFlash2 companion is selected with `--spec dflash2 --draft-model PATH` and accepts one
to seven draft positions (four when `--draft-tokens` is omitted); on the V100X2 profile the measured
optimum is five drafts with `NINFER_FLASH_NEXT_DRAFT_MIN_P=0.8`, so pass `--draft-tokens 5`
explicitly. `--draft-model` is required for that backend and ignored by the others. The companion keeps its own 2048-token context ring beside
the target's 262144-token KV capacity, so decode runs eagerly rather than under CUDA Graph capture.
On the V100X2 profile DFlash2 currently drafts and validates on TP1 and TP2 only.
`--lm-head-draft` selects the optimized proposal head and requires a selected backend:

```bash
build/apps/ninfer models/qwen3_6_35b_a3b.ninfer \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 \
  --max-new 512 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

For DFlash:

```bash
build/apps/ninfer models/qwen3_6_35b_a3b.ninfer \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 --max-new 512 \
  --spec dflash --draft-tokens 7 --lm-head-draft
```

For the legacy two-16GB-V100 NVFP4 v3 DFlash2 profile:

```bash
build/apps/ninfer /Models/ninfer-V100X2/qwen3_8_27b_nvfp4.ninfer \
  --tp 2 --devices 0,1 --max-context 98304 --prefill-chunk 1024 --kv-dtype int8 \
  --prompt "Write a complete C++20 program." --max-new 2048 --greedy --no-thinking \
  --spec dflash --draft-tokens 7
```

For the standalone Flash-Next DFlash2 companion:

```bash
build/apps/ninfer models/qwen3_8_flash_next.ninfer \
  --tp 2 --devices 0,1 --max-context 16384 --max-new 512 --greedy --no-thinking \
  --spec dflash2 --draft-tokens 5 \
  --draft-model models/Qwen3.8-Flash-Next-DFlash2-Infernix/Qwen3.8-Flash-Next-DFlash2-Infernix.infernix
```

The speculative backends are mutually exclusive, and DFlash cannot enable Vision. Qwen3.8 DFlash2's
lattice selector always consumes the full target vocabulary; the optimized MTP shortlist is not
its proposal path. The NVFP4 v3 drafter adds about 2.074 GiB of resident weights per TP rank.
The demonstrated legacy DFlash V100X2 configuration fits at 98304 capacity/chunk1024; DFlash at
180000 capacity does not. The current 2×32GB NVFP4 MTP profile uses 262144.
See [`docs/vs-1cat-2026-10-16.md`](vs-1cat-2026-10-16.md) for measured workloads and limitations. Seven drafts
are a measured choice, not the 35B-A3B semantic limit.

## Common options

The defaults below are the CLI defaults; `ninfer-serve` uses `8192` for `--max-context` and
`--kv-capacity` (see [`docs/serving.md`](serving.md)). Pool options marked `(serve only)` are
rejected by `ninfer`.

| Option | Meaning | Default |
|---|---|---:|
| `--max-context N` | per-sequence logical context ceiling | `2048` |
| `--kv-capacity N\|auto` | explicit shared Main Text KV capacity, or maximize it from remaining GPU memory; omitted means `--max-context` in the single-Engine path and `align64(max_concurrency * max_context)` per instance in the pool path | `2048` |
| `--kv-resident-tokens N` (serve only) | `qwen3.8-flash-next`: device-resident Main KV token budget, decoupled from the logical `--kv-capacity`; `0` keeps the device extent equal to the logical capacity; an active host tier requires `--spec none` and prefix caching off | `0` |
| `--kv-host-mib N` (serve only) | pinned KV host-tier slab in MiB for the active request; `0` sizes the slab to cover all logical token pages; a non-zero value is a lower-bound check (`N / qsa_layers` must cover a layer's full logical slab) and a smaller value is rejected at construction, it cannot shrink the slab below the logical pages; requires `--kv-resident-tokens`; MTP/DFlash/prefix host paging is not part of this tier | `0` |
| `--rope native\|yarn` | rotary regime; `yarn` applies YaRN frequency correction and raises the `--max-context` ceiling to `--yarn-origin` x `--yarn-factor` | `native` |
| `--yarn-factor F` | YaRN scaling factor, in `[1.0, 64.0]`; only read under `--rope yarn`; `origin x factor` must be a whole token count not exceeding `1048576` | `4.0` |
| `--yarn-origin O` | YaRN origin window; must equal the artifact's registered native context capacity (`262144`) | `262144` |
| `--prefill-chunk N` | positive text-prefill chunk, in multiples of 128 | `1024` |
| `--max-new N` | requested output-token limit | `128` |
| `--device N` | CUDA device index | `0` |
| `--tp 1\|2\|4` | tensor-parallel width; `2` is the current path, `4` is the legacy 4×16GB regression | `1` |
| `--devices A,B[,...]` | one CUDA device index per `--tp` rank; required for `--tp 2` or `--tp 4` | `--device` |
| `--groups N` (serve only) | number of independent Engine instances in one process; `1` keeps the single-Engine path | `1` |
| `--group-devices "0,1;2,3"` (serve only) | explicit per-group device lists, semicolon-separated; `--tp` is inferred from the group width when omitted | unset |
| `--max-concurrency N` (serve only) | lanes per instance; defaults to `1` at TP1, `4` at TP2, `8` at TP4 when `--groups > 1` | `1` |
| `--global-pending-requests N` (serve only) | shared pool admission queue bound across all groups | `16` |
| `--http-threads N` (serve only) | HTTP worker count; `0` derives `groups * max_concurrency + global_pending_requests + 1` in the pool path | `0` |
| `--affinity-slack-tokens N` (serve only) | soft-affinity bonus for an idle home instance during pool routing | `2048` |
| `--fairness-aging-ms N` (serve only) | queue-head aging threshold before it bypasses deeper prefixes | `1000` |
| `--kv-dtype bf16\|int8\|iq4nl` | KV-cache storage; `int8` selects INT8-G64 (QSA main K/V for `qwen3.8-flash-next`, BF16 index-K unchanged); `iq4nl` selects IQ4_NL group-32 and is accepted only by the Volta sm_70 build's 27B target, not by `qwen3.8-flash-next` | `bf16` |
| `--spec none\|mtp\|dflash\|dflash2` | speculative backend; `none` keeps speculation off | off |
| `--draft-model PATH` | standalone DFlash2 companion artifact; required by `--spec dflash2` | unset |
| `--draft-tokens N` | MTP `1..5` (V100X2 qualifies at most `3`); DFlash `1..7` on 27B, `1..15` on 35B-A3B; DFlash2 `1..7` | unset |
| `--lm-head-draft` | optimized proposal head | off |
| `--vision` | enable image/video input and load Vision GPU allocations | off |
| `--prefix-cache` | enable the hybrid content-addressed prefix cache (block-granular KV reuse plus GDN state snapshots; device tier, optionally host-backed) | off |
| `--host-cache-mib N` | pinned host RAM for the prefix-cache pool; implies `--prefix-cache`; `0` keeps the cache device-only | `0` |
| `--expert-cache-mib auto\|N` | per-rank expert residency cache for the `qwen3.8-flash-next` package; `auto` takes the smaller of the routing-skew coverage target and the memory left after the other allocations; a value larger than that budget is rejected at load | `auto` |
| `--cuda-graph` / `--no-cuda-graph` | force CUDA Graph capture on/off | off at `--tp > 1`, on at `--tp 1` |
| `--no-thinking` | disable thinking in prompt rendering | thinking on |
| `--reasoning-effort low\|medium\|xhigh` | select an effort exposed by the loaded chat template | template default |
| `--greedy` | exact argmax decoding | off |
| `--ignore-eos` | drop the checkpoint's own end-of-turn token ids from the request stop policy | off |
| `--temperature F` | sampling temperature override | registered model/mode default |
| `--top-p F` | nucleus-threshold override | registered model/mode default |
| `--top-k N` | top-k-threshold override | registered model/mode default |
| `--min-p F` | min-p-threshold override | registered model/mode default |
| `--presence-penalty F` | presence-penalty override | registered model/mode default |
| `--frequency-penalty F` | frequency-penalty override | registered model/mode default (`0`) |
| `--seed N` | sampling seed | `0` |

Pure greedy rows (`--greedy`, or a resolved temperature of `0`) use the exact FP16 argmax path; the
device sampling op, penalties, and the RNG act only when the resolved temperature is positive.

When a sampling flag is omitted, Engine selects the official general-task preset registered for
the loaded model and the rendered prompt mode. The current presets are:

| Model | Prompt mode | Temperature | Top-p | Top-k | Min-p | Presence penalty |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.6-27B | thinking | `1.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.6-27B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |
| Qwen3.8-27B | thinking | `1.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.8-27B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |
| Qwen3.6-35B-A3B | thinking | `1.0` | `0.95` | `20` | `0` | `1.5` |
| Qwen3.6-35B-A3B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |

Frequency penalty is `0` in every registered preset. Qwen's separate precise-coding recommendation
is task-specific and is therefore an explicit override rather than an inferred Engine default.

Repeat `--stop-token-id`, `--stop`, or `--reasoning-stop` to add stop conditions. Use
`--raw-output` to expose the frontend's raw output stream and `--print-token-ids` to include
generated token IDs in diagnostics.

`--ignore-eos` removes the checkpoint's registered `eos_token_id` set from the request stop policy,
so decode continues until `--max-new` is exhausted or the remaining context capacity is reached
(`finish reason` `output-limit` or `context-capacity`) instead of ending on the model's end-of-turn
token. Stop conditions added with `--stop-token-id`, `--stop`, and `--reasoning-stop` are
unaffected. This exists for fixed-length decode work such as sustained long-context soak and
throughput measurement; normal use should leave it off, because generation past the end-of-turn
token is off-distribution and its text is not a product output.

Run `build/apps/ninfer --help` for the exact option contract.

## Tensor-parallel execution

`--tp 2` is the current 2×32GB path; `--tp 4` remains a legacy 4×16GB regression. Either width
splits one resident model across that many CUDA devices and requires an explicit `--devices A,B`
(or `A,B,C,D`) naming that many distinct devices of the same compute capability.
`--device` alone selects the single device used at the default `--tp 1`; when both are given they
must agree on the primary device.

```bash
build/apps/ninfer models/qwen3_8_27b_nvfp4.ninfer \
  --tp 4 --devices 0,1,2,3 \
  --max-context 262144 --kv-dtype int8 --kv-capacity auto \
  --messages long_prompt.json --max-new 256 --no-thinking
```

Tensor-parallel execution is implemented for the 27B execution package (`qwen3.6-27b` and
`qwen3.8-27b`, either weight profile) at width 1, 2, or 4; width 4 is the legacy 4×16GB
regression. `qwen3.6-35b-a3b` has no tensor-parallel path and rejects `--tp 2`/`--tp 4` at startup. At width greater than 1 on the 27B package the
`--vision` tower runs sharded across the rank group rather than replicated. `--spec mtp` is supported at all
tensor-parallel widths, including compatible-prefix reuse in a resident Engine. Optional Qwen3.8
DFlash2 remains limited to `--tp 2`. Both suffix prefill and exact-frontier sampling restore the
complete state on every device. The HTTP server enables reuse by default; separate CLI processes do
not share a cache.

The load summary reports weights, KV pool, GDN state, sequence, workspace, CUDA Graph and reserved
bytes per device, plus a free/total row for each. `--cuda-graph` captures one decode graph per rank,
with the NCCL collectives recorded as nodes in each rank's graph, and `--no-cuda-graph` runs the same
forward pass eagerly; the tokens are identical. Graphs default off at `--tp > 1` because on this V100
target the per-rank graph replays with GPU idle bubbles and is slower than eager, and on at
`--tp 1`. `--tp 1` is bit-identical to single-device execution.

Speculative decoding at `--tp > 1` is output-equivalent to non-speculative decoding rather than
bit-identical: a verify round evaluates the target model over `draft_tokens + 1` columns at once
while an ordinary round evaluates one, which selects different GEMM shapes, so greedy streams can
diverge on a near-tie token. Every committed token is still one the target model's own argmax
selected.

## Multi-instance serving

`--groups N` starts N independent Engines in one process. Every group must use the same artifact
and the same `--tp` width, and no device may appear in two groups. `--group-devices` assigns ranks
explicitly and infers `--tp` from the group width when it is omitted. The 4-card `2×TP2` profile
has passed third-party end-to-end validation; the single-pool 8-card example below is
community/out-of-contract:

```bash
build/apps/ninfer-serve models/qwen3_8_27b_nvfp4.ninfer \
  --groups 4 --group-devices "0,1;2,3;4,5;6,7" \
  --max-context 262144 --kv-capacity 1048576 --kv-dtype int8 \
  --max-concurrency 4 --spec mtp --draft-tokens 3 \
  --prefix-cache --host-cache-mib 150000
```

Without `--group-devices`, `--devices` lists all `groups * tp` ranks in group order. `--tp`
inference from `--group-devices` accepts only widths 1, 2, and 4. In the pool path
`--max-concurrency` and `--kv-capacity` are per instance; omitting `--kv-capacity` derives
`align64(max_concurrency * max_context)` for each instance so every lane can hold a full-context
request. `--host-cache-mib` is the process-wide pinned host tier budget, not a per-instance
allocation; it requires `--prefix-cache`. DFlash is rejected with `--groups > 1`.

The CLI serves one request per process and keeps the single-Engine path; multi-instance routing,
the shared host tier, and cross-instance manifests apply to `ninfer-serve`. See
[`docs/maintainer/multi-instance.md`](maintainer/multi-instance.md) for routing, permit, and
manifest semantics.

## Context and memory

The registered model IDs have a native context limit of 262,144 tokens, which is the ceiling
`--max-context` is checked against under the default `--rope native`. `--rope yarn` applies YaRN
frequency correction and raises that ceiling to `--yarn-origin` x `--yarn-factor`, up to 1,048,576
tokens; `--yarn-origin` must equal the registered native capacity (262,144); `--yarn-factor`
accepts a finite value in [1.0, 64.0] and defaults to 4.0. YaRN works at either `--tp` width and is
rejected together with `--vision`, `--spec dflash`, or a target with no YaRN rope domain
(`qwen3.6-35b-a3b`). The load summary's
`rope` row reports the resolved mode, factor, origin, effective ceiling and `mscale`. The practical
allocation on one RTX 5090 depends on the selected artifact, media workload, output budget, and
KV-cache type.
Use `--kv-dtype int8` for large context allocations; the `iq4nl` storage type stores KV codes at
four bits with a group-32 scale, about half the per-token KV payload of `int8`, but is accepted
only by the Volta sm_70 build -- its decode and append kernels exist on that path only, and other
registered targets reject it at startup. For `qwen3.8-flash-next`, `int8` selects the INT8-G64 QSA
main-cache profile (I8 K/V codes plus FP16 group-64 scales; the index-K plane stays BF16) and
`bf16` keeps the default BF16-K / FP16-V path. That target rejects `iq4nl`, and rejects `int8`
together with `--spec` (MTP/DFlash/DFlash2) or prefix caching because those state transactions
still assume 2-byte logical KV pages. The benchmark flags are separate from `--kv-dtype`:
`tools/bench/flash_next_engine_bench` and `tools/bench/run_flash_next_bench.py` accept
`--kv-cache bf16|int8|iq4nl` and **default to `int8`**; pass `--kv-cache bf16` explicitly for the
BF16/FP16 reference and for every MTP measurement before M4. The P1 measurement on
2×V100-SXM2-32GB tops the INT8 host tier out at 23,700 MiB (8,988 expert pairs) with a 59K hit rate
of 0.99964 and decode 40.61 tok/s versus BF16 44.37 tok/s at cache 22,500; 59K zero-miss is
infeasible because the routing union is 9,046 pairs on rank 1. At `--max-context 1048576` on the
RTX 5090 pair, `int8` is therefore mandatory, because a BF16 pool at that window does not fit both
cards. The
1,048,576-token configuration is
`--tp 2 --devices A,B --rope yarn --yarn-factor 4.0 --yarn-origin 262144 --kv-dtype int8
--kv-capacity auto`; it reserves 26.93 GiB per device without a speculative backend and 28.42 GiB
with `--spec mtp --draft-tokens 3`. A full-ceiling prefill takes about 19 minutes on the measured
host. The prepared prompt must fit
`--max-context`; generation stops at the remaining context capacity when necessary.
`--kv-capacity N` controls the shared physical Main Text KV pool independently and is rounded up to
the 64-token page size. `--kv-capacity auto` loads the selected weights, measures the remaining GPU
memory, and directly chooses the largest legal page capacity for the complete enabled runtime
layout. This includes the selected speculative backend, fixed sequence state, workspace, Vision
request transient, and CUDA Graph allowance, while leaving the default 1 GiB automatic headroom
unallocated. It does not probe allocations or resize the pool at request time. The single-request
CLI normally leaves the option omitted so it follows
`--max-context`; the distinction matters primarily to a concurrent Engine or server.

At Engine startup NInfer reserves model weights, persistent sequence state, one phase-reused
Program scratch arena, the maximum Vision request-transient buffer when Vision is enabled, and a
separate CUDA Graph driver allowance. Scratch is the maximum of the enabled Text, MTP, DFlash, and
Vision phases, not their sum. Its prefill bound uses
`min(--prefill-chunk,--max-context)`. The request-transient buffer is also frozen at startup; a
media request activates only the needed prefix and performs no project-owned device allocation or
growth.

All weight, sequence, workspace, request-transient, and graph allocations are released when the
Engine is destroyed.
