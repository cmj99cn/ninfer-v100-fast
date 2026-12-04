# Qwen3.8-Flash-Next artifact reference

This reference is the semantic and geometric authority for the `qwen3.8-flash-next` target
package. It records what the registered `.ninfer` artifact of the Qwen3.8-Flash-Next /
Qwen4Exp checkpoint family contains, how its parameter names map onto weight roles, and the
mathematics that the package must reproduce. Generic container framing is defined in
[`artifact-container.md`](artifact-container.md), numeric semantics in
[`tensor-formats.md`](tensor-formats.md) and byte packing in
[`storage-layouts.md`](storage-layouts.md).

The artifact is the upstream v3 container `qwen3_8_flash_next.ninfer`
(108,445,200,388 B, split into the entry file and `part-0001..part-0003`). This reference
describes that artifact only; no conversion pipeline is owned by this repository and no artifact
byte is rewritten here.

The upstream semantics are the authority for every formula below. The cited paths are the
upstream NInfer repository paths of the Qwen4Exp implementation, with the line range that
carries the formula; the same files were fetched into the working session for transcription.

## 1. Identity, inventory and format census

### 1.1 Identity

```text
model_id   = qwen3.8-flash-next
weights_id = nvfp4
```

The reader synthesizes this identity from the v3 directory metadata name; no filename or object
name selects it (`src/artifact/reader.cpp`, `kContainerV3Identities`). The package's own
registry key is `qwen3_8_flash_next`.

### 1.2 Object and format census

The directory lists 1319 objects: 1312 tensors and 7 raw-byte resources. The format census over
the tensor objects is:

| Format | Layout | Objects |
|---|---|---:|
| `bf16` | `contiguous_le_v1` | 916 |
| `fp32` | `contiguous_le_v1` | 73 |
| `nf4_g16_e4m3fn` | `row_paged_g16_4k_v1` | 128 |
| `q8_g32_fp16` | `row_split_k128_v1` | 96 |
| `nvfp4` | `batched_block_scale_k16_m128x4_v1` | 96 |
| `fp8_e4m3fn_block128x128_bf16` | `block_scale_m128_k128_v1` | 2 |
| `q4_g64_fp16` | `row_split_k128_v1` | 1 |
| resource | — | 7 |

The conversion report `qwen3_8_flash_next.ninfer.conversion.json` prints `fp32: 72` under its
`formats` census. That census covers the 1311 converted tensors; the artifact directory holds 73
FP32 objects. The difference is one object, `auxiliary/shared/expert_activation_divisors`
(FP32 `[48,2]`), which the converter emits as an auxiliary and not as a converted tensor; the
remaining 72 are the 36 GDN layers' `a_log` and `dt_bias` vectors. **The directory is the
authority**; the conversion report is provenance.

The seven resources are `resource/text/tokenizer.json`, `resource/text/tokenizer_config.json`,
`resource/text/chat_template.jinja`, `resource/text/generation_config.json`,
`resource/text/ple_hash_controls`, `resource/vision/preprocessor_config.json` and
`resource/vision/video_preprocessor_config.json`.

### 1.3 Where these measurements come from

Every measured number in this reference is read out of the artifact's v3 directory JSON:

- `components.text.config` gives the model configuration (section 2);
- `bindings` and `part_bindings` give the parameter names, their objects and their element
  ranges (sections 3 and 4);
- `objects` gives each object's format, layout, shape and byte count (sections 1.2 and 4);
- `uses` gives the operator use edges and their activation policies (section 9.4);
- the `ple_hash_controls` resource carries the PLE hash constants (section 8.1).

The `Reader` exposes the directory as `Reader::v3_directory()`
(`src/artifact/reader.h`), and `tensor_element_interval_view` maps an element range onto the
logical view of its layout (`src/artifact/storage_layouts.cpp`). All 76,242 part ranges of this
artifact are rectangles in their own layout. The one conclusion of this reference that the
directory does not state is the PLE shard-to-global-row assignment; it is marked as a
derivation in section 8.1.

## 2. The text configuration

### 2.1 The complete `components.text.config`

| Key | Value |
|---|---|
| `hidden_size` | 2560 |
| `vocab_size` | 248320 |
| `num_hidden_layers` | 48 |
| `max_position_embeddings` | 262144 |
| `hc_count` / `hc_lowrank` | 4 / 320 |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | 24 / 2 / 256 |
| `linear_num_key_heads` / `linear_num_value_heads` | 16 / 48 |
| `linear_key_head_dim` / `linear_value_head_dim` | 128 / 128 |
| `linear_conv_kernel_dim` | 4 |
| `indexer_n_heads` / `indexer_kv_heads` / `indexer_head_dim` | 4 / 1 / 128 |
| `indexer_compress_ratio` / `indexer_budget` | 4 / 2048 |
| `num_experts` / `num_experts_per_tok` | 512 / 10 |
| `moe_intermediate_size` / `shared_expert_intermediate_size` | 640 / 640 |
| `ple_embed_dim` / `ngram_size` / `heads_per_ngram` / `split_ngram_parts` | 2560 / 3 / 8 / 128 |
| `ple_conv_kernel_size` / `ple_conv_dilation` | 4 / 3 |
| `ple_layer_ids` | `[1]` |
| `ple_shard_shape` | `[2500012, 160]` |
| `architectures` / `model_type` | `Qwen4ExpForCausalLM` / `qwen4_exp_text` |
| `hidden_act` / `output_gate_type` | `silu` / `sigmoid` |
| `tie_word_embeddings` / `attention_bias` | false / false |
| `mamba_ssm_dtype` / `norm_topk_prob` | `float32` / true |
| `rms_norm_eps` | 1e-6 |
| `layer_types` | 36 `linear_attention` + 12 `indexed_attention` |
| `rope_parameters.rope_theta` | 1e7 |
| `rope_parameters.partial_rotary_factor` | 0.25 |
| `rope_parameters.mrope_section` | `[11, 11, 10]` |
| `rope_parameters.mrope_interleaved` | true |
| `rope_parameters.rope_type` | `default` |
| `eos_token_id` | 248044 |
| `image_token_id` / `video_token_id` | 248056 / 248057 |
| `vision_start_token_id` / `vision_end_token_id` | 248053 / 248054 |

The layer kinds follow `layer_types`: layer `l` is an indexed-attention (QSA) layer exactly when
`l % 4 == 3`, so the QSA layers are 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47 and the other
36 layers are linear-attention (GDN) layers. The PLE layer is layer 1.

### 2.2 Derived dimensions

```text
residual_width      = hidden * hc_count                    = 2560 * 4  = 10240
query_width         = query_heads * head_dim                = 24 * 256  = 6144
kv_width            = kv_heads * head_dim                   = 2 * 256   = 512
index_query_width   = indexer_n_heads * indexer_head_dim    = 4 * 128   = 512
index_key_width     = indexer_kv_heads * indexer_head_dim   = 1 * 128   = 128
gdn_key_width       = linear_num_key_heads * key_head_dim   = 16 * 128  = 2048
gdn_value_width     = linear_num_value_heads * value_dim    = 48 * 128  = 6144
gdn_conv_channels   = 2 * gdn_key_width + gdn_value_width   = 4096+6144 = 10240
hc_lowrank          = 320
rotary_dim          = head_dim * partial_rotary_factor      = 256 * 0.25 = 64
indexer_block_budget = indexer_budget / indexer_compress_ratio = 2048 / 4 = 512
ple_heads            = (ngram_size - 1) * heads_per_ngram = 2 * 8     = 16
ple_head_width      = ple_embed_dim / ple_heads           = 2560 / 16 = 160
```

Two invariants follow from the configuration and must hold for any consumer: the MRoPE sections
must sum to half the rotary width (`11 + 11 + 10 = 32 = rotary_dim / 2`), and the PLE head
geometry must satisfy `(ngram_size - 1) * heads_per_ngram = ple_embed_dim / ple_shard_shape[1]`
(`2 * 8 = 2560 / 160 = 16`).

**`split_ngram_parts = 128` is not stated by the artifact to be the shard count.** The
configuration value and the measured shard count of section 4.5 are both 128, and no consumer
may depend on more than that: the directory does not declare the relation. This package binds
the table's shards from the artifact's own binding (128 parts), not from the configuration
value, and the configuration value is checked against the measured shard geometry instead.

## 3. Parameter names and weight roles

### 3.1 The name table

The directory's `bindings` and `part_bindings` hold 1786 parameter bindings: `text` 1308,
`vision` 441, `mtp` 36, `proposal` 1. The 1308 `text/*` names are the complete parameter space
of this milestone. Their patterns, with the number of layers each pattern appears in, are:

| Pattern | Count | Role |
|---|---:|---|
| `text/layers/N/attention_hc/{down,inject,norm,up}` | each 48 | per-layer attention HC (down 320x10240, inject 4x10240, norm 10240, up 10240x320) |
| `text/layers/N/moe_hc/{down,inject,norm,up}` | each 48 | per-layer MoE HC |
| `text/layers/N/gdn/{query,key,value,z,a_projection,b_projection,a_log,dt_bias,convolution,norm,output}` | each 36 | GDN layer |
| `text/layers/N/attention/{query,key,value,index_key,index_query,output,output_gate,query_norm,index_query_norm,key_norm,index_key_norm}` | each 12 | QSA layer |
| `text/layers/N/moe/{router,shared_score,shared/gate,shared/up,shared/down,experts/gate,experts/up,experts/down}` | each 48 | MoE layer |
| `text/layers/N/ple/{table,key,value,norm_key,norm_query,norm_conv,convolution}` | each 1 | PLE, layer 1 only |
| `text/{token_embedding,output_head,final_hc/norm,final_hc/down,final_hc/up}` | each 1 | embedding, main head, final HC |

The counts add up to `48*4 + 48*4 + 36*11 + 12*11 + 48*8 + 7 + 5 = 1308`. `mtp/*` (36) and
`proposal/head` (1) belong to the MTP milestone; `vision/*` (441) belongs to the Vision
milestone. The role table of this milestone covers `text/*` only; section 3.3 names the
remaining parameters.

### 3.2 The role mapping

`src/targets/qwen3_8_flash_next/impl/load/roles.h` owns the role enumeration and the
name-to-role mapping. There is exactly one role per `text/*` name pattern, and the role table is
the exact inverse of the artifact's names: `roles::role_of` maps every `text/*` binding to
exactly one role, and `roles::parameter_name` spells the artifact's name for every role and
layer. The test `tests/targets/qwen3_8_flash_next/test_roles.cpp` asserts that bijection
against the real artifact, and pins the layer set of every role family: the GDN roles occupy
the 36 layers with `l % 4 != 3`, the QSA roles the 12 layers with `l % 4 == 3`, the HC and MoE
roles all 48 layers, and the PLE roles layer 1 alone.

The role enumeration is:

```text
TokenEmbedding, OutputHead,
FinalHcNorm, FinalHcDown, FinalHcUp,
AttentionHcNorm, AttentionHcDown, AttentionHcInject, AttentionHcUp,
MoeHcNorm, MoeHcDown, MoeHcInject, MoeHcUp,
GdnQuery, GdnKey, GdnValue, GdnZ,
GdnAProjection, GdnBProjection, GdnALog, GdnDtBias,
GdnConvolution, GdnNorm, GdnOutput,
QsaQuery, QsaKey, QsaValue, QsaIndexQuery, QsaIndexKey,
QsaOutput, QsaOutputGate, QsaQueryNorm, QsaIndexQueryNorm,
QsaKeyNorm, QsaIndexKeyNorm,
MoeRouter, MoeSharedScore, MoeSharedGate, MoeSharedUp, MoeSharedDown,
MoeRoutedGate, MoeRoutedUp, MoeRoutedDown,
PleTable, PleKey, PleValue, PleNormKey, PleNormQuery, PleNormConv, PleConvolution
```

Three roles are global (`TokenEmbedding`, `OutputHead`, `FinalHc*`); the other 47 are
layer-scoped and embed the layer index in their name. The PLE roles exist in one layer only
(layer 1); the role table itself is layer-index agnostic and the caller owns that knowledge.

The role table maps names only. Which object a role is bound to, how the object is sliced
across tensor-parallel ranks and what the runtime tensor looks like are binding decisions and
belong to the package's load plan.

### 3.3 Names outside this milestone

The remaining 478 bindings of the same artifact are deliberately not covered by the role table:

| Namespace | Count | Contents | Milestone |
|---|---:|---|---|
| `mtp/*` | 36 | one MTP layer: `token_embedding`, `output_head`, `fc_embedding`, `fc_hidden`, `pre_fc_embedding_norm`, `pre_fc_hidden_norm`, `final_hc/{norm,down,up}`, `attention_hc/{norm,down,inject,up}`, `moe_hc/{norm,down,inject,up}`, a QSA `attention/*` layer and a `moe/*` layer | M3 |
| `proposal/head` | 1 | the full-vocabulary Q4 draft head, `[248320, 2560]` `q4_g64_fp16` | M3 |
| `vision/*` | 441 | 27 vision blocks (attention, MLP, norms) plus patch embedding, position embedding and merger | M6 |

The MTP QSA layer is the reason the artifact also carries a `[13952, 2560]` BF16 parent. Its
six projections are six row ranges of that parent, in the upstream binding order
`{key, value, index_key, query, gate, index_query}` (upstream
`src/models/qwen4_exp/execution/parameters.cpp:68`):

| Parameter | Rows | Width | Width source |
|---|---|---:|---|
| `key` | `[0,512)` | 512 | `kv_width = kv_heads * head_dim = 2 * 256` |
| `value` | `[512,1024)` | 512 | `kv_width` |
| `index_key` | `[1024,1152)` | 128 | `index_key_width = indexer_kv_heads * indexer_head_dim = 1 * 128` |
| `query` | `[1152,7296)` | 6144 | `query_width = query_heads * head_dim = 24 * 256` |
| `output_gate` | `[7296,13440)` | 6144 | `query_width` |
| `index_query` | `[13440,13952)` | 512 | `index_query_width = indexer_n_heads * indexer_head_dim = 4 * 128` |

The widths sum to `512 + 512 + 128 + 6144 + 6144 + 512 = 13952`, the height of the parent. The
text QSA layer does **not** use that parent; it has its own two parents (section 4.3).

## 4. Geometry of the text parameters

The tables below give, for each parameter, the object that stores it, that object's format,
layout and shape, and the element range the parameter occupies inside the object. Ranges are
half-open `[begin, end)` element intervals in the object's own element order; "rows" gives the
same interval as a row range of a rank-two object.

**Every layer owns its own objects.** The Object column names the object of the **first layer
of the pattern** -- layer 0 for the HC, GDN and MoE families, layer 3 for the QSA family, layer
1 for PLE -- and the object ids grow with the layer: `attention_hc/norm` is `weight/000530` in
layer 0 and `weight/000540` in layer 1; `gdn/query` is `weight/000229` in layer 0 and
`weight/000234` in layer 1; `moe/router` is `weight/000228` in layer 0 and `weight/000233` in
layer 1; the routed expert bank of layer 0 is `weight/000000` / `weight/000001` and that of
layer 1 is `weight/000002` / `weight/000003`; the QSA layer 3 uses `weight/000245` /
`weight/000246` and the QSA layer 7 uses `weight/000265` / `weight/000266`. The `text/*`
bindings reference 954 distinct objects, distributed over the 48 layers. What a pattern shares
across the layers is its **format, layout, shape and element range**; only the object id
changes.

### 4.1 The four-stream HC

| Parameter | Object | Format | Layout | Shape | Range | Rows |
|---|---|---|---|---|---|---|
| `attention_hc/norm` | `weight/000530` | bf16 | contiguous_le_v1 | `[10240]` | whole | — |
| `attention_hc/down` | `weight/000226` | bf16 | contiguous_le_v1 | `[324, 10240]` | `[0, 3276800)` | `[0,320)` |
| `attention_hc/inject` | `weight/000226` | bf16 | contiguous_le_v1 | `[324, 10240]` | `[3276800, 3317760)` | `[320,324)` |
| `attention_hc/up` | `weight/000531` | bf16 | contiguous_le_v1 | `[10240, 320]` | whole | — |
| `moe_hc/norm` | `weight/000532` | bf16 | contiguous_le_v1 | `[10240]` | whole | — |
| `moe_hc/down` | `weight/000227` | bf16 | contiguous_le_v1 | `[324, 10240]` | `[0, 3276800)` | `[0,320)` |
| `moe_hc/inject` | `weight/000227` | bf16 | contiguous_le_v1 | `[324, 10240]` | `[3276800, 3317760)` | `[320,324)` |
| `moe_hc/up` | `weight/000533` | bf16 | contiguous_le_v1 | `[10240, 320]` | whole | — |

The HC "down" and "inject" parameters are two row ranges of one `[324, 10240]` parent: the
down projection is rows `[0,320)` and the injection projection is the four rows `[320,324)`.
The norm weight is the flat `[10240]` stream-major vector and is viewed as `[2560, 4]`, element
`s*2560 + d`. The up projection is `[10240, 320]` with row `s*2560 + d`, matching the channel
index `c = d + 2560*s` of the residual.

`final_hc` has the same shape family without the injection rows: `final_hc/norm` is
`weight/000527` `[10240]`, `final_hc/down` is `weight/000528` `[320, 10240]` and `final_hc/up` is
`weight/000529` `[10240, 320]`, all BF16 with layout `contiguous_le_v1`.

### 4.2 GDN

| Parameter | Object | Format | Layout | Shape | Range | Rows |
|---|---|---|---|---|---|---|
| `gdn/query` | `weight/000229` | q8_g32_fp16 | row_split_k128_v1 | `[16384, 2560]` | `[0, 5242880)` | `[0,2048)` |
| `gdn/key` | `weight/000229` | q8_g32_fp16 | row_split_k128_v1 | `[16384, 2560]` | `[5242880, 10485760)` | `[2048,4096)` |
| `gdn/value` | `weight/000229` | q8_g32_fp16 | row_split_k128_v1 | `[16384, 2560]` | `[10485760, 26214400)` | `[4096,10240)` |
| `gdn/z` | `weight/000229` | q8_g32_fp16 | row_split_k128_v1 | `[16384, 2560]` | `[26214400, 41943040)` | `[10240,16384)` |
| `gdn/a_projection` | `weight/000230` | bf16 | contiguous_le_v1 | `[96, 2560]` | `[0, 122880)` | `[0,48)` |
| `gdn/b_projection` | `weight/000230` | bf16 | contiguous_le_v1 | `[96, 2560]` | `[122880, 245760)` | `[48,96)` |
| `gdn/a_log` | `weight/000537` | fp32 | contiguous_le_v1 | `[48]` | whole | — |
| `gdn/dt_bias` | `weight/000538` | fp32 | contiguous_le_v1 | `[48]` | whole | — |
| `gdn/convolution` | `weight/000536` | bf16 | contiguous_le_v1 | `[4, 10240]` | whole | — |
| `gdn/norm` | `weight/000539` | bf16 | contiguous_le_v1 | `[128]` | whole | — |
| `gdn/output` | `weight/000535` | q8_g32_fp16 | row_split_k128_v1 | `[2560, 6144]` | whole | — |

The four input projections share one `[16384, 2560]` Q8 group-32 row-split parent in the order
`Q | K | V | Z`, whose widths are `2048 | 2048 | 6144 | 6144`. The two control projections
share one `[96, 2560]` BF16 parent in the order `A | B`, 48 rows each. The convolution is
stored tap-major: element `(tap j, channel c)` lives at `j * 10240 + c`, and the runtime
`{10240, 4}` view is only the shape label `causal_conv1d_silu` consumes, because the kernel
reads `weight[j * C + c]`. The GDN norm weight is the per-head-dimension gain `[128]`.

The GDN post-norm is `ops::gated_rmsnorm` with a SiLU gate, which is what `hidden_act = silu`
selects. `output_gate_type = sigmoid` belongs to the QSA attention output gate and does not
change the GDN post-norm.

### 4.3 QSA

| Parameter | Object | Format | Layout | Shape | Range | Rows |
|---|---|---|---|---|---|---|
| `attention/query` | `weight/000245` | q8_g32_fp16 | row_split_k128_v1 | `[12288, 2560]` | `[0, 15728640)` | `[0,6144)` |
| `attention/output_gate` | `weight/000245` | q8_g32_fp16 | row_split_k128_v1 | `[12288, 2560]` | `[15728640, 31457280)` | `[6144,12288)` |
| `attention/key` | `weight/000246` | bf16 | contiguous_le_v1 | `[1664, 2560]` | `[0, 1310720)` | `[0,512)` |
| `attention/value` | `weight/000246` | bf16 | contiguous_le_v1 | `[1664, 2560]` | `[1310720, 2621440)` | `[512,1024)` |
| `attention/index_query` | `weight/000246` | bf16 | contiguous_le_v1 | `[1664, 2560]` | `[2621440, 3932160)` | `[1024,1536)` |
| `attention/index_key` | `weight/000246` | bf16 | contiguous_le_v1 | `[1664, 2560]` | `[3932160, 4259840)` | `[1536,1664)` |
| `attention/output` | `weight/000569` | q8_g32_fp16 | row_split_k128_v1 | `[2560, 6144]` | whole | — |
| `attention/query_norm` | `weight/000570` | bf16 | contiguous_le_v1 | `[256]` | whole | — |
| `attention/key_norm` | `weight/000571` | bf16 | contiguous_le_v1 | `[256]` | whole | — |
| `attention/index_query_norm` | `weight/000572` | bf16 | contiguous_le_v1 | `[128]` | whole | — |
| `attention/index_key_norm` | `weight/000573` | bf16 | contiguous_le_v1 | `[128]` | whole | — |

The text QSA layer has two parents and two layouts: the query and the output gate are the two
halves of one `[12288, 2560]` Q8 group-32 row-split parent (`query` rows `[0,6144)`, gate rows
`[6144,12288)`), while `key`, `value`, `index_query` and `index_key` are four row ranges of one
`[1664, 2560]` BF16 `contiguous_le_v1` parent in the order `K | V | index-Q | index-K`
(`512 | 512 | 512 | 128` rows). The upstream consumer keeps these two representations apart:
`MainQsaProjection` binds `{query, gate}` and `{key, value, index_query, index_key}` as two
separate projections (upstream `src/models/qwen4_exp/execution/parameters.cpp:70-71`).

### 4.4 MoE

| Parameter | Object | Format | Layout | Shape | Range | Rows |
|---|---|---|---|---|---|---|
| `moe/router` | `weight/000228` | bf16 | contiguous_le_v1 | `[1793, 2560]` | `[0, 1310720)` | `[0,512)` |
| `moe/shared_score` | `weight/000228` | bf16 | contiguous_le_v1 | `[1793, 2560]` | `[1310720, 1313280)` | `[512,513)` |
| `moe/shared/gate` | `weight/000228` | bf16 | contiguous_le_v1 | `[1793, 2560]` | `[1313280, 2951680)` | `[513,1153)` |
| `moe/shared/up` | `weight/000228` | bf16 | contiguous_le_v1 | `[1793, 2560]` | `[2951680, 4590080)` | `[1153,1793)` |
| `moe/shared/down` | `weight/000534` | bf16 | contiguous_le_v1 | `[2560, 640]` | whole | — |
| `moe/experts/gate` | `weight/000000` | nvfp4 | batched_block_scale_k16_m128x4_v1 | `[512, 1280, 2560]` | 512 parts | matrix rows `[0,640)` |
| `moe/experts/up` | `weight/000000` | nvfp4 | batched_block_scale_k16_m128x4_v1 | `[512, 1280, 2560]` | 512 parts | matrix rows `[640,1280)` |
| `moe/experts/down` | `weight/000001` | nvfp4 | batched_block_scale_k16_m128x4_v1 | `[512, 2560, 640]` | 512 parts | whole matrix |

The router, the shared logit and the shared expert's gate and up projections are four row
ranges of one `[1793, 2560]` BF16 `contiguous_le_v1` parent: 512 router rows, one shared logit row, and
640+640 shared expert rows. The first 513 rows are the routing control weight `[513, 2560]`
(`E+1` rows: the routed logits, then one independent shared logit); the remaining 1280 rows
are the shared expert's gate_up `[1280, 2560]`. The shared down projection is an independent
`[2560, 640]` object.

The routed expert bank is two batched NVFP4 objects. `experts/gate` and `experts/up` are row
ranges inside each expert's `[1280, 2560]` matrix of the `[512, 1280, 2560]` bank (gate rows
`[0,640)`, up rows `[640,1280)`); `experts/down` is the whole `[2560, 640]` matrix of each
expert of the `[512, 2560, 640]` bank. Each of the three parameters has 512 binding parts, one
per expert, and each part is a matrix range of the batched object.

### 4.5 PLE

| Parameter | Object | Format | Layout | Shape | Range | Rows |
|---|---|---|---|---|---|---|
| `ple/table` | `weight/000098` .. `weight/000225` (128 shards) | nf4_g16_e4m3fn | row_paged_g16_4k_v1 | `[2500012, 160]` | `[0, 400001920)` each | whole shard |
| `ple/key` | `weight/000236` | bf16 | contiguous_le_v1 | `[12800, 2560]` | `[0, 26214400)` | `[0,10240)` |
| `ple/value` | `weight/000236` | bf16 | contiguous_le_v1 | `[12800, 2560]` | `[26214400, 32768000)` | `[10240,12800)` |
| `ple/norm_key` | `weight/000550` | bf16 | contiguous_le_v1 | `[10240]` | whole | — |
| `ple/norm_query` | `weight/000551` | bf16 | contiguous_le_v1 | `[10240]` | whole | — |
| `ple/norm_conv` | `weight/000552` | bf16 | contiguous_le_v1 | `[10240]` | whole | — |
| `ple/convolution` | `weight/000553` | bf16 | contiguous_le_v1 | `[4, 10240]` | whole | — |

The PLE key and value projections are two row ranges of one `[12800, 2560]` BF16 parent: the key
projection is `[10240, 2560]` (the four streams of 2560 features) and the value projection is
`[2560, 2560]` (shared by all four streams). The three norm weights are the `[10240]`
stream-major vectors of the gate, the query and the convolution; the convolution kernel is
stored tap-major over the 10240 channels.

The table is 128 NF4 shards. Each shard object has the full `[2500012, 160]` geometry and
`row_paged_g16_4k_v1` encoding (45 rows per 4096-byte page, 80 low-even NF4 code bytes and ten
E4M3 scale bytes per row). The conversion report maps shard `i` to the source tensor
`ple_embedding.ngram_embedding.shard_i.weight`, so the shards are the ordered list of the
checkpoint's n-gram embedding modules. Section 8.1 derives the global row space that the
hash addresses.

### 4.6 Embedding and main head

| Parameter | Object | Format | Layout | Shape |
|---|---|---|---|---|
| `text/token_embedding` | `weight/000525` | bf16 | contiguous_le_v1 | `[248320, 2560]` |
| `text/output_head` | `weight/000526` | bf16 | contiguous_le_v1 | `[248320, 2560]` |

Both are full-vocabulary BF16 matrices (1,271,398,400 B each). The MTP component reuses the same
two objects (`mtp/token_embedding`, `mtp/output_head`).

## 5. The four-stream gated residual

The upstream contract is `include/ninfer/ops/gated_residual.h` (upstream lines 11-147). The
residual is a `[H, S, M]` BF16 tensor with `H = 2560`, `S = 4` and `M = tokens * batch`; the
channel index is `c = d + H*s`. Every norm gain is an **offset** gain: `1 + w` is not rounded to
BF16 before the multiplication.

### 5.1 `hc_expand_norm` (upstream lines 11-28)

```text
residual[d,s,m]   = embedding[d,m]                       (exact BF16 word copy)
normalized[d,s,m] = embedding[d,m] * (1 + norm_weight[d,s])
                    / sqrt( sum_d embedding[d,m]^2 / H + epsilon )
```

The embedding is replicated across the four streams by word copy, including signed zero. The
norm weight is `[H, S]`, viewed from the flat `[10240]` parameter.

### 5.2 `hc_grouped_rmsnorm` (upstream lines 30-40)

```text
normalized[d,s,m] = residual[d,s,m] * (1 + norm_weight[d,s])
                    / sqrt( sum_d residual[d,s,m]^2 / H + epsilon )
```

Each stream has its own statistics and its own affine weight.

### 5.3 `hc_combine` (upstream lines 42-54)

```text
updated_residual[d,s,m] = residual[d,s,m] + injection[s,m] * block_output[d,m]
```

`block_output` is `[H, M]` and `injection` is FP32 `[S, M]` holding already activated
coefficients in `[0,2]`. The coefficient is applied directly: there is no second sigmoid and no
further scaling at this step.

### 5.4 `hc_combine_norm` (upstream lines 56-67)

`hc_combine` followed by `hc_grouped_rmsnorm` over the **actual BF16 words** of
`updated_residual`, with the next HC's norm weight as the offset gain. The gain `1 + w` is not
rounded to BF16.

The upstream contract declares a second `hc_combine_norm` overload as well (upstream lines
69-76): a unit-weight broadcast-add followed by the same grouped offset RMSNorm, with the
math, the BF16 residual boundary, the layouts and the alias rules of the injection overload at
coefficient 1. It neither reads nor creates an injection tensor.

**This repository does not take that overload.** Every combine of the Flash-Next text trunk
carries an injection: the upstream trunk calls the injection overload at both of its combine
sites (upstream `src/models/qwen4_exp/execution/text.cpp:129` and `:134`), and the PLE path has
its own `ple_conv_add_norm`. The unit-weight overload therefore has no call site, and the
operation contract this repository writes does not include it.

### 5.5 `hc_mix` (upstream lines 78-115)

```text
[a, b]   = down_injection * flatten(normalized)        a: 320, b: 4
u        = SiLU(a / 4)                                  SiLU(v) = v * sigmoid(v)
g        = up * u                                       g: [10240, M]
block_input[d,m]  = sum_s sigmoid(g[s*H + d, m]) * normalized[d,s,m] / 4
injection[s,m]    = 2 * sigmoid(b[s, m] / 4)
```

The down and injection projections are one weight: `down_injection` is the BF16 `[324, 10240]`
parent whose rows `[0,320)` are the down projection and whose rows `[320,324)` are the injection
projection. `up` is the BF16 `[10240, 320]` parent with row `s*2560 + d`. The stream gates are
independent, and `injection` is FP32 with saturation endpoints 0 and 2. The intermediate `a`,
`b`, `u` and `g` are private; they are not observable cast boundaries.

### 5.6 `hc_final_mix` (upstream lines 117-123)

The same formula with the down-only `[320, 10240]` weight: there is no `b` and no injection, and
the result is the BF16 sample hidden `[H, M]`.

## 6. The text trunk order

The trunk order is the upstream `src/models/qwen4_exp/execution/text.cpp` (upstream lines
28-171).

```text
stem:   embedding -> hc_expand_norm(input, layers[0].attention_hc.norm) -> residual, normalized

layer i (0 .. 47):
  1  hc_mix(normalized, layers[i].attention_hc.mix)        -> input, injection
  2  mixer(input)                                           -> output      (GDN or QSA)
  3  hc_combine_norm(residual, output, injection,
                     layers[i].moe_hc.norm)                 -> residual, normalized
  4  hc_mix(normalized, layers[i].moe_hc.mix)               -> input, injection
  5  MoE(input)                                             -> output
  6  combine:
       i + 1 == ple.layer (1)   -> hc_combine(residual, output, injection, residual)
       otherwise                -> hc_combine_norm(residual, output, injection, next_norm)
                                   next_norm = layers[i+1].attention_hc.norm
                                   next_norm = final_hc.norm when i + 1 == layers.size()
  7  when i + 1 == ple.layer: PLE runs (lookup -> gate -> conv+norm),
     and its next HC is layers[ple.layer].attention_hc

finish: hc_final_mix(normalized, final_hc.mix) -> sample_hidden -> main head -> logits
```

Two consequences of this order are worth stating explicitly, because both are easy to get wrong
and neither is visible in a shape assertion:

- The MoE HC's norm weight is applied by step 3, **before** the MoE consumes the mixed input of
  step 4. The residual that the layer's combine writes is therefore normalized with the
  *next* layer's attention HC norm (step 6), not with the current layer's.
- The PLE layer's combine deliberately skips the normalization (step 6, first branch) and the
  PLE supplies the normalization itself, because PLE adds to the residual between the two
  layers.

The MTP conditioning is the four-stream residual **before** the final mixer, not the sample
hidden (`src/models/qwen4_exp/execution/text.cpp:153-165`).

## 7. The QSA mathematics

The upstream contract is `include/ninfer/ops/qsa.h` (upstream lines 11-373). The QSA layer keeps
the complete main K/V; the four-token compression applies to the index key only.

### 7.1 `qsa_prepare` (upstream lines 223-302)

Normalization and rotation:

```text
N_D(x, w) = x * (1 + FP32(w)) / sqrt( sum(x*x) / D + rms_epsilon )      (per head)

R(z, rho) rotates the pairs (i, i+32), i in [0,32), by rho[axis(i)] * theta^(-2i/64)
          axis(i) = i % 3 on the canonical three-axis rho
          R[i]    = z[i] * cos - z[i+32] * sin
          R[i+32] = z[i+32] * cos + z[i] * sin
          dimensions [64, D) retain z
```

A single-axis (A=1) coordinate is broadcast to the three axes. With `p = positions[t,b]` and
`t < valid_columns[b]`:

```text
query[:,h,t,b]       = BF16( R( N_256(projected.query[:,h,t,b], query_norm), rho[t,:,b] ) )
index_query[:,h,t,b] = BF16( R( N_128(projected.index_query[:,h,t,b], index_query_norm), rho ) )
k                   = R( N_256(projected.key[:,h,t,b], key_norm), rho )
v                   = projected.value[:,h,t,b]
```

Cache encodings (upstream/other encodings): a BF16 main cache stores BF16(k) and FP16_RNE(v). For
upstream's quantized caches, `k` enters the fixed FP32 H256/16 Hadamard and the storage encoder
directly from norm and RoPE, with no intermediate BF16 rounding; there INT8-G64 and FP8 transform
K only, while NVFP4-G16 and K8V4 transform both K and V. The attention consumer owns the matching
Q transform and any value-basis inversion. This Hadamard description is generic upstream context;
it is **not** this package's INT8-G64 recipe.

Implemented route (this package, no Hadamard): this package supports both the BF16-K / FP16-V cache
and the INT8-G64 cache. INT8-G64 quantizes the FP32 norm+RoPE key (K, direct) and the FP32 value
projection (V, direct) without BF16 staging, with `s = FP16_RNE(absmax/127)`, `inv = 1/FP32(s)` and
`code = clamp(RNE(x*inv))`, zero scale mapping to zero code. It uses **no Hadamard** rotation:
`include/ninfer/ops/qsa.h` defines the
codec and `qsa_sparse_gqa` decodes `float(code) * float(scale[d/64])`. The BF16/FP16 path is the
default (`EngineOptions.kv_cache == BFloat16`, i.e. `--kv-dtype bf16`); selecting
`--kv-dtype int8` switches the QSA main cache to INT8-G64 while the index-K plane stays BF16. The
indexer and tail math are unchanged.

Index blocks: with `F = positions[0,b]` and `n = valid_columns[b]`, each newly completed block
`g` in `[floor(F/4), floor((F+n)/4))` writes

```text
u = BF16( mean(raw_index_key[4g : 4g+4]) )
index.K[g] = BF16( R( N_128(u, index_key_norm), rho[4g] ) )
```

Raw keys preceding `F` come from the previous call's canonical tail at `F`; the others come
from the projection. A block that starts before `F` uses the tail's first RoPE position,
otherwise the current call's coordinates. The raw index-key words and the actual coordinates are
copied to the records; A=1 replicates the coordinate to all three record axes. Only complete
blocks are written, and no causal frontier is published. Main token `p` addresses
`table[p/64, table_rows[b]]` row `p%64`; index block `g` addresses the same table at `g/16` row
`g%16`.

### 7.2 `qsa_prepare_kv` (upstream lines 304-320)

The K/V, compressed index-key and raw-record effects of `qsa_prepare` without the query inputs
and outputs. The K normalization and RoPE, the V encoding, the four-token index-key pooling
with its BF16 mean boundary and the cross-call tail and coordinate selection are identical.

### 7.3 `qsa_indexer` (upstream lines 114-156)

For each live `(t,b)` with `p = positions[t,b]` and `C = floor((p+1)/4)`, and `g` in `[0,C)`:

```text
score[g] = sum_{h=0..3} max( 0, sum_{d=0..127} index_query[d,h,t,b] * index.K[d,g] )
```

The common positive `1/sqrt(128)` factor is omitted because only the ranking is observable. The
selection keeps `min(512, C)` highest scores, and exact numeric ties prefer the smaller logical
`g`. Block `g` addresses `keys.records.page_offsets[g/16, table_rows[b]]`, row `g%16` of its
record. The four index heads produce **one shared selection** for all query heads, and the
incomplete token tail is not part of the selection. When `C <= 512` every block is selected
without reading Q, the keys or the page table.

### 7.4 `qsa_sparse_gqa` (upstream lines 173-221)

For each live `(t,b)` with `p = positions[t,b]`, `C = floor((p+1)/4)` and `c = block_counts[t,b]`:

```text
J = { 4g, 4g+1, 4g+2, 4g+3 : g in the first c block_ids }  union  [4C, p+1)

for head h, kvh = floor(h/12):
  score[j]  = dot(query[:,h,t,b], K[:,j,kvh]) / 16
  attention[d,h] = sum_{j in J} softmax(score)[j] * V[d,j,kvh]
  out[d,h,t,b]   = BF16( attention[d,h] * sigmoid(FP32(output_gate[d,h,t,b])) )
```

There is no attention-output BF16 rounding before the gate, and the indexer scores never enter
the logits. Logical token `j` addresses `table[j/64, table_rows[b]]` row `j%64`. An empty `J`
and an inert query produce exact `+0`. For a quantized cache the keys represent `R*K` with
`R = H256/16`, so the logits use `R*query` and decoded keys; NVFP4 and K8V4 values represent
`R*V`, so `R^T` is applied to the fully reduced attention before the gate. A query attends at
most `512*4 + 3` tokens.

### 7.5 `qsa_tail_extract` (upstream lines 322-371)

For row `b`, with `F0 = records.base_positions[b]`, `a = accepted_columns[b]`, `F1 = F0 + a`,
`r = F1 % 4` and `s = F1 - r`:

```text
after.raw_keys[c,j,b] = BF16 +0                                  if j >= r
                         before.raw_keys[c, s+j-(F0-F0%4), b]      if s+j < F0
                         records.raw_keys[c, s+j-F0, b]            otherwise

after.first_rope[:,b] = [0,0,0]                                  if r == 0
                         before.first_rope[:,b]                   if s < F0
                         records.rope_positions[:, s-F0, b]        otherwise
```

`before` is the canonical state at `F0`: its first `F0%4` raw columns hold the unfinished
four-token block in chronological order, the remaining columns are BF16 `+0`, and `first_rope`
holds that block's first token coordinates, or three I32 zeros when `F0 % 4 == 0`. The
extraction is exact word and I32 copying; no floating-point evaluation is involved.

## 8. The PLE mathematics

The upstream contract is `include/ninfer/ops/ple.h` (upstream lines 12-245) and
`src/models/qwen4_exp/ple/hash.cpp` (upstream lines 14-41). The shared domain is
`H = 2560` features per stream, `C = 4` streams and `D = H*C = 10240` channels, with channel
`c = d + H*s`. The PLE norm is the same offset RMSNorm as the HC:

```text
Norm(x, w, eps)[d] = x[d] * (1 + w[d]) / sqrt( sum_i x[i]^2 / H + eps )
```

PLE consumes the **raw** token ids: vision features never replace the ids that feed the hash.

### 8.1 The n-gram hash

The `ple_hash_controls` resource is 280 bytes: three U64 multipliers followed by sixteen U64
vocabulary sizes and sixteen U64 offsets. Measured from the artifact:

```text
multipliers m[0..2] = 23703573157769, 20109073645365, 8052911324071

vocab_sizes[h] = 20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069,
                 20000077, 20000081, 20000093, 20000107, 20000147, 20000153, 20000159,
                 20000161, 20000171

offsets[h]      = 0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228,
                 140000297, 160000374, 180000455, 200000548, 220000655, 240000802,
                 260000955, 280001114, 300001275
```

The hash of one token id `x` with the two preceding ids `tail = {older, previous}` (oldest
first) is:

```text
older  = eos if tail[1] == eos else tail[0]
pair   = U64(x) * m[0] XOR U64(tail[1]) * m[1]
triple = pair XOR U64(older) * m[2]

for h in 0..15:
  word  = int64_bits( pair if h < 8 else triple )
  index = word % vocab_sizes[h]      (positive modulo: a negative remainder adds vocab_sizes[h])
  row[h] = index + offsets[h]
```

The tail advances to `{tail[1], x}` after every token. Heads 0..7 use the pair, heads 8..15 use
the triple, so one token addresses 16 rows. The row space is therefore partitioned among the
heads: head `h` owns the global rows `[offsets[h], offsets[h] + vocab_sizes[h])`.

The sixteen vocabulary sizes sum to 320,001,446 global rows, while the table holds
`128 * 2,500,012 = 320,001,536` rows.

**The shard assignment is an assumption, not a proof.** The artifact directory does
not record the global row range of each shard: every shard's binding claims the whole object
(`[0, 400001920)`), and only the conversion report's `methods` entries show that shard `i`
comes from the source tensor `ple_embedding.ngram_embedding.shard_i.weight`. The assignment
follows from the ordered shard list together with the hash controls: the global row space is
partitioned among the heads by `offsets`, the shards hold the global rows in order, and the 90
rows of difference are the unused tail of the last shard. On that reading, global row `r`
would live in shard `r / 2500012` at row `r % 2500012` of that shard.

Task 8's qualification test pins the shard index against the conversion report's `methods`
entries for all 128 shards, their shape, layout and PLE layer role, and covers rows on both sides
of a shard boundary. It does not prove the ordering itself: the ordered-shard assumption is
carried forward and settled by the reference model's per-token parity in task 11, where a wrong
shard or a wrong row offset selects a plausible but wrong embedding that no shape or range
assertion can see.

### 8.2 The row lookup

`ngram_embedding_lookup` (upstream lines 21-60) concatenates sixteen exact row lookups into a
BF16 embedding `[2560, T, B]`. For each live `(t,b)`, `x` is the token id, `p` the preceding id
and `o` the id before `p`; ids before `t = 0` come from the previous call's tail, and a `p`
equal to `eos` replaces `o` by `eos`. Each head contributes 160 features in head order, so the
concatenation is `[2560, T, B]`. A row that no shard covers contributes exact `+0` words.

The shard pages keep the `row_paged_g16_4k_v1` encoding: 45 rows per 4096-byte page, each row
holding 80 low-even NF4 code bytes followed by ten non-negative E4M3 scale bytes (0..126). The
upstream Op indexes a prepared BF16 word table (`make_nf4_bf16_lut()`) and performs no
floating-point arithmetic, so signed zero is preserved.

### 8.3 `ple_gate` (upstream lines 143-172)

For each active `(t,b)` with `0 <= t < n[b]` and each stream `s`, with `eps = rms_epsilon`:

```text
k_s = Norm(projected.key[:,s,t,b],   norm_key[:,s],   eps)
q_s = Norm(residual[:,s,t,b],        norm_query[:,s], eps)
a_s = sum_d k_s[d] * q_s[d] / sqrt(H)
v_s = sign(a_s) * sqrt( max(|a_s|, 1e-6) )
g_s = 1 / (1 + exp(-v_s))
ideal_U[d,s,t,b]   = g_s * projected.value[d,t,b]
ideal_N[:,s,t,b]   = Norm(U[:,s,t,b], norm_conv[:,s], eps)
```

`sign(0) = 0`, so the gate is 0.5 at zero. The gate floor `1e-6` is independent of `eps`. `U` is
the represented value of the actual BF16 `gated_value` output, and the convolution norm must
consume exactly those words.

### 8.4 `ple_conv_add` and `ple_conv_add_norm` (upstream lines 174-215)

The convolution input is the nine preceding normalized columns plus the current ones:

```text
N[c,k,b] = before.history[b][c, 9+k]                 for -9 <= k < 0
           current.values[c, current.offsets[b]+k, b] for 0 <= k < n[b]

for 0 <= t < n[b], c = d + H*s:
  v[c,t,b]           = sum_{j=0..3} kernel[c,j] * N[c,t-9+3j,b]
  ideal_Y[d,s,t,b]   = residual[d,s,t,b] + gated_value[d,s,t,b] + SiLU(v[c,t,b])
  ideal_Z[:,s,t,b]   = Norm(Y[:,s,t,b], next_hc_norm_weight[:,s], next_hc_epsilon)
```

`SiLU(x) = x / (1 + exp(-x))`. Tap 0 reads `t-9` and tap 3 reads `t`; the dilation is 3 and
there is no bias. The norm entry consumes the actual `updated_residual` words. There is no
public intermediate rounding between the convolution, the SiLU and the residual sum.

### 8.5 `ple_state_extract` (upstream lines 217-243)

For row `b` with `a = accepted_columns[b]`, channel `c` and `j` in `[0,9)`, with `k = a-9+j`:

```text
after.history[b][c,j] = before.history[b][c, 9+k]   if k < 0
                        records.values[c, k, b]    otherwise
```

`a = 0` copies the complete `before` history. The extraction is exact BF16 word copying.

## 9. MoE routing and the expert geometry

### 9.1 The routing control

The upstream `MoeWeights.control` is a BF16 `[E+1, H]` weight: the routed logits, then one
independent shared logit (`include/ninfer/ops/moe.h:110-114`). In this artifact the control is
the first 513 rows of the `[1793, 2560]` parent: rows `[0,512)` are `moe/router` and row 512 is
`moe/shared_score`.

`topk_softmax_route` (upstream lines 131-143) computes, per token, `l = control * x` in BF16,
selects the K = 10 greatest `l[0:E]` descending with ties broken by the lower expert id, and
publishes their ids together with their softmax coefficients. `norm_topk_prob = true` makes
those coefficients the softmax taken over the ten selected logits, so they sum to one. The
shared coefficient is `sigmoid(l[E])`, published separately.

### 9.2 The expert contributions

`F_e(x) = down_e * (activation(gate_e * x, up_e * x))` with the coefficient exactly one
(upstream lines 194-220). The routed contribution is
`sum_j coefficient[j,t] * F_{ids[j,t]}(x[:,t])` over the selected experts. The shared expert
contributes `sigmoid(l[E]) * F_shared(x[:,t])` exactly once, with the same SwiGLU shape as a
routed expert. A top-k selection restricted to a subset is not renormalized.

The shared expert's `gate_up` is the `[1280, 2560]` row range `[513,1793)` of the `[1793, 2560]`
parent (gate rows first, then up rows) and its `down` is the independent `[2560, 640]` object.

### 9.3 The batched NVFP4 expert bank

Both routed banks use `batched_block_scale_k16_m128x4_v1`: a code plane, a scale plane and one
FP32 divisor per matrix. The element order is matrix-major, then row-major inside the matrix,
so the binding ranges of section 4.4 are matrix ranges. The gate_up bank is `[512, 1280, 2560]`
(943,720,448 B) and the down bank is `[512, 2560, 640]` (471,861,248 B). When a rank or a
step selects a subset of experts, the scale tiles and the per-matrix divisor must follow the
expert: a mispaired scale or divisor leaves the totals plausible while each expert is wrong.

### 9.4 The activation policies

The 1205 use edges carry the policy of the consuming operator: 1058 `A16Only`, 144 `AllowA4`
and 3 `AllowA8`. The 144 `AllowA4` edges are exactly the three routed expert parameters of the
48 text MoE layers (`experts/gate`, `experts/up`, `experts/down`); each of them carries the
auxiliary `activation_input_divisor`, a range of the FP32 `[48, 2]` object
`auxiliary/shared/expert_activation_divisors`. The three `AllowA8` edges are the MTP expert
parameters. Everything else in the text namespace is `A16Only`.

## 10. The decode boundary

The repository's typed binding maps each numeric format onto exactly one canonical storage
layout (`src/artifact/typed_binding.cpp:16-38`), and the ops consume the decoded planes of that
layout. Against the artifact's census:

| Artifact format and layout | Status in this repository |
|---|---|
| `bf16` / `contiguous_le_v1` | Usable as is. The BF16 linear path and the elementwise ops consume BF16 natively. |
| `fp32` / `contiguous_le_v1` | Usable as is. The GDN control vectors and the activation divisors are not GEMM operands. |
| `q8_g32_fp16` / `row_split_k128_v1` | Usable as is. The W8 group-32 row-split GEMM exists (`src/ops/linear/w8`). |
| `q4_g64_fp16` / `row_split_k128_v1` | Usable as is. The Q4 group-64 row-split GEMM exists (`src/ops/linear/q4`); this object is the M3 proposal head. |
| `nvfp4` / `batched_block_scale_k16_m128x4_v1` | Usable. The routed bank decodes through the batched NVFP4 MoE ops; the full-model route serves each expert pair from the resident slot cache (`moe_routed_nvfp4_cached`) and the four-layer parity path uses the dense rank shard. |
| `nf4_g16_e4m3fn` / `row_paged_g16_4k_v1` | Decoded. The reader addresses a row (`row_paged_nf4_geometry`, `row_paged_nf4_row_offset`) and the PLE lookup Op (`src/ops/ple/lookup.cu`) yields the BF16 words of the codebook product divided by the stored per-shard FP32 divisor. The table is not resident as a whole: the caller stages the addressed row bytes and the 128 divisors. |
| `fp8_e4m3fn_block128x128_bf16` / `block_scale_m128_k128_v1` | **Not usable yet.** The repository's FP8 GEMM is the row-scaled `FP8_E4M3FN_ROW_BF16S` format; the block-128x128 variant has no GEMM. Both objects of this format are the MTP expert banks (M3). |

The `text/*` parameter that still needs a new decode path is therefore the routed expert bank
(batched NVFP4). The PLE table (NF4) is decoded by `src/ops/ple/lookup.cu`. Every other text
parameter is BF16, FP32 or a Q8 row-split projection, all of which the repository already
decodes.

### 10.1 Full-model execution width and expert residency

The full 48-layer implementation runs at tensor-parallel width 2 only. Each rank owns 256 whole
experts of every layer, and the expert slot cache is sized per rank; TP1 remains the reduced
four-layer parity path and is not a full-model execution mode. A layer can select up to 256 of a
rank's experts, so an explicit `--expert-cache-mib N` must hold at least 256 pairs
(`256 * 2,764,800` bytes); smaller values are rejected at load time. The cache size changes how
often a pair is read from the artifact, never the arithmetic: a warm run and a run with reloads
produce bit-identical logits.

`--expert-cache-profile PATH` seeds the resident set from a static hot-to-cold list and freezes
proactive (layered/tier) swaps for the profiled workload. It is a residency hint, not a zero-miss
correctness contract: a routed expert that is not resident is still admitted on demand (an artifact
read plus GPU recompute) even while the profile is frozen, so an out-of-profile prompt stays correct
and only pays the reload cost. The frozen zero-miss fast path applies only while routing stays
inside the seeded set.

The resident cache must hold the workload's hot working set. On the 2x32GB target the expert set
does not fit beside the full 262144-token KV cache: `--expert-cache-mib 15000` gives a ~0.80 lookup
hit and ~18-22 committed tok/s, and 20000 gives ~0.99 hit (with `--expert-mode layered`) at ~45-54.
The fast path is to free VRAM from the KV cache (keep a small resident span, as the layer-split
engines do) and use `--expert-cache-mib 22500`: with a small resident KV (an 8192-token
`--max-context` in the benchmark) the static profile reaches ~0.9995 hit and ~62-64 committed tok/s
at zero miss. Serving the full 262144-token capacity therefore requires paging the KV beyond a small
resident span; without that paging the expert cache stays smaller and the hit rate and throughput
drop. This is the current zero-miss ceiling; the historical 70.54 figure was an earlier
workload/configuration, and going higher needs per-operator work. The profile is workload-specific:
regenerate it with `NINFER_EXPERT_PROFILE_DUMP=PATH` on a representative decode run and merge the
per-rank `PATH.rank0`/`PATH.rank1` dumps (each line `layer global_expert_id count`, misses included).

The public Engine route is wired for this two-rank package. One Engine owns one resident model on
`devices = {0, 1}`, admits one active request, and runs the text trunk eagerly; it does not plan a
mixed decode unit and does not retain lanes across requests. The 262144-token profile uses
`--kv-capacity 262144` (the native maximum) and, with `--expert-cache-mib auto`, sizes the resident
expert cache from the memory left after weights, KV/state and workspace. The 8-token prompt
`{1024, 7, 98140, 33, 4097, 512, 100, 2048}` produces the same greedy continuation through the
Engine as through the direct 48-layer trunk. After the per-QSA-layer residency correction of
§13.1, a four-token request samples `4818 84666 96991 22024`; the earlier
`4818 24534 128386 442` sequence was produced while every QSA layer shared one K/V cache and
therefore decoded eleven of its twelve QSA layers from another layer's history.

## 11. KV and expert residency geometry

### 11.1 KV layout

The QSA cache has two selectable main-cache profiles. `BFloat16` (the default) stores BF16 keys
with FP16 values; `Int8Group64` (`--kv-dtype int8`) stores I8 K/V codes plus one FP16 scale per
contiguous 64-feature group. The indexer always keeps its BF16 compressed keys. Every one of the
12 QSA layers owns its own K/V planes, canonical tail and record scratch: a layer's decode must
read that layer's history, not the last QSA layer's. `TextState` allocates
`pages_ = capacity / 64 + 1` page slots per QSA layer; the final page is the canonical tail that
holds the in-progress block, so an exact multiple of 64 tokens still needs one more slot than
`capacity / 64`. The per-rank TP2 page of one QSA layer is:

| Plane, per rank, per QSA layer and page | Extent | BF16/FP16 bytes | INT8-G64 bytes |
|---|---|---:|---:|
| K keys | `256 × 64 × (kv_heads/tp = 1)` | 32,768 (BF16) | 16,384 (I8) |
| V values | same | 32,768 (FP16) | 16,384 (I8) |
| K group-64 scales | `(256/64) × 64 × 1` | 0 | 512 (FP16) |
| V group-64 scales | same | 0 | 512 (FP16) |
| Index K keys (BF16) | `128 × 16 × (index_kv_heads = 1) × 2` | 4,096 | 4,096 |
| Per rank, layer and page | | **69,632** | **37,888** |

The Variant's `bytes_per_main_page_group` / `bytes_per_main_page_group_int8` are the per-rank TP2
page across all 12 QSA layers: `12 × 69,632 = 835,584` B for BF16/FP16 and
`12 × 37,888 = 454,656` B for INT8-G64 (token share `405,504` B, always-resident index share
`49,152` B). At the native 262144-token capacity, INT8-G64 is 4097 pages × 454,656 B
= 1,862,725,632 B (≈ 1.73 GiB, ≈ 1.86 GB) per rank; the BF16/FP16 profile is 3,423,691,940 B per
rank for the K/V planes, tails and record scratch together. `MemorySummary::kv_capacity_page_groups`
reports the allocated 4097 pages per layer, not the `capacity / 64 = 4096` token groups; the Engine
preserves the target's own figure instead of replacing it with the capacity-curve group count, and
`MemorySummary::kv_cache` reports `Int8Group64` when that profile is selected.

With `EngineOptions.kv_resident_tokens == 0` (the default) the INT8 cache is full-device and the
per-layer host tier is inactive. The page-cache plumbing for a resident split with INT8 is
implemented: each `QsaPageCache` carries all four planes (K/V codes plus K/V scales) and its
spill/restore copies them verbatim. Both page-level spill/restore and an end-to-end host-tier INT8
decode have now been measured (§13.3): the 59K run keeps 576 of 4097 page groups on device and
3,521 on the host tier, with `kv_payload_bytes = 435,474,644` and `kv_host_bytes = 1,661,349,888`
per rank. The 262,144-capacity allocation with the host tier succeeds; no full 262,144-token
prefill was run. MTP/DFlash and prefix caching remain rejected with INT8 KV until M4, since those
paths still copy 2-byte logical pages.

### 11.2 GDN state

The 36 linear-attention layers hold, per rank, one convolution history and one recurrent state per
layer:

| Part, per rank | Extent | Bytes |
|---|---|---|
| Conv history, per layer | `(10240/tp = 5120) × 3 × 2` | 30,720 |
| Recurrent state, per layer | `128 × 128 × (48/tp = 24) × 4` | 1,572,864 |
| Per rank (36 GDN layers) | | **57,729,024** |

The BF16-K/FP16-V KV planes and the FP32 GDN state are the persistent per-request state; the
workspace and activation arenas are separate and are reused by every round.

### 11.3 Expert cache and the per-rank memory account

A pair is the three routed-expert matrices of one expert in one layer (gate, up, down codes,
scales and divisors), `2,764,800` B. The automatic plan targets the routing-coverage mass of
§10.1 (`5861` pairs at the 0.995 curve point, ≈ 16.2 GB per rank) and takes the smaller of that
target and the memory left after the other allocations, minus a 1 GiB device reserve. An explicit
`--expert-cache-mib N` is that pair cache's byte budget; a budget below one layer's 256 pairs, or
above the available device memory, is rejected at load with the available figure in the message.
`memory_summary().expert_host_bytes` reports the 8,294,400 B of pinned miss staging per rank
(three 2,764,800 B slots).

Measured on 2 × Tesla V100-SXM2 32 GB, FP16 text activations, `--kv-capacity 262144`, TP2:

| Account, per rank | Bytes |
|---|---|
| Dense/control weights (including the FP16 control replacement buffer) | 5,347,210,752 |
| KV payload (4097 pages × 12 QSA layers, tails and record scratch) | 3,423,691,940 |
| Sequence arena (KV + GDN + per-request state) | 3,504,977,572 |
| GDN state reported by `memory_summary()` | 78,938,112 |
| Workspace arena | 1,307,885,568 |
| Expert cache, automatic | 16,204,565,180 |
| Process device use, automatic profile | 30,124,670,976 |
| Process device use, 700 MiB expert cache | 14,653,980,672 |

The host-side figure in `MemorySummary` is the process peak RSS; the artifact volumes are memory
mapped, so only touched pages count. The full-model acceptance run measured 13,498,761,216 B of
host RSS. The automatic profile leaves about 1.9 GiB of the 32 GiB device below the plan's
reservation; the automatic expert cache still fits its 16.2 GB target, so its pair capacity is
unchanged, but the 12-layer KV residency is part of the startup account; an explicit
`--expert-cache-mib` budget is still admitted against the measured post-construction free bytes.

The table above is the BF16/FP16 KV profile and remains the default. The INT8-G64 full-device
payload is `4097 × 454,656 = 1,862,725,632 B (≈ 1.73 GiB)` per rank because the allocation includes
the trailing QSA tail page. The capacity **reservation** is computed from `main_page_groups`
(4096 at `kv_capacity=262144`), so the reservation and the allocated 4097-page payload are distinct
figures; the reservation does not include the tail page's token bytes.

INT8 is not a route to a larger expert cache. The M2 host tier already keeps only a few hundred
device page groups per rank; the measured 59K INT8 host-tier run keeps 576 of 4097 page groups on
device (`kv_payload_bytes = 435,474,644`) and the BF16/FP16 host tier keeps the same 576 groups at
`kv_payload_bytes = 655,061,204` (from
`profiles/bench/kv-host-tier-m2-5b/bench-host-59000-22500.json`). The INT8 host tier therefore
frees only about 0.2 GB of device memory, and the INT8 full-device payload (1.86 GB) is **larger** than the
BF16/FP16 host-tier device KV and consumes more device memory, not less. That headroom is far
smaller than the expert-cache gap needed for 59K zero-miss.

The measured expert-cache probes and 59K hit rate are in §13.3: INT8 host tier admits
`--expert-cache-mib 23700` (8,988 pairs) and rejects 23,800 against 26,026,704,896 B available with
the 1 GiB reserve; INT8 full-device admits 22,000 MiB (8,343 pairs) and is not the acceptance path.
These are probe points, not a mathematical ceiling. The 59K routing union is 8,747 pairs on rank 0
and 9,046 on rank 1, so absolute zero-miss needs at least 9,046 pairs; the highest admitted probe
(8,988 pairs) is 58 pairs short at rank 1 (true shortfall at least ~24 pairs) and a 59K zero-miss
P1 acceptance is infeasible under 4-bit experts on 32 GB, not a profile bug. The measured
59K INT8 run with the maximum cache and the merged 59K profile reaches hit `0.99964` (105 misses).
The automatic plan still targets its existing 0.995 coverage point (`5861` pairs); no INT8 claim
changes that target.

Expert-cache admission reads the post-construction `cudaMemGetInfo` free bytes, not
`device_reservation_bytes`. The plan curve, `MemorySummary`, and the registry consistency assertion
do use the same INT8 token/resident split, so the reported reservation is consistent, but it is not
what the expert cache is admitted against.

## 12. Provenance

- Artifact: `/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer`
  (entry file plus `part-0001..part-0003`).
- Conversion report:
  `/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer.conversion.json`
  (`components`, `objects`, `methods`, `formats`).
- Directory readings: `components.text.config`, `bindings`, `part_bindings`, `uses` and
  `objects` of the artifact directory, read through `Reader::v3_directory()`
  (`src/artifact/reader.h`).
- PLE hash constants: the 280-byte `resource/text/ple_hash_controls` payload of the artifact.
- Upstream semantics: the Qwen4Exp files of the upstream NInfer repository, cited inline with
  their line ranges; the formulas above are transcribed from them and the Op contracts of this
  repository must be written to match.
- Role table and its test: `src/targets/qwen3_8_flash_next/impl/load/roles.{h,cpp}` and
  `tests/targets/qwen3_8_flash_next/test_roles.cpp`.


## 13. M2 acceptance configuration

The M2 text acceptance run is a test configuration, not a product load configuration: the public
Engine route always loads the full 48 layers.

Text activation dtype: this target builds with `NINFER_TEXT_DTYPE=f16` (`build/CMakeCache.txt`),
which is deliberate for `sm_70` — Volta has native FP16 arithmetic but no BF16 tensor cores or
BF16 FMA; BF16 in this codebase is storage plus software conversion to FP32 (see
`ops/common/math.cuh` and the `HcAct`/`unpack_bf16x8` paths), which costs extra instructions on
every unpack. All Op kernels remain dtype-templated (dual BF16/FP16) as a repository convention,
and the CMake default remains `bf16`. All measurements in §13 are the FP16 activation profile.

- The test binds the reduced role set — the first four layers with all 512 experts, the full
  embedding and the full main head — and materializes only those objects on device. Objects
  outside that set are validated only, which is the binder's existing placement contract.
- The reduced stack is a prefix truncation of the real graph, so its last loaded layer (layer 3)
  must normalize with the layer the full graph would have used next, `text/layers/4/attention_hc/norm`.
  That single tensor is therefore part of the reduced role set, and the final mixer
  (`text/final_hc/{down,up}`) still produces the sample hidden. A reference model reproduces the
  same rule: layers `[0, N)` plus the next layer's attention HC norm, then `final_hc.mix`.
- The PLE table is not materialized as a device tensor. `ops::PleNf4Table` carries no per-shard
  device base, so the lookup keeps the table on disk and stages only the rows a call addresses,
  as §8.2 describes. The text state derives the 16 row addresses of each forward with
  `ple_hash_tokens`, fetches those encoded rows through the target's file-backed row source, and
  stages them together with the 128 divisor words. Materializing all 128 shards as one device
  table would require changing the Op contract, which this milestone does not do.
- Greedy parity compares the produced token with `NINFER_FLASH_NEXT_REFERENCE_TOKEN`. The M2
  mathematical oracle is `tools/reference/qwen3_8_flash_next`: it decodes the stored codes, scales
  and divisors (including the per-shard PLE divisors and the per-expert NVFP4 divisors) into a
  naive FP64/FP32 evaluation, uses BF16-K / FP16-V QSA cache semantics, and reproduces the
  observable BF16/FP32 storage boundaries. The 8-token configuration produces token `20560` with
  top-two logit margin `0.086052638`.
- `tests/targets/qwen3_8_flash_next/test_reference_parity.py` checks the greedy token, the
  sixteen PLE hash row numbers of every token, and the selected QSA block set of every token.
  The acceptance criteria are:
  - Short prompt (8 tokens): the greedy token must equal the reference token exactly, and the
    top-two logit margin must be at least `1e-2`. Measured: token `20560`, margin `0.086052638`.
  - Long prompt: the operator-level evidence is exact per-token block-set equality when the
    reference indexer is fed the same `index_query` and `index_keys` as the production kernel.
    Measured at 2100 tokens (`C = 525`, 512 selected): `2100/2100` tokens equal. The model-level
    evidence is exact per-token set equality at 2052 tokens (`C = 513`). At 2100 tokens a
    divergent model-level block set is acceptable only on a token whose truncated score gap
    (rank 512 versus rank 513) is below the measured maximum score perturbation `2.307295`; the
    run must report the number of divergent pruned tokens and the reference boundary gap `δ`.
    Measured: `16` divergent of `49` pruned tokens, every divergent token has a boundary gap in
    `[1.43e-2, 7.21e-1]`, and `δ = 0.7208509`. The greedy token still equals the reference
    (`225013` at 2052 tokens, margin `0.00173172358`).
  - The 2100-token model-level divergence is a conditioning result, not an implementation
    defect. Section 5 rounds `residual` and `normalized` to BF16 words, and `hc_combine_norm`
    amplifies a one-ulp difference when a per-stream RMS is near zero; the smallest measured
    layer-0 per-stream RMS is `1.6761e-3` (stream 0, token 98). The production kernel's FP32
    accumulation and BF16 outputs therefore do not reproduce the reference FP64 evaluation
    bit-for-bit, and the QSA top-512 boundary is discontinuous; these are implementation-profile
    differences, not semantic differences.
- The tokenizer is outside M2: the test feeds token ids directly.

### 13.1 M4 full-model speed and quality measurements

Measured on 2 × Tesla V100-SXM2 32 GB, `sm_70`, CUDA 12.8, NCCL 12.8, tensor-parallel width 2,
eager decode, from the artifact
`/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer`. The speed driver is
`tools/bench/run_flash_next_bench.py`, which invokes
`build/tests/ninfer_flash_next_engine_bench`; that binary calls only the public `Engine` API. The
quality driver is `tests/targets/qwen3_8_flash_next/test_reference_parity.py` against
`tools/reference/qwen3_8_flash_next` in its 48-layer mode. All prompts are raw token ids; the
tokenizer is outside this milestone. The speed table below was measured with the BF16/FP16 KV
profile; the bench binary and `run_flash_next_bench.py` both default to `int8`, so pass the profile
explicitly:

```bash
python3 tools/bench/run_flash_next_bench.py --kv-cache bf16 \
  --cases 512,3700,15000,59000 --decode-tokens 32 --reps 2
```

Until M4, MTP/DFlash benchmarks must likewise pass `--kv-cache bf16`: the current INT8-G64
planner rejects a speculative backend at construction.

**48-layer parity and NLL.** The canonical 8-token prompt
`{1024, 7, 98140, 33, 4097, 512, 100, 2048}`:

| Step | Reference greedy | Reference NLL | Reference top-2 margin | Engine greedy | C++ NLL of the reference token |
|---|---|---|---|---|---|
| 0 | 144389 | 9.18585628 | 0.0861407068 | 4818 | 9.68033919 |
| 1 | 114118 | 6.06655661 | 0.420280786 | 84666 | 5.81066829 |
| 2 | 6361 | 7.92432541 | 0.0410926689 | 96991 | 8.34643259 |
| 3 | 237099 | 7.91240608 | 0.212687346 | 22024 | 8.25426571 |
| 4 | 63771 | 8.34589121 | 0.298710259 | 55993 | 9.28163012 |
| 5 | 94918 | 9.33204020 | 0.0762629217 | 1051 | 9.44047384 |
| 6 | 89275 | 8.70678878 | 0.142694319 | 94135 | 9.11335891 |
| 7 | 80816 | 7.95790514 | 0.0812308532 | 55993 | 8.62171247 |

The reference run took `1848.908` s for its eight full-sequence forwards; the Engine prefill of
the same prompt took `2.919` s. Reference mean NLL is `8.17897121`, C++ mean NLL of the same
eight reference tokens is `8.56861014`; the per-step difference has mean `0.38964` and maximum
`0.93574`. The acceptance bound is `1.0` nat, which covers the measured 48-layer implementation
profile: over the same nine-token prefill the reference and C++ logits have RMS difference
`0.14157`, maximum absolute difference `0.79774` and correlation `0.97626`. The reference's
top-two margin is below `0.8` at all eight steps (maximum `0.4203`), so greedy token equality is
not a stable criterion on this prompt. The parity test therefore requires an exact token match
only where the reference margin is at least `0.8` and reports every other divergence as a boundary
event. There are no above-bound mismatches; all eight steps are boundary events. The NLL
agreement, not the argmax of a flat distribution, is the quality evidence. This is an
eight-token, single-prompt sample and is not a corpus-level quality result.

The first 48-layer run exposed a real defect rather than a tolerance issue: `TextState` kept one
QSA K/V plane and one canonical tail shared by all 12 QSA layers. Prefill is correct because each
layer consumes its own K/V before the next layer overwrites the plane; decode is not, because the
next round reads the planes left by the last QSA layer. In an 8-layer reduced stack (QSA layers 3
and 7) the layer-3 mixer differed from an expanded prefill by `1.08` while layers 0-2 matched
exactly; the 4-layer stack (one QSA layer) matched. The correction gives every QSA layer its own
K/V planes, tail and tail publishing slot, and multiplies the Variant's KV page-group account by
the 12 QSA layers. The full model's prefill and decode now agree; the four-token Engine sequence
after the correction is `4818 84666 96991 22024`.

**Speed.** Single request, greedy, `expert_cache_mib=0` (auto), `kv_capacity=262144`,
`prefill_chunk=1024`, 32 requested output tokens (31 committed decode tokens). The token-id
corpus cycles the same eight-token prompt to the requested occupancy. Warm state: one untimed
warmup per case, then two measured repetitions; the hit rate is the mean and the miss bytes are
the two-repetition total. `occupied` is prompt tokens plus the requested decode tokens.

| Occupied | Prompt | Decode | Committed tok/s | TTFT (ms) | Expert hit rate | Miss bytes | Prefill tok/s |
|---|---|---|---|---|---|---|---|
| 544 | 512 | 32 | 0.814 | 5389.4 | 99.995% | 2,764,800 | 95.0 |
| 3,732 | 3,700 | 32 | 0.758 | 36398.6 | 98.326% | 1,186,099,200 | 101.6 |
| 15,032 | 15,000 | 32 | 0.749 | 151467.1 | 99.599% | 528,076,800 | 99.0 |
| 59,032 | 59,000 | 32 | 0.718 | 623751.1 | 99.973% | 102,297,600 | 94.6 |

`committed tok/s` is committed decode tokens divided by `GenerationTimings::decode_seconds`;
TTFT is `first_token_seconds`; prefill tok/s is prompt tokens divided by `prefill_seconds`. MTP is
outside this milestone, so acceptance is N/A and every reported token is a committed target token.
The measured decode is about `0.72-0.81` tok/s and prefill about `95-102` tok/s; this is a
batch-1, eager, no-MTP measurement of the full 48-layer package and is far below the 27B
NVFP4 release profile. No flash-next speed gate exists, so this table is a measurement, not a
release acceptance.

**Memory.** §11.3 records the corrected per-rank account: automatic expert cache
`16,204,565,180` B, KV/state `3,423,691,940` B, process device use `30,124,670,976` B, and
`13,498,761,216` B peak host RSS. The automatic warm 8-token run reports `1799/1799` expert
lookups as hits with zero miss bytes. The 700 MiB explicit cache measures
`14,653,980,672` B of device use.

**Limitations.**

- The reference NLL is eight tokens on one token-id prompt. It is a smoke-quality number, not a
  corpus evaluation; no tokenizer, chat template, or benchmark corpus is part of M4.
- Greedy token equality is reported only above the reference `0.8` top-two margin. The model's
  distributions on this prompt are flat (margins `0.04-0.42`), and the reference FP64/BF16
  evaluation versus the product FP16 activation profile produces a measured `0.80` maximum logit
  difference over 48 layers. The table's token differences are boundary events under that bound.
- The speed table is eager, batch 1, without MTP. It does not support a claim about MTP or
  concurrent serving.
- The earlier §10.1 token list predates the per-QSA-layer correction and is superseded above.

### 13.2 M5-9 implementation-profile changes under the R55 oracle criterion

R55 replaces the development-time bit-exact gate for kernel performance work with (a) the
independent FP64 oracle and (b) behavioral equivalence on the fixed parity sample. The oracle
criteria are `moe_nvfp4_test` (top-K ids exact, coefficients and shared gate within the declared
FP32 tolerance), `gated_residual_test` (FP64 block-input and injection oracle), `qsa_test`,
`qsa_reduction_order_test`, and `tp2_equivalence_test` (both ranks choose the same route). A
change that keeps the arithmetic unchanged, such as a hoist, tiling or launch merge, still has to
be bit-exact; a change that deliberately reassociates a reduction has to pass the oracle and
record the new behavioral sample here.

**Router.** `moe_nvfp4_route` now has a single-launch `T == 1` evaluator. The 65 row tiles write
the same row logits as before; a device-wide fence plus an atomic counter lets the last tile
perform the top-10 selection and softmax, and reset the counter. The selection is one warp over
16 per-lane logits instead of a 512-thread CTA with ten `__syncthreads` rounds. The accumulation
of each row is unchanged, and the ranking and softmax still consume the published logits, so the
route ids, coefficients and shared gate are unchanged (the engine golden was unchanged by this
step; it was re-baselined later by the HC change below). The standalone selection kernel measured
`0.0205 ms` per rank-layer before the rewrite and is no longer a separate launch.

**HC down/up.** The registered FP16 text profile previously sent the `320 x 10240` HC down
projection through `Fp16VoltaMmaDecodeSchedule`: one warp per eight rows, 40 warps in total, with
K serialized inside each warp. `hc_mix`/`hc_final_mix` now take the BF16 fused route for FP16 as
well: one CTA per output row, eight warps split the 10240-element contraction, each warp reduces
in FP32 and the warps' partials are summed in FP32. The up projection and the four stream gates
stay in the fused `hc_mix_up_gate` kernel. The Qwen3.8 Flash-Next weights bind as `FP16_CTRL`
under the FP16 text profile, so no weight is repacked at runtime. This is a reduction-association
change: the FP64 `gated_residual_test` passes the FP16 `M=1` block input with relative L2
`2.38e-4` (criterion `9.77e-4`) and the injection with the FP32 criterion. The BF16 route is the
same code with the same BF16 un-pack and is numerically unchanged. `attn_hc + moe_hc` fell from
`12.18 ms` to `6.70 ms` for the two-rank decode round.

**Routed decode.** The single-token slot-bank kernels decode NVFP4 with two shared-memory LUTs
(256 E2M1x2 pairs and 256 E4M3 scales) instead of the Volta bit-synthesis path, load the FP32
down activation as `float4` vectors, and use one row per warp for gate/up and two rows per warp
for down. The per-row FMA order and the warp reduction are unchanged; only the tile grouping and
the decode instruction sequence change, so the routed destination is bit-identical to the prior
slot-bank implementation. The isolated ten-expert kernel time is `0.0315 ms` gate/up plus
`0.0296 ms` down (was `0.0510 + 0.0585 ms` before the R55 work). `ExpertRuntime` also splits the
routed call into `routed_launch`/`routed_finish`: both ranks enqueue the gate/up and down kernels
before either probe is synchronized, so the per-layer `cudaEventSynchronize(probe_done_)` now
waits on work that is already in flight and does not serialize the two ranks' launches.

**Re-baselined golden.** The canonical three-token public-Engine route changed from
`4818 84666 96991` to `4818 84666 5396`. Turning the FP16 HC fused route off restores the old
token, so the arithmetic cause is the HC down/up reduction association, not the router merge or
the routed-decode LUTs. This is the R56 record: (i) the old and new three-token sequences above,
(ii) the reference-side greedy sequence with mean NLL `8.17897121` below, and (iii) the stated
arithmetic cause. The eight-token free-running sequences on the same prompt are:

| Build | Greedy sequence |
|---|---|
| prior (M4/M5 bit-exact HC) | `4818 84666 96991 22024 55993 1051 94135 55993` |
| R55 HC profile | `4818 84666 5396 136059 96578 50547 29160 233261` |

The reference greedy sequence on the same eight-token prompt is
`144389 114118 6361 237099 63771 94918 89275 80816` with mean reference NLL `8.17897121`. There
are no above-bound token mismatches: all eight reference margins are below `0.8`
(`0.0411-0.4203`), so every divergence is a boundary event. The teacher-forced engine NLL of the
reference tokens is `9.70574755 5.78262217 8.30359973 8.56040057 9.37088178 9.47056456
9.16131647 8.76614705` (mean `8.64015999`); the maximum per-step difference from the reference is
`1.02499057`. The teacher-forced NLL of the eight reference tokens rounds to the same value with the
HC fused route enabled and disabled, so that sample does not resolve a NLL movement; the `1.02499`
value is the current router/prefetch profile already present at HEAD and marginally exceeds the
historical `1.0` smoke bound (the §13.1 M4 build measured `0.93574`). `test_reference_parity.py`
reports short/long/budget PLE-row and QSA-block parity `OK`, full token parity `OK`, and the NLL
line `full nll max difference 1.02499057 bound 1`.

**R57 real-text NLL differential.** Two 320-token corpora are encoded from this document with the
artifact's own `resource/text/tokenizer.json` BPE by `tools/bench/flash_next_text_corpus.py`
(corpus A: `--start-char 1129 --chars 4000 --tokens 320`, the §1 text; corpus B:
`--start-char 27423 --chars 4000 --tokens 320`, the §6 text). `tools/bench/flash_next_text_nll.cpp`
teacher-forces all 319 within-corpus positions in one 48-layer TP2 FP16 prefill, with
`expert_cache_mib=14000`, greedy, eager, one warm prefill, and `allow_prefix_reuse=false`. The two
builds differ only in the `hc_mix`/`hc_final_mix` FP16 fused condition: "new" is the current HEAD
profile and "old" is the BF16-only fused condition, which is also the switch that restores the
`4818 84666 96991` golden. Two independent runs per build and corpus:

| Corpus | New mean NLL | Old mean NLL | ΔNLL (new − old, run means) |
|---|---|---|---|
| A (§1) | `13.8013721441`, `13.8012846936` | `13.8014279599`, `13.8007866598` | `+2.2e-4` |
| B (§6) | `13.3907188555`, `13.3907801998` | `13.3906113347`, `13.3908401637` | `+2.4e-5` |

The run-to-run spread is at most `6.4e-4` nat, so both differences sit at the measurement noise
floor and at least 40 times below the R57 `0.01`-nat neutral bound. Ruling: the HC
reduction-association change is neutral on real text; the new profile is accepted and
`4818 84666 5396` remained the golden until the quality fixes below.

**Re-baselined golden after the PLE/GDN quality fixes (R56).** The canonical three-token public-Engine
route changed from `4818 84666 5396` to `504 359 81486` on the same eight-token prompt
`1024 7 98140 33 4097 512 100 2048`. The independent FP64 oracle samples `504 359 128` greedily on
that prompt; the first two tokens match the production route, and the third is an oracle-margin
disagreement (margin `1.5897`) with the old production route, so `81486` is a boundary token rather
than the oracle argmax. The canonical
golden is re-baselined to the oracle sequence `504 359 128`, and
`tests/targets/qwen3_8_flash_next/test_engine_route.cpp` asserts that oracle baseline. Oracle mean
teacher-forced NLL is `15.2346267900` and oracle NLL of its own first greedy token is
`1.4432362860`. On the capital5 prompt the 48-layer TP2 engine now samples
first token `11751` (` Paris`) with mean NLL `3.7311021849`, against the FP64 oracle's `11751` and
`3.7321504757`. This is the R56 record: (i) the old and new three-token sequences above, (ii) the
reference greedy and NLL on the same sample, and (iii) the arithmetic causes: the PLE nibble-to-value
codebook is the NF4 NormalFloat table rather than the NVFP4 E2M1 table, and the GDN output norm gate
is `sigmoid(z)` rather than `silu(z)` as required by `output_gate_type=sigmoid`; removing the latter
also removes the layer-0 GDN mixer's `2.4-2.7x` gain (layer-0 mixer cosine against the oracle rises
from `0.845` to `1.000`).

**512-token 0-miss measurement.** Two-rank, 512-token prompt, `expert_cache_mib=14000`, 192 warm
decode tokens, greedy, eager. The 0-miss decode token measured `24.45 ms` and `24.58 ms` in two
runs (mean `24.52 ms`, `40.8 tok/s`); `ple_await` was zero in both. The per-phase device spans
(two-rank sum) for the `24.45 ms` token are: routed `7.51`, gdn_proj `7.64`, moe_hc `3.87`,
head_linear `3.71`, moe_reduce `3.70`, mixer `4.08`, qsa_attn `2.96`, attn_hc `2.83`, qsa_proj
`2.53`, moe_shared `2.49`, route `2.08`, gdn_recurrent `1.20`, layer_end `1.05`, gdn_conv
`0.93`, qsa_prep `0.54`; the remaining `ple_*`, `stem`, `head_mix`, `head_gather` and `argmax`
sum below `1.1`. The `20 ms` target is not met. The remaining gap is outside the router/HC/routed
scope: `gdn_proj`, `head_linear`, `mixer`, `moe_reduce` and the QSA pair together contribute
about `25 ms` of the two-rank span, and routed is now limited by the selected local-expert count
rather than by decode instruction count.

**59K comparison (same prompt, cache and warmup).** Prompt 59392 text tokens, `expert_cache_mib=14000`,
24 warm decode tokens, greedy, eager. Prefill is unchanged: `356.78 s` before and `356.77 s` after
(`166.5 tok/s`). The decode table reports the miss count together with the wall and the three
changed phases so that only like-for-like rows are read as a comparison. The prior run's PLE
prefetch I/O was cold (`ple_await` 7-13 ms); the R55 run's PLE rows were already staged
(`ple_await` 0). The non-PLE wall column subtracts `ple_await` and is the fair wall comparison.

| Token | Misses (old/new) | Wall old (ms) | Wall new (ms) | Non-PLE old | Non-PLE new | Routed old/new | HC old/new | Route old/new |
|---|---|---|---|---|---|---|---|---|
| 0 | 5 / 5 | 50.31 | 34.26 | 37.53 | 34.26 | 28.60 / 16.67 | 12.49 / 6.71 | 2.43 / 2.11 |
| 1 | 15 / 15 | 68.61 | 52.48 | 55.90 | 52.48 | 55.59 / 42.51 | 12.20 / 6.67 | 2.46 / 2.10 |
| 2 | 21 / 22 | 75.89 | 58.74 | 68.89 | 58.74 | 65.61 / 53.14 | 12.20 / 6.69 | 2.44 / 2.12 |
| 3 | 14 / 15 | 74.90 | 54.56 | 66.04 | 54.56 | 62.53 / 45.23 | 12.25 / 6.70 | 2.44 / 2.11 |
| 4 | 20 / 20 | 85.22 | 63.68 | 77.00 | 63.68 | 77.39 / 58.22 | 12.22 / 6.67 | 2.45 / 2.14 |
| 5 | 15 / 15 | 76.69 | 47.56 | 69.57 | 47.56 | 74.52 / 37.01 | 12.22 / 6.68 | 2.43 / 2.09 |

The HC and route phases are independent of the miss set and improve by the same amounts at both
contexts. The routed span is miss-dominated at 59K; equal miss counts do not imply equal miss bytes
or the same expert set, so the routed column is reported, not claimed as a pure kernel comparison.
The isolated slot-bank kernel measurement above is the kernel-level evidence.

### 13.3 P1 INT8-G64 capacity and quality acceptance

The P1 target is the INT8-G64 QSA KV contract plus an honest measurement of what it buys. It is
**not** a 59K zero-miss acceptance: that target is infeasible with 4-bit experts on 32 GB. Measured
with 2 × Tesla V100-SXM2 32 GB, `sm_70`, CUDA 12.8, TP2, artifact
`/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer`; INT8 raw evidence is under
`profiles/bench/p1-int8-kv/` and the BF16 59K comparison is
`profiles/bench/kv-host-tier-m2-5b/bench-host-59000-22500.json`. The driver is
`build/tests/ninfer_flash_next_engine_bench` through
the public Engine; a representative 59K run is

```bash
NINFER_FLASH_NEXT_ARTIFACT=/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer \
build/tests/ninfer_flash_next_engine_bench --bench --cases 59000 --decode-tokens 32 --reps 1 \
  --warmup 1 --max-context 262144 --kv-cache int8 --kv-resident-tokens 36864 \
  --expert-cache-mib 23700 \
  --expert-cache-profile profiles/bench/p1-int8-kv/expert-profile-flash-next-int8-59k.txt
```

The BF16 comparison is the same command with `--kv-cache bf16 --expert-cache-mib 22500`, and the
full-device INT8 probe uses `--kv-resident-tokens 0 --expert-cache-mib 22000`. The bench default
`--kv-cache int8` must be overridden for every BF16/FP16 reference or MTP measurement.
`tests/targets/qwen3_8_flash_next/test_reference_parity.py` therefore passes `--kv-cache bf16` to
its Engine probe so its BF16 reference semantics are unchanged.

**Expert-cache probes.** INT8 host tier with `--kv-resident-tokens 36864`:

| Request | Result | Pairs | Note |
|---|---:|---:|---|
| 23,700 MiB | admitted | 8,988 | highest admitted probe |
| 23,800 MiB | rejected | — | 24,956,108,800 B requested vs 26,026,704,896 B available, 1 GiB reserve |

These are discrete probe points, not a mathematical ceiling. The full-device INT8 path is not the
acceptance path: its highest admitted probe is 22,000 MiB (8,343 pairs) because it keeps all 4097
page groups on device, about 1.4 GB more device KV than the host tier.

**59K routing and hit.** The merged 59K profile's routing union is 8,747 pairs on rank 0 and 9,046
on rank 1. Absolute zero-miss therefore needs at least 9,046 pairs; the highest admitted cache
probe (8,988 pairs) is 58 pairs short on rank 1, and the true shortfall is at least ~24 pairs even
before the remaining probe headroom. This is an expert-cache capacity limit, not a profile bug.
With cache 23,700 and the merged profile, the 59K case (58968 prompt tokens, 32 requested, 31
committed decode tokens) measures:

| Profile | Cache | Hit rate | Misses | Decode tok/s | TTFT (s) | Device pages | Host pages | `kv_payload_bytes` | `kv_host_bytes` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| INT8-G64 | 23,700 | 0.99964 | 105 | 40.61 | 361.6 | 576 / 4097 | 3,521 | 435,474,644 | 1,661,349,888 |
| BF16/FP16 | 22,500 | 0.9937 | 1,850 | 44.37 | 359.2 | 576 / 4097 | 3,521 | 655,061,204 | 3,222,011,904 |

The BF16 row is `profiles/bench/kv-host-tier-m2-5b/bench-host-59000-22500.json`. That 2026-12-03
capture predates the bench's dynamic `kv_cache` field: its `engine.kv_cache` reads the old fixed
`"int8"` and `expert_cache_mib` reads `0`. Its BF16 identity is established by the measured
`kv_payload_bytes ≈ 655M`, `kv_host_bytes ≈ 3.22G` (about twice the INT8 value) and the 8,533-pair
cache, not by that stale field. The INT8 evidence
`profiles/bench/p1-int8-kv/int8-59k-max.json` has the same hardcoded `engine.expert_cache_mib = 0`;
its real cache is `startup_memory.expert_cache_bytes = 24,850,228,560` (8,988 pairs). The BF16 and
INT8 rows are cross-build captures at different cache sizes (22,500 vs 23,700 MiB), so the decode
comparison is indicative only, not a strict A/B.

INT8 decode is about 8.5% slower than BF16 at 59K (INT8 QSA dequant plus host-tier synchronization),
while the host pinned KV bytes roughly halve and the INT8 contract is met. The INT8 host tier
allocates successfully at `--max-context 262144` (full INT8 KV plus host tier); no full-length
262,144-token prefill was run.

**Quality evidence.** The independent INT8 QSA K/V oracle is exact (Task 1,
`qsa_test` plus the INT8 reduction-order test). On the synthetic prompt the 59K 32-token greedy
sequence and the 8-token probe target tokens agree between BF16 and INT8; the free-running probe
argmax is a boundary event on a flat distribution, so the probe is retained as a weak signal only.
Probe mean NLL is INT8 `0.578` versus BF16 `0.919`; this is not a corpus-level quality result and
must not be read as an INT8 quality improvement.

**Limits.** INT8 decode is ~8.5% slower at 59K; 59K zero-miss is 58 pairs short at the highest
admitted cache probe (true shortfall at least ~24 pairs; the cache figure is a probe, not a
mathematical maximum); the 262,144-token allocation is verified but no full-length prefill is
measured; and INT8
still rejects `--spec` (MTP/DFlash) and prefix caching at construction. Raising the 59K decode rate
is the P2/P3 route (QSA and prefill kernel port), not a P1 result.
