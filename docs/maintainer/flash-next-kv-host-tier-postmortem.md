# Flash-Next KV host tier / INT8：结果、教训与开发中止

日期：2026-12-04
分支：`feat/qwen3-8-flash-next`
最终 HEAD：`a39b68e1`（本地提交；本文件随同一分支提交）
硬件：2×Tesla V100-SXM2-32GB，`sm_70`，CUDA 12.8，TP2，单请求
Artifact：`/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer`

## 1. 决定

**本分支的 Flash-Next KV host-tier / INT8 开发到此停止。** 不再以 59K 62–64 tok/s 或
request-wide 0 expert miss 为验收目标。生产建议使用 Strata（UD-Q4_K_XL / IQ2_XS）；本仓库保留为
参考实现、正确性证据与（可选）上游贡献。

停止原因（一句话）：在 2×32GB 上，4-bit NVFP4 专家的 59K 工作集超过可用显存，request-wide
0 miss 不可行；59K decode 受 V100 手写 kernel 限制（不是 KV/paging），要越过 Strata 需要 2–3 个月
的 QSA/prefill/MoE kernel 移植，投入产出不成比例。

## 2. 做了什么

- **M2（host-tier KV）**：`PagedKVHostTier` + QSA per-layer `QsaPageCache`（device slots + pinned
  host slab + token page table + LRU/pin），QSA token/index 页表拆分，logical/resident 容量解耦，
  host↔device 逐字 spill/restore，partial tail 常驻，同 stream 排序。
- **P1（INT8-G64 QSA KV）**：K/V I8 + FP16 scale（group 64），K 从 FP32 norm+RoPE、V 从 FP32
  projection 直接量化；无 Hadamard；独立精确 oracle；BF16/FP16 默认路径逐字节不变；INT8 +
  spec/prefix 在 M4 前构造期拒绝；4-plane host tier；TP-aware 容量曲线。
- **验证**：59K/262144 token 数组、QSA selection/index/layer dump 逐字对拍；forced-spill
  memcmp；INT8 op oracle；59K/262144 实测；文档与回归脚本（`--kv-cache bf16`）。

## 3. 实测结果（最终）

| 项 | 结果 |
|---|---|
| 59K no-spec decode（BF16 host tier，cache 22500） | 44.37 tok/s，hit 0.9937，TTFT 359.2 s |
| 59K no-spec decode（INT8 host tier，cache 23700 + INT8 59K profile） | 40.61 tok/s，hit 0.99964（105 misses），TTFT 361.6 s |
| 短上下文 512（host tier，cache 22500） | 56.98 tok/s；README 旧配置 BF16 70.7 |
| MTP-3 短上下文（min_p=0.8，0 miss） | 111–113 tok/s（README 最终记录） |
| MTP-3 59K | 15.8–23.9 tok/s（verify 成本高，不占优） |
| prefill 59K | 150–166 tok/s；TTFT 355–389 s |
| prefill/TTFT 262144 | ~2582 s（BF16 host tier） |
| INT8 host-tier 最大可加载 expert cache | 23,700 MiB / 8,988 pairs（23,800 拒绝） |
| INT8 full-device 最大 cache | 22,000 MiB / 8,343 pairs（更占设备 KV，非验收路径） |
| 59K 路由并集 | rank0 8,747 / rank1 9,046 pairs → request-wide 0 miss 差 58（至少 ~24） |
| host pinned | INT8 1.66 GB vs BF16 3.22 GB |
| decode 长上下文归因 | qsa_attn 4.13 ms/token、MoE 3.4–3.9、GDN ~5、HC/head ~4；HBM 下界 ~5.7 ms/token |

对照：Strata UD-Q4_K_XL 参考文献 57–69 tok/s，生产 IQ2_XS ~110 MTP；引擎成熟、prefill/vision/
prefix/serving 完整。NInfer 仅在短上下文 MTP 与 Strata 同档，59K 与 TTFT 明显落后。

## 4. 未达成的根因

1. **59K request-wide 0 miss 不可行（硬容量）**：4-bit NVFP4 专家 2.764 MB/pair；59K 并集
   9,046 pairs ≈25.0 GB；32GB 在非专家权重/workspace/KV/1GiB reserve 后最大 8,988 pairs。
   这不受 KV dtype/分页影响；只有 2-bit 专家、更多显存或更小模型能改变。
2. **59K 62–64 tok/s 不是 KV 问题**：paging 税 ~1 tok/s（44.37 vs 45.48 不分页）；decode 约
   22 ms/token，而权重字节下界 ~5.7 ms/token（~160 tok/s），MBU ~26%。瓶颈是 `qsa_attn` 的串行
   value 归约、MoE GEMV、GDN/HC 的 launch/occupancy；即使消掉全部长上下文 QSA 成本也只回到
   ~57 tok/s，62–64 还需 base kernel 提升。
3. **P1 的 INT8 前提错误**：P0/P1 把 INT8 的节省按 BF16/FP16 **全 device KV（~3.2GB）** 计算，
   得出 cache 24–25k、0 miss 可行；但 M2 host tier 已把 device KV 压到 ~0.58GB，INT8 host tier
   只再省 ~0.2–0.3GB（22,500→23,700），不足以覆盖 9,046。该错误由 Task 2 独立复核发现；
   P1 因此改为“INT8 契约 + 诚实测量”。INT8 decode 实测还慢 ~8.5%（跨 build/不同 cache，
   indicative）。
4. **验收口径错误**：62–64/0-miss 是短上下文（512）测量，被外推到 59K；request-wide 与
   decode-only 0 miss 未区分（decode-only 已约 0，105 次 miss 主要在 prefill）。
5. **MTP 不是 59K 杠杆**：59K verify 随上下文线性变贵，MTP-3 实测低于 no-spec；短上下文 MTP
   依赖 min_p=0.8 + 0-miss profile + 优化 draft head，不能外推到 59K。

## 5. 教训

- **验收必须定义在目标 workload 上**：短上下文数字不能外推到 59K；`max-context` 是容量，不是
  占用。
- **先建正确内存模型**：host tier 的 device KV 与 full-device KV 是两个基线；INT8 的收益必须
  相对真实基线计算。
- **先定位 roofline/bottleneck，再选优化**：paging 已证明 ~1 tok/s；kernel MBU 才是主因。
- **独立复核有价值**：P1 的错误前提由独立 review 抓到；没有它会把不可行目标继续做下去。
- **质量未证明就不算优势**：NVFP4 vs UD-Q4_K_XL 没有真实语料 NLL/质量对比；8-token probe 和
  合成 token 一致只能算 smoke。
- **ROI 与沉没成本**：已投入不构成继续理由；Strata 已成熟且更快，自研只有在质量差异化 +
  明确性能硬门时才合理。
- **文档/口径要同步**：bench 默认从“忽略 int8”变成“真正 int8”会改变 BF16/MTP 复现；必须显式
  `--kv-cache bf16`。旧目标（24000/0-miss）已标 superseded。

## 6. 如果重启（条件）

1. **先做 1–2 周质量门**：真实语料上 NVFP4 vs Strata UD-Q4_K_XL 的 NLL/质量/任务准确率，定义
   material advantage 阈值。无优势则继续停止。
2. **有优势才做 P2/P3（2–3 个月）**：把上游 Qwen4Exp 的 QSA/prefill/MoE 算法移植到 V100
   （FP16/INT8，无 FP8/TMA/WGMMA），硬门：
   - 59K no-spec ≥ Strata 的 57–69；
   - prefill/TTFT 在 Strata 的 2× 以内；
   - decode-only 0 miss / hit ≥99.9%；request-wide 0 miss 不再作为目标；
   - 262144 分配/质量 gate；达不到就停。
3. 不建议重启 KV/paging/INT8 的性能调优。

## 7. 不要重做

- 用 request-wide 0 miss 作为 59K 验收（4-bit/32GB 不可行）。
- 用 full-device BF16 KV 作为 INT8 节省的基线。
- 把 paging/INT8 当 decode 性能杠杆（~1 tok/s）。
- 在 59K 用 MTP 作为提速手段（verify 更贵）。
- split-K / load-before-compute（已在早期测量为负，已回退）。
- 未做真实质量对比就宣称 NVFP4 优于 UD-Q4_K_XL。

## 8. 证据与代码状态

- 本地提交：M2 `5a198008..8133f860`；P1 `4648d398..a39b68e1`（随本分支推送）。
- 实测 JSON：`profiles/bench/kv-host-tier-m2-5b/`（M2）与 `profiles/bench/p1-int8-kv/`（P1）。
- 账本/报告（gitignored）：`.superpowers/sdd/kv-host-tier-m2-tasks/`、
  `.superpowers/sdd/p1-int8-kv-tasks/`。
- 代码状态：BF16/FP16 默认路径保持不变；INT8 通过 `--kv-cache int8` 显式启用；INT8 与
  spec/prefix 在 M4 前构造期拒绝；无活跃开发。
