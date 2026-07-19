# DSpark × DeepSeek-V4 捆绑 checkpoint：CUDA graph capture / replay 分析

> 基于 commit `6cc9352dfe` ([Spec] Add DSpark: confidence-scheduled speculative decoding, #30261)。
> 场景固定为：target = DeepSeek-V4，draft = 同一 checkpoint 捆绑的 DSpark 头，
> config 以 [deepseek-ai/DeepSeek-V4-Flash-DSpark](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark/blob/main/config.json) 为例。

## 1. config.json 关键字段 → 运行时含义

| config 字段 | 值 | 运行时含义 |
|---|---|---|
| `architectures` | `DeepseekV4ForCausalLM` | `draft_is_deepseek_v4() = True`，draft 走 DSV4 自起草路径，draft 模型类重映射为 `DeepseekV4ForCausalLMDSpark`（`deepseek_v4_dspark.py`） |
| `dspark_block_size` | 5 | γ = 5：draft 每轮一次 forward 提出 5 个 token；`speculative_num_draft_tokens` 被强制设为 γ+1 = **6**（verify 窗口 = 1 个锚点 + 5 个 draft token） |
| `dspark_target_layer_ids` | `[40, 41, 42]` | target（共 43 层）forward 时捕获最后三层的 hidden states，作为 draft 的上下文特征（`num_stages = 3`） |
| `dspark_markov_rank` | 256 | Markov head 秩；`require_markov()` 通过（必须 > 0） |
| `dspark_noise_token_id` | 128799 | draft block 中未知位置的占位（mask/noise）token |
| `sliding_window` | 128 | draft 侧 SWA 窗口（`SWA_WINDOW`），block 元数据构建要覆盖窗口内 token |
| `num_hidden_layers` | 43 | target 层数；校验捕获层 id 合法 |
| （存在任一 `dspark_*` 键） | — | `checkpoint_bundles_dspark_draft() = True`：`--speculative-draft-model-path` 缺省时自动指向 `--model-path`（同一 checkpoint） |

由此确定的两个关键派生量：

- **target worker**：`num_tokens_per_bs = 6`（verify 窗口），ragged verify 的 token 桶 = `{6 × bs, bs ∈ capture_bs}`；
- **draft worker**：`num_tokens_per_bs = num_draft_tokens − 1 = 5 = γ`（`spec_info.py` 中 DSpark draft 的特判），draft 图按 **bs** 索引，每请求 5 个 token。

本场景下**不生效**的两个新增分支：`_forward_is_dp_local()` 返回 False（它只豁免"draft 不是 DSV4"的 dense draft）；`input_embeds` 静态 buffer 填充被跳过（`DeepseekV4ForCausalLMDSpark` 自带 `forward_embed`，capture 时的 `not hasattr(model, "forward_embed")` 条件不满足）。

## 2. 启动期：参数解析与接线

1. `_handle_dspark`（`speculative_hook.py`）：校验 CUDA/pp_size==1；发现捆绑 checkpoint 后把 draft 路径默认成 target 路径；从 config 读 γ=5，强制 `speculative_num_draft_tokens=6`；
2. `ModelRunner.__init__`（`model_runner.py`，本 commit 修改）：走 `is_dflash_family()` 分支解析 draft config → `parse_dspark_draft_config` 校验 `markov_rank=256 > 0`，并用 config 里的 `dspark_target_layer_ids=[40,41,42]` **覆盖** DFlash 默认选层；
3. 模型加载后：`model.set_dspark_layers_to_capture([40,41,42])`（`deepseek_v4.py` 新增接口）→ `DeepseekV4Model.dspark_layers_to_capture` 就位，`capture_aux_hidden_states=True`；
4. 两个 worker 各自构建 `DecodeCudaGraphRunner` 并进入 capture。

## 3. capture 阶段（服务启动时录图）

### 3.1 target worker：按 token 桶录 TARGET_VERIFY 图

前提：`SGLANG_RAGGED_VERIFY_MODE=compact` 且算法为 DSPARK → `ragged_verify_mode=True`。
graph key 的语义从 **bs** 变为 **token 数**：一张 N-token 图配 `slots = min(N, max_bs)` 个请求槽位，可回放任意"总 verify token ≤ N 且请求数 ≤ slots"的 ragged batch。

```text
DecodeCudaGraphRunner.__init__                       [修改] decode_cuda_graph_runner.py
├─ ragged_verify_compact_graphs_enabled()            [新增] DSPARK + compact 才启用
├─ _build_ragged_verify_token_buckets()              [新增] 桶 = {6×bs}，如 {6,12,24,48,…}
└─ for 桶 in capture_num_tokens:
   capture_one_batch_size(size=桶)                    [修改]
   ├─ _ragged_capture_slots(桶)                       [新增] slots = min(桶, max_bs)
   ├─ capture_prepare(bs=slots, num_tokens=桶)        [修改] bs 与 token 数解耦
   ├─ _capture_ragged_verify_layout(桶)               [新增] 合成 verify_lens（每请求∈[1,6]）
   │  └─ build_capture_verify_lens / RaggedVerifyLayout   ragged_verify.py（新文件）
   ├─ DFlashVerifyInput(draft_token_num=6,
   │                    ragged_verify_layout=…)       [修改] spec_info 携带布局
   ├─ torch.cuda.graph 录制（warmup + forward）
   │  ├─ init_forward_metadata_target_verify(ragged)  [修改] deepseek_v4_backend.py
   │  │    → DSV4RawVerifyMetadata(+verify_lens,
   │  │       extend_start_loc, total_verify_tokens)
   │  ├─ make_forward_metadata_from_raw_verify()      [修改] 图内按 ragged 长度因果展开
   │  │  └─ ExpandPrefillCausally 等 JIT kernel       [新增] device 侧、无 D2H 同步
   │  └─ DeepseekV4Model.forward()                    [修改] deepseek_v4.py
   │       逐层捕获 layer 40/41/42 → 3 份 aux hidden
   └─ _make_graph_key(size=桶)                        [修改] key = token 数（原为 bs）
```

### 3.2 draft worker：按 bs 录 block-draft 图

draft 也是 DSV4 → attention backend 固定为 `"dsv4"`，`is_dspark_draft=True`。
draft 图仍按 bs 索引（`ragged_verify_mode` 排除 draft worker），每请求 5 token。

```text
capture_one_batch_size(size=bs)                       同一 runner，draft 实例
└─ torch.cuda.graph 录制
   └─ init_forward_metadata_out_graph
      → _GraphBucket.TARGET_VERIFY 且 is_dspark_draft 分支
      └─ init_forward_metadata_dspark_draft_block(block=5)   [新增] deepseek_v4_backend.py
         └─ get_dspark_swa_page_indices()             [新增] SWA(128) 窗口须含
            ├─ ComputeDsparkWindowGather              [新增] block 内前 k−1 个在写 token
            └─ BuildDsparkSwaPageIndices              [新增] （位置在 out_cache_loc，
                                                            尚未进 req_to_token 页表）
```

## 4. replay 阶段（运行期一轮 decode round）

```text
① draft forward（bs-keyed 图回放）
   DSparkWorkerV2 → DeepseekV4ForCausalLMDSpark
   输入：上一轮 target 的 aux hidden（layer 40/41/42）+ 注入的 KV
        （TargetHiddenKvInjector），未知位置填 noise token 128799
   输出：一次 forward 提出 5 token/请求；Markov head（rank 256）逐步修正 logits

② planner 决定 verify 长度
   DSparkVerifyPlanner + BlockAcceptEstimator（置信度）
   → 每请求 verify_lens[i] ∈ [1, 6] → RaggedVerifyLayout
   → 总 token 数经 round_up_grid 上取整到最小可容桶

③ target verify（token-keyed 图回放）
   can_run_graph                                      [修改]
   ├─ resolve_ragged_verify_layout(batch)             [新增] 从 spec_info 取布局
   └─ _can_run_ragged_verify_graph                    [新增] token ≤ 桶 且 bs ≤ slots
   execute                                            [修改]
   ├─ load_batch                                      [修改]
   │  ├─ _ragged_graph_num_tokens → round_up_grid     [新增] 选桶
   │  ├─ buffer_registry.fill_from(pad 到桶)          [修改]
   │  ├─ init_forward_metadata_out_graph              [修改] host 侧（图外）元数据
   │  │  ├─ _resolve_verify_layout                    [新增] 校验并 pad 布局
   │  │  ├─ _target_verify_graph_key                  [新增] graph key ← token 数
   │  │  └─ init_forward_metadata_target_verify(ragged)  [修改] extend_seq_lens=verify_lens
   │  └─ _make_graph_key(桶)                          [修改] 与 capture 同 key
   ├─ read_done_post_replay 判定                      [新增] breakable 图 WAR event 后置
   └─ backend.replay(ShapeKey)
      ├─ make_forward_metadata_from_raw_verify        [修改] 图内按 verify_lens 重建
      └─ DeepseekV4Model.forward                      [修改] 同时产出下一轮 aux hidden

④ 接受/拒绝 → commit token → aux hidden + KV 注入 draft，回到 ①
```

## 5. 调用关系图（mermaid）

```mermaid
flowchart TB
  classDef added fill:#e8f5ee,stroke:#0e7a55,color:#0b3d2c
  classDef modified fill:#fbf0e0,stroke:#b45309,color:#5c2d05
  classDef plain fill:#f2f2ef,stroke:#9a9a94,color:#33332f

  subgraph CAP["capture（启动期）target worker · 每个 token 桶一张图"]
    A0["DecodeCudaGraphRunner.__init__"]:::modified
    A1["_build_ragged_verify_token_buckets<br/>桶 = {6×bs}"]:::added
    A2["capture_one_batch_size(size=桶)"]:::modified
    A3["_ragged_capture_slots<br/>slots = min(桶, max_bs)"]:::added
    A4["_capture_ragged_verify_layout<br/>合成 verify_lens"]:::added
    A5["init_forward_metadata_target_verify<br/>raw 元数据 + verify_lens"]:::modified
    A6["make_forward_metadata_from_raw_verify<br/>ExpandPrefillCausally 等 kernel"]:::modified
    A7["DeepseekV4Model.forward<br/>捕获 layer 40/41/42"]:::modified
    A8["_make_graph_key(size=桶)"]:::modified
    A0 --> A1 --> A2
    A2 --> A3 --> A4 --> A5 --> A6 --> A7 --> A8
  end

  subgraph CAPD["capture（启动期）draft worker · 按 bs 一张图"]
    D1["init_forward_metadata_dspark_draft_block<br/>block = 5"]:::added
    D2["get_dspark_swa_page_indices<br/>窗口含 block 内新 token"]:::added
    D1 --> D2
  end

  GS[("graph store<br/>ShapeKey: target=token桶 / draft=bs")]:::plain
  A8 --> GS
  D2 --> GS

  subgraph REP["replay（运行期）每轮 target verify"]
    R0["DSparkWorkerV2<br/>planner → RaggedVerifyLayout"]:::plain
    R1["can_run_graph<br/>_can_run_ragged_verify_graph"]:::modified
    R2["load_batch<br/>round_up_grid 选桶"]:::modified
    R3["init_forward_metadata_out_graph<br/>_resolve_verify_layout / graph_key"]:::modified
    R4["backend.replay(ShapeKey)"]:::plain
    R5["图内: make_forward_metadata_from_raw_verify<br/>DeepseekV4Model.forward → aux hidden"]:::modified
    R0 --> R1 --> R2 --> R3 --> R4 --> R5
  end

  GS -.取图.-> R4
  R5 -.aux hidden + KV 注入 draft.-> R0
```

图例：绿色 = 本 commit 新增函数；橙色 = 本 commit 修改函数；灰色 = 原有流程。

## 6. ragged verify 全景

前几节聚焦四个核心文件；这一节把 ragged verify 机制涉及的**全部**文件收进来，按"模式语义 → 数据结构 → 数据流 → backend 能力 → 配置项"展开。

### 6.1 三种模式（`SGLANG_RAGGED_VERIFY_MODE`）

| 模式 | verify_lens 调度 | verify forward | CUDA graph | 依赖 |
|---|---|---|---|---|
| `static`（默认） | 无。不构建 confidence head（`build_confidence_head` 返回 None），planner 恒返回 None 布局 | 等长，每请求整窗 6 token | 按 **bs** 索引（原有行为） | 无 |
| `cap-accept` | 有。confidence head + budget planner 产出每请求预算 | **仍等长整窗**（`run_non_compact`），预算只在 **accept 阶段封顶**接受长度，并进请求级指标 | 按 **bs** 索引 | confidence head 权重；`SGLANG_PREP_IN_CUDA_GRAPH=1` |
| `compact` | 有。同上，且 `verify_lens` 真正**裁剪 forward 的 token 数** | ragged（`run_compact` / `_run_ragged`），总 token = Σverify_lens | 按 **token 桶**索引（本文主线） | 同上；再加 backend `supports_ragged_verify_graph` |

要点：

- 非 static 模式要求 draft checkpoint **自带训练过的 confidence head**（`enable_confidence_head` + 权重），否则启动即报错；
- 非 static 模式强制 `SGLANG_PREP_IN_CUDA_GRAPH=1`——否则每 step 的 `verify_lens_cpu` host 读会落在关键路径上；
- compact 下若 SPS 成本表未初始化（flat），退化为 **verify-all**：仍走 token 桶图，但布局是缓存的 uniform 布局（等长），调度收益为零，启动时会告警提示传 `--speculative-dspark-sps-table-path`；
- KV 分配始终按**整窗**进行：`alloc_verify_window` 给每请求分配全部 6 个 cache slot，ragged 只裁 forward 的 query token，不裁 KV 窗口。

### 6.2 数据结构与工具（`ragged_verify.py`，新文件，304 行）

`RaggedVerifyLayout`（frozen msgspec struct）是贯穿全链路的载体，挂在 `DFlashVerifyInput.ragged_verify_layout` 上随 batch 流动：

| 字段/方法 | 作用 |
|---|---|
| `verify_lens`（device int32） | 每请求 verify token 数，∈ [1, 6]（锚点必验，`__post_init__` 校验 ≥1 且 Σ=total） |
| `graph_num_tokens` | 经 `round_up_grid` 上取整后的 token 桶，即 graph key |
| `extend_start_loc` / `qo_indptr_device` | 每请求在扁平 token 序列中的起点 / 前缀和（由 `BuildQoIndptr` kernel 装配） |
| `from_verify_lens(grid=…)` | host 侧构造：算 total、选桶、装配 indptr |
| `from_verify_lens_device` | device 侧构造（compact 的 host-free 路径） |
| `padded_to_bucket(padded_bs)` | pad 到图槽位数（`PaddedToBucket` Triton kernel，无效槽 verify_len=0 但布局总和补齐到桶） |
| `build_capture_verify_lens` | capture 专用：把桶 token 数尽量均匀摊进槽位（`base+1`×rem + `base`×其余） |
| `build_ragged_target_verify_geometry` | 给通用 backend 的几何转换：产出 `cu_seqlens_q/k`、`cache_seqlens`（FA3 / TRTLLM MHA 直接消费） |
| `compute_target_verify_graph_key` | 统一的 graph key 计算：非 ragged 返回 `(bs, bs×6)`，ragged 返回 `(桶, 桶)` |
| `compute_uniform/ragged_extend_lengths` | DSV4 backend 元数据的等长/ragged 长度计算 |

配套 kernel 文件 `ragged_verify_kernels.py`（新，199 行）：`PaddedToBucket`、`BuildQoIndptr` 等 Triton 布局 kernel。注意：后续 commit `216b750c8f`（#31582）已把它并入 `sglang.kernels.ops`。

### 6.3 planner → executor 数据流（B 组）

```mermaid
flowchart TB
  classDef added fill:#e8f5ee,stroke:#0e7a55,color:#0b3d2c
  classDef store fill:#f2f2ef,stroke:#9a9a94,color:#33332f

  CH["DSparkConfidenceHead (dspark.py)<br/>draft forward 时产出置信度<br/>STS 每位置温度校准"]:::added
  RELAY["confidence relay (overlap_utils.py FutureMap)<br/>overlap 调度下滞后 2 step 传递<br/>SGLANG_DSPARK_CONFIDENCE_RELAY_LAG_STEPS"]:::store
  BAE["dspark_block_accept_estimator.py<br/>置信度 → 接受长度估计"]:::added
  BP["HostConfidenceBudgetPlanner (dspark_planner.py)<br/>SPS 成本表 + 滞后置信度 → verify token 预算"]:::added
  SCHED["DSparkVerifyPlanner.schedule_layout<br/>预算 → 每请求 verify_lens<br/>(kernels/dspark_schedule.py)"]:::added
  GRID["verify_layout_grid / round_up_grid<br/>对齐已捕获 token 桶；<br/>ragged_layout_exceeds_captured_grid → 回退"]:::added
  LAYOUT["RaggedVerifyLayout<br/>挂到 DFlashVerifyInput.ragged_verify_layout"]:::store
  EXEC["TargetVerifyExecutor (dspark_verify.py)<br/>run_compact / run_non_compact / run_idle_participation"]:::added
  EPI["DsparkVerifyEpilogue<br/>accept 折进 capture_hook（图内）<br/>kernels/dspark_accept.py · dspark_verify_window.py"]:::added

  CH --> RELAY --> BP
  BAE --> BP
  BP --> SCHED --> GRID --> LAYOUT --> EXEC --> EPI
```

分环节说明：

1. **置信度产生**（`dspark.py::DSparkConfidenceHead`）：draft forward 时对每个 draft 位置输出置信度，STS 表（`--speculative-dspark-confidence-sts-path`，`dspark_sts_fit.py` 离线拟合）提供每位置 sigmoid 温度；
2. **置信度传递**（`overlap_utils.py`）：overlap 调度下置信度经 `FutureMap` 的 confidence relay 跨 step 传递，预算计算用的是**滞后 2 step** 的置信度（`SGLANG_DSPARK_CONFIDENCE_RELAY_LAG_STEPS`，默认 2）——避免在关键路径上同步等待当前 step；
3. **预算计算**（`HostConfidenceBudgetPlanner`）：SPS 成本表（`benchmark/dspark_sps_profiler.py` 离线 profile，`--speculative-dspark-sps-table-path` 加载）把置信度换算为全 batch 的 verify token 预算；
4. **长度调度**（`schedule_layout` + `kernels/dspark_schedule.py`）：预算摊到每请求得到 `verify_lens`，并经 `_budget_aligned_to_graph_tier` 对齐图层级；
5. **桶对齐与准入**：`verify_layout_grid` 取 runner 的 `capture_num_tokens` 做网格，`ragged_layout_exceeds_captured_grid`（请求数超槽位或 token 超最大桶）时放弃 ragged 回退；DP attention 下还有 **tier 协商**——`dp_global_verify_tier_num_tokens` 把各 rank 的桶 gather 成一致值（`dp-gathered` tier），非 DP 则为 `dynamic` tier，DP idle rank 用 `idle_ragged_layout` 参与集合通信；
6. **执行与接受**（`dspark_verify.py`）：`TargetVerifyExecutor.run_compact` 按布局跑 token 桶图；`DsparkVerifyEpilogue` 把 accept（`kernels/dspark_accept.py`、`dspark_verify_window.py`）折叠进 CUDA graph 的 `capture_hook`——接受判定本身也录进图内，`read_accept` 在图外只读结果。

### 6.4 attention backend 能力矩阵（C 组）

`supports_ragged_verify_graph` 定义在 `base_attn_backend.py`，默认 **False**；`DecodeCudaGraphRunner._can_run_ragged_verify_graph` 以它做准入的第一道闸门。

| backend | 支持 | 实现方式 |
|---|---|---|
| `deepseek_v4_backend.py` | ✅ | 本文主线：raw 元数据带 `verify_lens`/`extend_start_loc`，图内 `ExpandPrefillCausally` 展开 |
| `trtllm_mha_backend.py`（+189 行） | ✅ | `TRTLLMMHAMetadata.is_ragged_verify` 标记；fused 图内 kernel 跳过 ragged batch，改由 `_write_ragged_verify_graph_metadata` 每次回放前 eager 重建（`build_ragged_target_verify_geometry`） |
| `flashattention_backend.py`（+93 行） | ✅ | 直接以 `build_ragged_target_verify_geometry` 的 `cu_seqlens_q/k` 喂 FA3 varlen 路径 |
| `flashinfer_backend.py` | ❌ | 显式 `NotImplementedError`（提示关掉 `SGLANG_RAGGED_VERIFY_MODE`） |
| `deepseek_v4_backend_hip_radix.py` | ❌ | HIP 上显式 `NotImplementedError`（graph 与 eager 两处都拦截） |

### 6.5 环境变量与 CLI

| 配置项 | 默认 | 作用 |
|---|---|---|
| `SGLANG_RAGGED_VERIFY_MODE` | `static` | 三模式开关（typo 会在启动期 `read_ragged_verify_mode` 校验时立刻报错，而非 metrics 路径） |
| `SGLANG_PREP_IN_CUDA_GRAPH` | — | 非 static 模式强制为 1（captured-graph 元数据准备路径） |
| `SGLANG_DSPARK_CONFIDENCE_RELAY_LAG_STEPS` | 2 | 置信度 relay 滞后步数 |
| `SGLANG_TEST_RAGGED_VERIFY_FORCE_UNIFORM_CAPTURE` | false | 测试用：capture 退回均匀布局（槽位 = 桶/6） |
| `SGLANG_LOG_DECODE_GRAPH_KEY` | false | 每次回放打印 graph key（worker/键值/模式/槽位），排查选桶问题 |
| `--speculative-dspark-block-size` | 读 config | γ（本场景 config 给 5） |
| `--speculative-dspark-sps-table-path` | 未设 | SPS 成本表；缺省时 compact 退化 verify-all |
| `--speculative-dspark-confidence-sts-path` | 未设 | STS 每位置温度校准表 |

### 6.6 外围与测试（D/E，仅列出）

外围：`tokenizer_manager.py` 与 `metrics_reporter.py` 在 cap-accept 模式下记录请求级接受指标；`dspark_observability.py` 提供 ragged 相关观测字段；`server_args.py` 承载上述 CLI。
测试：`test_ragged_verify.py`（布局/选桶单测）、`test_ragged_verify_backend_capability.py`（能力矩阵）、`test_dspark_scheduler.py`（调度）、`test_dspark_kernel_parity.py`（kernel 与参考实现对拍）。

## 7. 四个文件的修改动机（本场景视角）

| 文件 | 在链路中的位置 | 为什么必须改 |
|---|---|---|
| `model_runner.py` | 启动期接线 | 解析捆绑 config，校验 markov_rank，把 `[40,41,42]` 接进 `set_dspark_layers_to_capture` |
| `deepseek_v4.py` | target forward | 逐层捕获 aux hidden（含 fused `hc_post` 特判、捕获时禁 TBO/CP）；同一模型类还被 draft 复用做基座 |
| `deepseek_v4_backend.py` | attention 元数据 | target 侧：verify 从等长(6)变 ragged(∈[1,6])，元数据带 `verify_lens`；draft 侧：block=5 的 block-prefill 形态 + SWA 窗口含在写 token |
| `decode_cuda_graph_runner.py` | 图的录制与回放 | target 图从 bs-keyed 改 token-bucket-keyed（桶=6×bs）；capture 时 bs/token 解耦；replay 时选桶、pad、同 key 取图 |

## 附：markdown 能不能表示这张图？

可以，但有取舍。上面第 5 节用的是 **mermaid**（GitHub、Mintlify、大多数 IDE 都能直接渲染），能完整表达调用关系和新增/修改着色；第 3、4 节的**缩进代码块**则保留了火焰图式的调用深度。markdown 做不到的是 HTML 版的排版细节（槽位/桶数的行内对齐、文件徽章、双主题配色），完整视觉版见配套的 HTML Artifact。
