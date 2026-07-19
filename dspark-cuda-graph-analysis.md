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

## 6. 四个文件的修改动机（本场景视角）

| 文件 | 在链路中的位置 | 为什么必须改 |
|---|---|---|
| `model_runner.py` | 启动期接线 | 解析捆绑 config，校验 markov_rank，把 `[40,41,42]` 接进 `set_dspark_layers_to_capture` |
| `deepseek_v4.py` | target forward | 逐层捕获 aux hidden（含 fused `hc_post` 特判、捕获时禁 TBO/CP）；同一模型类还被 draft 复用做基座 |
| `deepseek_v4_backend.py` | attention 元数据 | target 侧：verify 从等长(6)变 ragged(∈[1,6])，元数据带 `verify_lens`；draft 侧：block=5 的 block-prefill 形态 + SWA 窗口含在写 token |
| `decode_cuda_graph_runner.py` | 图的录制与回放 | target 图从 bs-keyed 改 token-bucket-keyed（桶=6×bs）；capture 时 bs/token 解耦；replay 时选桶、pad、同 key 取图 |

## 附：markdown 能不能表示这张图？

可以，但有取舍。上面第 5 节用的是 **mermaid**（GitHub、Mintlify、大多数 IDE 都能直接渲染），能完整表达调用关系和新增/修改着色；第 3、4 节的**缩进代码块**则保留了火焰图式的调用深度。markdown 做不到的是 HTML 版的排版细节（槽位/桶数的行内对齐、文件徽章、双主题配色），完整视觉版见配套的 HTML Artifact。
