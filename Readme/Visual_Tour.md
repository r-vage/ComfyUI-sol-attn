# Sol-Attn visual tour

Use these six nodes on the **MODEL** connection between the loader and the guider or sampler. Choose one attention patch, then add the H3 optimization and conditioning nodes you need. Every node has an `enabled` switch for comparison with the same seed.

The annotated screenshots show real nodes in ComfyUI 0.38.0 with frontend 1.53.10, Nodes 2.0, and Sol-Attn v0.6.7. Values are defaults except the explicitly marked `dense_blocks` and `dense_percent` examples. Click an image to inspect it at full size.

| Node | Use it for |
| --- | --- |
| [Sol-Attn sparse attention](#sol-attn-sparse-attention) | Generic attention patch for a model branch |
| [H3 Memory Efficient Sol Attention](#minimax-h3-memory-efficient-sol-attention-patch) | H3 attention with fixed tau and no QKV copies |
| [H3 Scheduled Sol Attention](#minimax-h3-scheduled-sol-attention-patch) | H3 attention with a tau ramp and optional dense start |
| [H3 Fused Modulation](#minimax-h3-fused-modulation) | Fuse H3 modulation and residual operations |
| [H3 Chunk FeedForward](#minimax-h3-chunk-feedforward) | Reduce peak feed-forward activation memory |
| [H3 Diff-Aid Text Modulation](#minimax-h3-diff-aid-text-modulation) | Experiment with language modulation at selected blocks |

## Sol-Attn sparse attention

**Search:** `Sol-Attn (sparse attention)` · **Category:** `model_patches/attention`

![Sol-Attn node with numbered callouts for the MODEL input, tau, minimum sequence length, and optional INT8 controls](assets/sol-attention.png)

Connect `loader → Sol-Attn → guider/sampler`. This generic node patches ComfyUI's attention hook on the connected model branch. Unsupported shapes, masks, or sequences below `min_tokens` use the captured fallback backend.

- `tau` controls approximation: higher values send more attention blocks through the approximate path. Start from the default `1.3` and compare the same inputs and seed.
- `min_tokens` defaults to `4096`. `strict = true` raises kernel errors for diagnosis instead of taking the error fallback.
- `thresh_type = diag` is the default estimator; `exact` uses more detailed statistics at additional cost.
- Both INT8 switches default to off. Enable `int8_qk` before `int8_pv`; their quantization error is additional to the sparse approximation.

For an H3 workflow using a module-level memory-efficient Sage patch, choose one of the following H3 Sol nodes. That Sage patch replaces the attention forward and bypasses the hook used by this generic node.

## MiniMax H3 Memory Efficient Sol Attention Patch

**Category:** `model_patches/attention`

![MiniMax H3 fixed-tau Sol attention node with callouts for tau, conditioning protection, INT8 options, and dense transformer blocks](assets/h3-memory-efficient-attention.png)

This H3-specific node passes views of the fused QKV projection directly to Sol. `tau` stays constant during sampling. Use this node **or** Scheduled Sol Attention on a model branch.

- Keep `sink_conditioning = exact_kv` to preserve exact conditioning KV blocks. `exact_kv_and_rows` also keeps their query rows dense; `off` disables this protection.
- `dense_blocks` uses **0-based indices**. The illustrated `0-2,-1` keeps the first three and final blocks on the fallback; its actual default is empty.
- Optional H3 Sage patches belong **before** the H3 Sol patch, so Sol can capture their forward as its fallback. A Sage patch applied afterward shadows Sol.

The short-sequence gate, estimator, strict mode, and INT8 controls serve the same purposes as in the generic node.

## MiniMax H3 Scheduled Sol Attention Patch

**Category:** `model_patches/attention`

![MiniMax H3 scheduled Sol attention node showing the tau ramp, a 20 percent dense-start example, tau_graph output, and conditioning safeguards](assets/h3-scheduled-attention.png)

Use the same MODEL placement as fixed-tau H3 attention. Defaults move `tau` from `1.3` at high noise to `0.8` near the end, with a `linear` curve. Lower tau retains more exact attention. Setting both tau values equal gives a constant threshold.

- `curve` selects how tau moves between the endpoints: `linear`, `cosine`, `sqrt`, `smoothstep`, `exponential`, or `step`.
- `dense_percent` keeps the captured fallback for an initial fraction of sampling. The screenshot demonstrates `0.20`; the default is `0.0`.
- Connect **`tau_graph` → Preview Image** to inspect the schedule. Send the **`model`** output to the next patch or guider.
- Conditioning sinks and dense-block exclusions remain available. The shown `0-2,-1` is an example, not a default.

## MiniMax H3 Fused Modulation

**Category:** `model_patches/optimization`

![MiniMax H3 Fused Modulation node with callouts for the H3 MODEL input, enabled switch, and outgoing MODEL chain](assets/h3-fused-modulation.png)

Connect this after your H3 attention patch and before Chunk FeedForward for a readable chain. It fuses modulation and gated residual operations while reproducing the intermediate BF16 rounding of the supported eager path.

The only control is `enabled`. It does not select an attention backend: installed attention and feed-forward patches remain in use. Unknown whole-block forward patches are left untouched. Switch it off to compare the same workflow without fusion.

## MiniMax H3 Chunk FeedForward

**Category:** `model_patches/memory`

![MiniMax H3 Chunk FeedForward node with callouts for attention independence, chunk count, and minimum packed sequence length](assets/h3-chunk-feedforward.png)

This node splits token-local feed-forward work into chunks and keeps the model's existing linear-input activation implementation. It can be used independently of Sol attention.

- `chunks = 2` is the default. More chunks lower the intermediate memory peak but add overhead.
- `min_tokens = 8192` keeps shorter sequences on the normal MLP. Lower it if you need chunking for shorter renders.
- Memory savings depend on the checkpoint. The INT8 ConvRot path benefits most; plain BF16 retains additional intermediates and sees smaller savings.

Send the MODEL output onward to optional conditioning or cache patches, then the guider or sampler.

## MiniMax H3 Diff-Aid Text Modulation

**Search:** `MiniMax H3 Diff-Aid Text Modulation (Experimental)` · **Category:** `model_patches/conditioning`

![Experimental H3 Diff-Aid text-modulation node with advanced inputs expanded and callouts for block selection, strength, sigma window, token weighting, and conditional-only filtering](assets/h3-diffaid-text-modulation.png)

Place this after the other H3 patches. It modifies language rows in place, using text-sized scratch memory, so the Comfy compiler can remain enabled. **Replace the external H3 Diff-Aid node** in this branch; leaving that node connected retains its full-stream clone and AIMDO failure.

- `block_indices` uses **1-based indices**, unlike attention's `dense_blocks`. The default `1,13,25,37,50` is an experimental selection.
- `strength = 0.20` scales the selected language features. Zero strength or `enabled = false` bypasses the patch.
- `sigma_start` and `sigma_end` bound the active noise window: `0` is no noise, `1` is this run's highest sigma. Defaults span the whole run. A custom window requires the sampler's `sample_sigmas` metadata; `sigma_ramp` adds smooth shoulders outside the window.
- `token_weight_mode = none` applies uniform strength. `linear` and `exponential` taper language-token weights toward `token_tail`, without modifying visual, reference, audio, or target-video rows.
- `cond_only = true` changes only a confirmed conditional branch. Unconditional, unknown, or mixed branches bypass modulation.

Use **Show advanced inputs** to reveal `sigma_ramp`, `token_tail`, and `cond_only` as shown. This inference heuristic has no trained Aid weights or established H3 quality benefit; compare enabled and disabled results with identical inputs and seed.

[Full parameter reference](../README.md#nodes) · [Complete pipeline order](../README.md#pipeline-order) · [中文说明](../README_ZH.md#节点)
