# Opt-in CUDA allocation regression. Run directly in a fresh Python process.
# AIMDO must load before torch, so each case runs in an isolated child process.

import json
import os
import subprocess
import sys
from pathlib import Path


def check_case(mode: str):
    os.environ["PYTORCH_ALLOC_CONF"] = "backend:cudaMallocAsync"
    # Import order is required for AIMDO's allocator interception.
    from comfy_aimdo import control

    assert control.init(nvml_pressure=False)
    import torch
    from comfy_aimdo import malloc_graph

    torch.cuda.init()
    assert control.init_device(0)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import h3_text_modulation as textmod

    config = textmod._Config(0.2, 0.4, 0.6, 0.1, mode if mode in ("linear", "exponential") else "none", 0.35, True)
    run = textmod._TextModulationPatch(config)
    rows, hidden = 8192, 512
    segments = [(0, 4, 1), (4, rows, 0)]

    def original(args):
        args["img"].add_(0.01)
        return {"img": args["img"]}

    if mode == "stack":
        import importlib

        sys.path.insert(0, os.environ["COMFYUI_ROOT"])
        sys.path.insert(0, str(root.parent))
        from comfy.ldm.minimax.model import DiTBlock

        from sol_kernel.h3_fusion import (
            fused_gate_add_,
            fused_modulate_,
            make_segment_index,
        )

        minimax = importlib.import_module(f"{root.name}.minimax")
        rows, hidden = 259, 256
        segments = [(0, 19, 1), (19, 25, 0), (25, 31, 4), (31, 80, 2), (80, rows, 0)]
        torch.manual_seed(107)
        block = DiTBlock(hidden, 2, 128, 512, 32, 1e-5, 1e-5,
                         dtype=torch.bfloat16, device="cuda", operations=torch.nn).eval()
        embedding = torch.randn(2, 32, dtype=torch.bfloat16, device="cuda")
        attention_log = minimax._SolLog()
        block.attn.forward = minimax._make_sol_attention_forward(
            block.attn, block.attn.forward, 1.3, 1, True, attention_log, sink_conditioning="off")
        block.mlp.forward = minimax._make_chunked_forward(block.mlp.forward, 2, 1, minimax._ChunkLog())
        fusion_log = minimax._FusionLog()
        block.forward = minimax._make_fused_h3_block_forward(
            block, block.forward, minimax._SegmentIndexCache(make_segment_index), fusion_log,
            fused_modulate_, fused_gate_add_)

        def original(args):
            return {"img": block(args["img"], embedding, args["mod_segments"], None,
                                 transformer_options=args["transformer_options"], attention=args.get("attention"))}

    def invoke(h, options):
        if mode == "clone":
            # Negative control: replacement storage must reproduce the original bug.
            h = h.clone()
        return run({"img": h, "mod_segments": segments, "transformer_options": options},
                   {"original_block": original})["img"]

    graph = None
    peak = 0
    completed = []
    error = None

    def model_function(unused, timestep, **conditioning):
        nonlocal graph, peak
        options = conditioning["transformer_options"]
        if graph is None:
            graph = malloc_graph.record(torch.cuda.current_stream())
        else:
            graph.push()
        h = torch.ones((rows, hidden), device="cuda", dtype=torch.bfloat16)
        pointer = h.data_ptr()
        for i in range(14):
            graph.iterate("block")
            if i in (0, 12):
                h = invoke(h, options)
            else:
                h = original({"img": h, "mod_segments": segments, "transformer_options": options})["img"]
        graph.iterate(None)
        assert h.data_ptr() == pointer
        result = h.cpu()
        del h
        graph.pop()
        peak = max(peak, graph.peak_used)
        return result

    with torch.inference_mode():
        options = {"cond_or_uncond": [0], textmod._SIGMA_KEY: 0.5}
        warm = torch.ones((rows, hidden), device="cuda", dtype=torch.bfloat16)
        expected = warm.clone()
        coefficient = expected.new_tensor(0.2)
        for start, stop in textmod._language_ranges(segments, rows):
            expected[start:stop].add_(expected[start:stop] * coefficient)
        if mode == "stack":
            expected = original({"img": expected, "mod_segments": segments, "transformer_options": options})["img"]
            actual = invoke(warm, options)
            assert torch.equal(actual, expected), "Text modulation changed block math beyond the requested text boost"
            assert attention_log.active and fusion_log.active
            del actual
        else:
            invoke(warm, options)
        del expected, warm
        torch.cuda.synchronize()
        wrapper = textmod._SigmaWrapper()
        try:
            for sigma in (5.0, 1.0, 5.0):
                result = wrapper(model_function, {
                    "input": None, "timestep": torch.tensor([sigma], device="cuda"),
                    "cond_or_uncond": [0],
                    "c": {"transformer_options": {"sample_sigmas": torch.tensor([10.0, 5.0, 0.0], device="cuda")}},
                })
                assert torch.isfinite(result).all()
                completed.append(sigma)
        except RuntimeError as exc:
            error = str(exc)
            if graph is not None:
                graph.abort()
        finally:
            graph = None
            torch.cuda.synchronize()
    if mode == "clone":
        assert error == "aimdo memory compile error", error
    else:
        assert error is None, error
        assert len(completed) == 3
    print(json.dumps({"case": mode, "completed_sigmas": completed, "expected_failure": error,
                      "peak_bytes": peak, "status": "PASS"}), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--case":
        check_case(sys.argv[2])
    else:
        for case in ("clone", "fixed", "linear", "exponential", "stack"):
            subprocess.run([sys.executable, "-B", __file__, "--case", case], check=True, timeout=120)
