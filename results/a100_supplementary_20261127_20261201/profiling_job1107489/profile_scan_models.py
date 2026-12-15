#!/usr/bin/env python3
"""Profile VM-UNet (E1), BiUMamba, G4-Single and G4-Paired.  READ-ONLY w.r.t. the repo.

Measures, per model and per precision (fp32 and AMP-fp16):
  * batch-1 inference latency (CUDA events + wall clock, warm-up, N timed iterations)
  * inference peak allocated / reserved GPU memory
  * torch.profiler (CPU+CUDA): CUDA kernel launch count per forward, top ops and top
    kernels by self CUDA time, time share of selective-scan kernels vs layout/copy ops
  * optional: short training-step memory calibration (fwd+bwd+AdamW, training batch size)

All four models come from ONE source tree (the frozen Phase-2 tree), which supports
scan_fusion = original | grouped_2d_bidirectional_sum | grouped_4_single | grouped_4_paired.
Models are imported, never copied or edited.  Random initialisation (latency/memory do not
depend on weights).  Python 3.8 / torch 1.13 compatible.

Author note: written 2026-11-27 for the BiUMamba MBEC manuscript (hardware-dependent metrics
must be measured for all models on the same GPU in the same job).
"""
import argparse
import contextlib
import csv
import datetime
import gc
import gzip
import hashlib
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # never write __pycache__ into the source tree

import torch

# name -> scan_fusion  (names are descriptive; internal codes in brackets)
MODEL_TABLE = [
    ("VM-UNet(E1)", "original"),
    ("BiUMamba(E2_modify_2)", "grouped_2d_bidirectional_sum"),
    ("G4-Single", "grouped_4_single"),
    ("G4-Paired", "grouped_4_paired"),
]

# aten ops whose CUDA time we count as "tensor layout / copy / reshape" work
LAYOUT_OPS = {
    "aten::copy_", "aten::clone", "aten::contiguous", "aten::flip", "aten::cat",
    "aten::_cat", "aten::stack", "aten::_to_copy", "aten::to", "aten::transpose",
    "aten::permute", "aten::reshape", "aten::view", "aten::repeat", "aten::expand",
    "aten::chunk", "aten::split", "aten::slice", "aten::select", "aten::zeros_like",
    "aten::empty_like", "aten::index_select", "aten::roll", "aten::t",
}
LAYOUT_KERNEL_KEYS = ("copy", "flip", "catarray", "transpose", "permute", "contiguous")
GEMM_KERNEL_KEYS = ("gemm", "cutlass", "cudnn", "conv", "xmma", "winograd", "wgrad", "dgrad", "bmm")
ELEMENTWISE_KERNEL_KEYS = ("elementwise", "layer_norm", "layernorm", "softplus", "silu", "gelu",
                           "reduce", "softmax", "vectorized", "unrolled", "index", "fill")


# ----------------------------------------------------------------------------- helpers
def sha256_file(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stats_ms(values):
    v = sorted(values)
    n = len(v)
    if n == 0:
        return {}
    return {
        "n": n,
        "mean_ms": statistics.fmean(v) if hasattr(statistics, "fmean") else sum(v) / n,
        "std_ms": statistics.stdev(v) if n > 1 else 0.0,
        "median_ms": statistics.median(v),
        "p05_ms": v[max(0, int(0.05 * n) - 1)],
        "p95_ms": v[min(n - 1, int(0.95 * n))],
        "min_ms": v[0],
        "max_ms": v[-1],
    }


def amp_ctx(amp, device):
    if amp and device == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def gpu_mem_gb(x):
    return round(x / 1e9, 4)  # decimal GB, same unit as measure_train_memory.py


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def smi_query():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version,clocks.max.sm,clocks.sm",
             "--format=csv,noheader"], stderr=subprocess.STDOUT, timeout=20)
        return out.decode().strip()
    except Exception as exc:  # noqa
        return "nvidia-smi unavailable: %r" % (exc,)


# ----------------------------------------------------------------------------- model build
def import_models(repo):
    sys.path.insert(0, str(repo))
    from models.vmunet import vmamba as vm
    from models.vmunet.vmunet import VMUNet
    if not hasattr(vm, "selective_scan_fn"):
        raise RuntimeError("mamba_ssm selective_scan_fn not importable in this environment; "
                           "activate the vmunet-py38 conda env on a GPU node")
    return vm, VMUNet


def build_model(vm, VMUNet, fusion, narrow=False, pretrained=None, seed=42):
    """Same constructor arguments as phase2 preflight / training config (Synapse, 9 classes)."""
    torch.manual_seed(seed)
    orig = vm.SS2D
    if narrow:
        class NarrowSS2D(orig):  # in-process only, same trick as measure_train_memory.py
            def __init__(self, *a, **k):
                k["expand"] = 1.5
                super().__init__(*a, **k)
        vm.SS2D = NarrowSS2D
    try:
        model = VMUNet(num_classes=9, input_channels=3, depths=[2, 2, 2, 2],
                       depths_decoder=[2, 2, 2, 1], drop_path_rate=0.2,
                       load_ckpt_path=(None if narrow else pretrained), scan_fusion=fusion)
    finally:
        vm.SS2D = orig
    if pretrained and not narrow:
        model.load_from()
    return model


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_ss2d(vm, model):
    return sum(1 for m in model.modules() if isinstance(m, vm.SS2D))


# ----------------------------------------------------------------------------- latency
def bench_latency(model, x, amp, warmup, iters, device):
    with torch.no_grad(), amp_ctx(amp, device):
        for _ in range(warmup):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        cuda_ms, wall_ms = [], []
        if device == "cuda":
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            t0 = time.perf_counter()
            if device == "cuda":
                starts[i].record()
            model(x)
            if device == "cuda":
                ends[i].record()
                torch.cuda.synchronize()
            wall_ms.append((time.perf_counter() - t0) * 1e3)
        if device == "cuda":
            cuda_ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    out = {"wall": stats_ms(wall_ms)}
    if cuda_ms:
        out["cuda_event"] = stats_ms(cuda_ms)
    return out


def bench_infer_memory(model, x, amp, device):
    if device != "cuda":
        return {}
    torch.cuda.synchronize()
    cleanup()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), amp_ctx(amp, device):
        for _ in range(3):
            model(x)
    torch.cuda.synchronize()
    return {
        "resident_before_forward_GB": gpu_mem_gb(base),
        "peak_allocated_GB": gpu_mem_gb(torch.cuda.max_memory_allocated()),
        "peak_reserved_GB": gpu_mem_gb(torch.cuda.max_memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "activation_peak_over_resident_GB": gpu_mem_gb(torch.cuda.max_memory_allocated() - base),
    }


# ----------------------------------------------------------------------------- profiler
def _self_cuda_us(e):
    for attr in ("self_cuda_time_total", "self_device_time_total"):
        if hasattr(e, attr):
            try:
                return float(getattr(e, attr))
            except Exception:  # noqa
                pass
    return 0.0


def classify_kernel(name):
    n = name.lower()
    if "selective_scan" in n:
        return "selective_scan"
    if any(k in n for k in LAYOUT_KERNEL_KEYS):
        return "layout_copy"
    if any(k in n for k in GEMM_KERNEL_KEYS):
        return "gemm_conv"
    if any(k in n for k in ELEMENTWISE_KERNEL_KEYS):
        return "elementwise_norm_reduce"
    return "other"


def parse_trace(trace_path, n_iters):
    """Parse a Kineto chrome trace: kernel counts, per-kernel and per-category GPU time."""
    with open(str(trace_path), "r") as f:
        data = json.load(f)
    events = data.get("traceEvents", data) if isinstance(data, dict) else data
    kernels, launches, memcpy, memset = {}, 0, 0, 0
    for ev in events:
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        if cat == "kernel":
            d = kernels.setdefault(name, [0, 0.0])
            d[0] += 1
            d[1] += float(ev.get("dur", 0.0))
        elif cat in ("gpu_memcpy", "memcpy"):
            memcpy += 1
            d = kernels.setdefault("[memcpy] " + name, [0, 0.0])
            d[0] += 1
            d[1] += float(ev.get("dur", 0.0))
        elif cat in ("gpu_memset", "memset"):
            memset += 1
            d = kernels.setdefault("[memset] " + name, [0, 0.0])
            d[0] += 1
            d[1] += float(ev.get("dur", 0.0))
        elif cat == "cuda_runtime" and "launchkernel" in name.lower().replace("_", ""):
            launches += 1
    n_kernels = sum(v[0] for k, v in kernels.items() if not k.startswith("["))
    total_us = sum(v[1] for v in kernels.values())
    cats = {}
    for k, (cnt, us) in kernels.items():
        c = "memcpy_memset" if k.startswith("[") else classify_kernel(k)
        a = cats.setdefault(c, [0, 0.0])
        a[0] += cnt
        a[1] += us
    return {
        "kernel_events_total": n_kernels,
        "kernel_events_per_forward": n_kernels / float(n_iters),
        "cuda_runtime_launch_calls_total": launches,
        "cuda_runtime_launch_calls_per_forward": launches / float(n_iters),
        "memcpy_events_per_forward": memcpy / float(n_iters),
        "memset_events_per_forward": memset / float(n_iters),
        "gpu_busy_ms_per_forward": total_us / 1e3 / n_iters,
        "category_share_by_kernel_name": {
            c: {"kernels_per_forward": v[0] / float(n_iters),
                "gpu_ms_per_forward": v[1] / 1e3 / n_iters,
                "share_of_gpu_busy": (v[1] / total_us) if total_us > 0 else 0.0}
            for c, v in sorted(cats.items())},
        "top_kernels": [
            {"name": k, "count_per_forward": v[0] / float(n_iters),
             "gpu_ms_per_forward": v[1] / 1e3 / n_iters,
             "share_of_gpu_busy": (v[1] / total_us) if total_us > 0 else 0.0}
            for k, v in sorted(kernels.items(), key=lambda kv: -kv[1][1])[:20]],
    }


def profile_forward(model, x, amp, device, prof_iters, trace_gz_path, topk=15):
    from torch.profiler import profile, ProfilerActivity
    acts = [ProfilerActivity.CPU]
    if device == "cuda":
        acts.append(ProfilerActivity.CUDA)
    with torch.no_grad(), amp_ctx(amp, device):
        for _ in range(5):  # extra warm-up inside this mode
            model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    with profile(activities=acts, record_shapes=False, profile_memory=False, with_stack=False) as prof:
        with torch.no_grad(), amp_ctx(amp, device):
            for _ in range(prof_iters):
                model(x)
        if device == "cuda":
            torch.cuda.synchronize()
    tmp = str(trace_gz_path) + ".tmp.json"
    prof.export_chrome_trace(tmp)
    result = {"profiled_forwards": prof_iters}
    try:
        result.update(parse_trace(tmp, prof_iters))
    except Exception as exc:  # noqa
        result["trace_parse_error"] = repr(exc)
    with open(tmp, "rb") as fi, gzip.open(str(trace_gz_path), "wb", compresslevel=6) as fo:
        shutil.copyfileobj(fi, fo)
    os.remove(tmp)
    # op-level view (self CUDA time per aten op; children excluded -> no double counting)
    try:
        avgs = list(prof.key_averages())
        tot = sum(_self_cuda_us(e) for e in avgs)
        layout = sum(_self_cuda_us(e) for e in avgs if e.key in LAYOUT_OPS)
        ops_sorted = sorted(avgs, key=lambda e: -_self_cuda_us(e))[:topk]
        result["op_level"] = {
            "total_self_cuda_ms_per_forward": tot / 1e3 / prof_iters,
            "layout_copy_ops_self_cuda_ms_per_forward": layout / 1e3 / prof_iters,
            "layout_copy_ops_share": (layout / tot) if tot > 0 else 0.0,
            "layout_ops_counted": sorted(LAYOUT_OPS),
            "top_ops": [{"op": e.key, "calls_per_forward": e.count / float(prof_iters),
                         "self_cuda_ms_per_forward": _self_cuda_us(e) / 1e3 / prof_iters,
                         "share": (_self_cuda_us(e) / tot) if tot > 0 else 0.0}
                        for e in ops_sorted],
        }
    except Exception as exc:  # noqa
        result["op_level_error"] = repr(exc)
    return result


# ----------------------------------------------------------------------------- train memory
def train_memory(vm, VMUNet, fusion, narrow, batch, iters, use_dp):
    """fwd+bwd+AdamW, fp32 (config.amp is False in the frozen Synapse config), random data."""
    try:
        from configs.config_setting_synapse import setting_config as cfg  # exact criterion/optimizer
        criterion = cfg.criterion
        make_opt = lambda m: __import__("utils").get_optimizer(cfg, m)  # noqa
        cfg_src = "configs.config_setting_synapse"
    except Exception as exc:  # noqa
        from utils import CeDiceLoss
        criterion = CeDiceLoss(9, [1, 1])
        make_opt = lambda m: torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                                               weight_decay=1e-2)  # noqa
        cfg_src = "fallback (%r)" % (exc,)
    cleanup()
    model = build_model(vm, VMUNet, fusion, narrow=narrow).cuda().train()
    if use_dp:
        model = torch.nn.DataParallel(model, device_ids=[0], output_device=0)
    opt = make_opt(model)
    x = torch.randn(batch, 1, 224, 224, device="cuda")  # training feeds 1-channel slices; VMUNet repeats to 3
    y = torch.randint(0, 9, (batch, 224, 224), device="cuda").float()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        opt.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    row = {
        "batch_size": batch, "input": "%dx1x224x224" % batch, "iterations": iters, "amp": False,
        "data_parallel_wrapper": bool(use_dp), "criterion_optimizer_source": cfg_src,
        "peak_allocated_GB": gpu_mem_gb(torch.cuda.max_memory_allocated()),
        "peak_reserved_GB": gpu_mem_gb(torch.cuda.max_memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "sec_per_iter_mean_excl_first": (sum(times[1:]) / max(1, len(times) - 1)),
        "last_loss": float(loss),
    }
    del model, opt, loss, x, y
    cleanup()
    return row


# ----------------------------------------------------------------------------- main
def selftest(out_dir):
    """CPU-only check of the profiler/trace-parsing code path with a toy model (no GPU, no repo)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    m = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 8)).eval()
    x = torch.randn(1, 32)
    res = profile_forward(m, x, False, "cpu", 3, out_dir / "selftest_trace.json.gz")
    lat = bench_latency(m, x, False, 2, 5, "cpu")
    print(json.dumps({"latency": lat, "profile_keys": sorted(res.keys())}, indent=1, default=str)[:1500])
    print("SELFTEST_OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="/home/s2530007/BiUMamba/repos/phase2_scan_budget_frozen_20261125",
                    help="source tree providing models/vmunet (slurm script passes a job-local copy)")
    ap.add_argument("--out-root", default="/home/s2530007/BiUMamba/profiling_20261127")
    ap.add_argument("--tag", default="")
    ap.add_argument("--models", default="all", help="comma list of scan_fusion names or 'all'")
    ap.add_argument("--include-narrow", action="store_true", help="also E1-Narrow (expand=1.5)")
    ap.add_argument("--precisions", default="fp32,amp")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--prof-iters", type=int, default=10)
    ap.add_argument("--train-memory", action="store_true")
    ap.add_argument("--train-batch", type=int, default=32)
    ap.add_argument("--train-iters", type=int, default=5)
    ap.add_argument("--no-dataparallel", action="store_true")
    ap.add_argument("--pretrained", default=None, help="optional ImageNet VMamba ckpt (not needed)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    stamp_utc = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    jst = datetime.datetime.utcnow() + datetime.timedelta(hours=9)
    job = os.environ.get("SLURM_JOB_ID", "nojob")
    out_dir = Path(args.out_root) / ("results_%s_job%s%s" % (stamp_utc, job, ("_" + args.tag) if args.tag else ""))
    if args.selftest:
        selftest(Path(os.environ.get("TMPDIR", "/tmp")) / ("profile_selftest_%s" % stamp_utc))
        return
    if out_dir.exists():
        raise SystemExit("refusing to reuse %s" % out_dir)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available; run this inside the GPU slurm job")
    (out_dir / "traces").mkdir(parents=True)

    repo = Path(args.repo).resolve()
    vm, VMUNet = import_models(repo)
    os.chdir(str(repo))  # config / utils imports use repo-relative paths
    device = args.device

    selected = MODEL_TABLE if args.models == "all" else [t for t in MODEL_TABLE if t[1] in args.models.split(",")]
    runs = [(n, f, False) for n, f in selected]
    if args.include_narrow:
        runs.append(("VM-UNet-Narrow(E1-Narrow,expand=1.5)", "original", True))
    precisions = [p for p in args.precisions.split(",") if p]

    meta = {
        "script": os.path.abspath(__file__), "script_sha256": sha256_file(os.path.abspath(__file__)),
        "started_utc": stamp_utc, "started_jst": jst.strftime("%Y-%m-%d %H:%M:%S JST"),
        "host": socket.gethostname(), "slurm_job_id": job,
        "python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "gpu_capability": list(torch.cuda.get_device_capability(0)) if device == "cuda" else None,
        "nvidia_smi": smi_query(),
        "repo": str(repo),
        "vmamba_sha256": sha256_file(repo / "models/vmunet/vmamba.py"),
        "vmunet_sha256": sha256_file(repo / "models/vmunet/vmunet.py"),
        "args": vars(args),
        "protocol": {
            "input_inference": "1x3x224x224 random normal (seed 42), eval mode, torch.no_grad",
            "num_classes": 9, "depths": [2, 2, 2, 2], "depths_decoder": [2, 2, 2, 1], "drop_path_rate": 0.2,
            "init": "random (seed 42)" if not args.pretrained else "ImageNet VMamba via load_from",
            "amp": "torch.autocast(cuda, float16) in 'amp' rows; 'fp32' rows have autocast off (frozen training config amp=False)",
            "latency": "per-iteration synchronize; CUDA-event time and wall time both reported",
            "profiler": "torch.profiler CPU+CUDA, %d forwards after warm-up; durations inflated by profiler overhead -> use for shares/counts, not for absolute latency" % args.prof_iters,
            "train_memory": "fwd+bwd+AdamW, fp32, random 32x1x224x224, DataParallel(1 GPU) wrapper as in training" if args.train_memory else "off",
        },
    }
    try:
        import mamba_ssm
        meta["mamba_ssm"] = getattr(mamba_ssm, "__version__", "unknown")
    except Exception as exc:  # noqa
        meta["mamba_ssm"] = "import failed: %r" % (exc,)
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print("meta written; GPU:", meta["gpu_name"], flush=True)

    results = {"meta": meta, "models": []}
    g = torch.Generator(device="cpu").manual_seed(42)
    x_cpu = torch.randn(1, 3, 224, 224, generator=g)

    for name, fusion, narrow in runs:
        print("=== %s (%s)" % (name, fusion), flush=True)
        cleanup()
        model = build_model(vm, VMUNet, fusion, narrow=narrow, pretrained=args.pretrained)
        model.eval()
        if device == "cuda":
            model = model.cuda()
        x = x_cpu.to(device)
        entry = {"name": name, "scan_fusion": fusion, "narrow": narrow,
                 "parameters": count_params(model), "ss2d_blocks": count_ss2d(vm, model), "precisions": {}}
        for prec in precisions:
            amp = (prec == "amp")
            rec = {}
            try:
                rec["latency"] = bench_latency(model, x, amp, args.warmup, args.iters, device)
                rec["inference_memory"] = bench_infer_memory(model, x, amp, device)
                rec["profile"] = profile_forward(
                    model, x, amp, device, args.prof_iters,
                    out_dir / "traces" / ("%s_%s.json.gz" % (name.split("(")[0], prec)))
                lat = rec["latency"].get("cuda_event", rec["latency"]["wall"])
                busy = rec["profile"].get("gpu_busy_ms_per_forward")
                if busy:
                    rec["profile"]["note_gpu_busy_vs_event_latency"] = (
                        "busy_ms is from profiler-inflated run; event mean=%.3f ms" % lat["mean_ms"])
            except Exception as exc:  # noqa
                import traceback
                rec["error"] = repr(exc)
                rec["traceback"] = traceback.format_exc()
                print("ERROR in %s/%s: %r" % (name, prec, exc), flush=True)
            entry["precisions"][prec] = rec
            if "latency" in rec:
                l = rec["latency"].get("cuda_event", rec["latency"]["wall"])
                print("  %-5s latency mean %.3f ms  median %.3f  std %.3f | peak alloc %s GB | kernels/fwd %s" % (
                    prec, l["mean_ms"], l["median_ms"], l["std_ms"],
                    rec.get("inference_memory", {}).get("peak_allocated_GB"),
                    rec.get("profile", {}).get("kernel_events_per_forward")), flush=True)
        del model
        cleanup()
        if args.train_memory and device == "cuda":
            try:
                entry["train_memory"] = train_memory(vm, VMUNet, fusion, narrow, args.train_batch,
                                                     args.train_iters, not args.no_dataparallel)
                print("  train mem peak alloc %.4f GB (bs %d)" % (
                    entry["train_memory"]["peak_allocated_GB"], args.train_batch), flush=True)
            except Exception as exc:  # noqa
                import traceback
                entry["train_memory"] = {"error": repr(exc), "traceback": traceback.format_exc()}
                print("  train memory ERROR %r" % (exc,), flush=True)
        results["models"].append(entry)
        (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=str) + "\n")  # incremental

    # ---- flat CSVs
    with open(str(out_dir / "latency_memory_profile_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "scan_fusion", "params", "precision", "lat_event_mean_ms", "lat_event_std_ms",
                    "lat_event_median_ms", "lat_wall_mean_ms", "lat_wall_median_ms", "n_iters",
                    "infer_peak_alloc_GB", "infer_peak_reserved_GB", "resident_GB",
                    "kernels_per_forward", "launch_calls_per_forward", "gpu_busy_ms_profiled",
                    "selective_scan_share", "layout_copy_share_kernelname", "layout_copy_share_ops",
                    "gemm_conv_share", "error"])
        for e in results["models"]:
            for prec, r in e["precisions"].items():
                lat = r.get("latency", {})
                ce, wl = lat.get("cuda_event", {}), lat.get("wall", {})
                im, pr = r.get("inference_memory", {}), r.get("profile", {})
                cs = pr.get("category_share_by_kernel_name", {})
                w.writerow([e["name"], e["scan_fusion"], e["parameters"], prec,
                            ce.get("mean_ms"), ce.get("std_ms"), ce.get("median_ms"),
                            wl.get("mean_ms"), wl.get("median_ms"), wl.get("n"),
                            im.get("peak_allocated_GB"), im.get("peak_reserved_GB"), im.get("resident_before_forward_GB"),
                            pr.get("kernel_events_per_forward"), pr.get("cuda_runtime_launch_calls_per_forward"),
                            pr.get("gpu_busy_ms_per_forward"),
                            cs.get("selective_scan", {}).get("share_of_gpu_busy"),
                            cs.get("layout_copy", {}).get("share_of_gpu_busy"),
                            pr.get("op_level", {}).get("layout_copy_ops_share"),
                            cs.get("gemm_conv", {}).get("share_of_gpu_busy"),
                            r.get("error", "")])
    with open(str(out_dir / "top_ops_and_kernels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "precision", "kind", "rank", "name", "calls_per_forward", "gpu_ms_per_forward", "share"])
        for e in results["models"]:
            for prec, r in e["precisions"].items():
                pr = r.get("profile", {})
                for i, o in enumerate(pr.get("op_level", {}).get("top_ops", [])):
                    w.writerow([e["name"], prec, "aten_op_self_cuda", i + 1, o["op"], o["calls_per_forward"],
                                o["self_cuda_ms_per_forward"], o["share"]])
                for i, k in enumerate(pr.get("top_kernels", [])):
                    w.writerow([e["name"], prec, "cuda_kernel", i + 1, k["name"][:160], k["count_per_forward"],
                                k["gpu_ms_per_forward"], k["share_of_gpu_busy"]])
    with open(str(out_dir / "train_memory.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "scan_fusion", "batch", "peak_alloc_GB", "peak_reserved_GB", "sec_per_iter", "dp_wrapper", "error"])
        for e in results["models"]:
            t = e.get("train_memory")
            if t:
                w.writerow([e["name"], e["scan_fusion"], t.get("batch_size"), t.get("peak_allocated_GB"),
                            t.get("peak_reserved_GB"), t.get("sec_per_iter_mean_excl_first"),
                            t.get("data_parallel_wrapper"), t.get("error", "")])
    meta["finished_utc"] = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    (out_dir / "DONE.txt").write_text(meta["finished_utc"] + "\n")
    print("DONE ->", out_dir, flush=True)


if __name__ == "__main__":
    main()
