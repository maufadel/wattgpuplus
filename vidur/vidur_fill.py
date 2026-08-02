#!/usr/bin/env python3
"""Drive Vidur to populate data/vidur_predictions.csv (server ITL) for the
WattGPU comparison, on A100 and H100.

SCOPE (read this):
  * Only Vidur's SERVING path is comparable to your data -> we run SERVER
    scenarios only (server_low, server_high). Your OFFLINE runs use the sync
    engine (LLM.generate), a different execution path Vidur does not model;
    do NOT compare Vidur to your offline throughput.
  * Off the shelf, Vidur can only simulate models it ships COMPUTE PROFILES for
    (VIDUR_PROFILED_MODELS below). Intersected with your dataset that is
    `microsoft/phi-2` only. To cover more of your models you must PROFILE them
    on the GPU first (see the note at the bottom) -- that needs a GPU and is a
    separate step; this script does the shipped-profile simulation (CPU-only).

MATCH THESE TO YOUR vLLM BENCHMARK (env vars in run_vidur.slurm):
  PREFILL_TOKENS, DECODE_TOKENS  -> your prompt/generation lengths (or a trace)
  BATCH_CAP                      -> your --max-num-seqs
  MAX_TOKENS_IN_BATCH            -> your --max-num-batched-tokens (V1 chunk budget)
  BLOCK_SIZE                     -> your vLLM block size (default 16)
  SCHEDULER                      -> 'vllm' (V1-like, needs MAX_TOKENS_IN_BATCH) or 'sarathi'
"""
import argparse, glob, os, subprocess, sys
import numpy as np
import pandas as pd

# your gpu_db_name -> Vidur device SKU (only devices with shipped profiles)
DEVICE_MAP = {
    "A100 SXM4 40 GB": "a100",   # NOTE: Vidur 'a100' profile is 80GB; bandwidth/compute match, memory differs
    "H100 SXM5 94 GB": "h100",   # NOTE: Vidur 'h100' is SXM-80GB, your card is NVL (400W, 3.9TB/s) -> flag this
}
# models Vidur can simulate = shipped profiles + the 10 you profile via run_vidur.slurm
VIDUR_PROFILED_MODELS = {
    # shipped
    "microsoft/phi-2",
    # profiled by run_vidur.slurm (WG_* configs in wattgpu_model_configs.py)
    "meta-llama/Llama-2-13b-chat-hf", "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3",
    "microsoft/phi-4", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-14B", "deepseek-ai/deepseek-llm-7b-chat",
}

# --- config MATCHED to your sw-energy-benchmark (SQuAD, max_tokens=256, ctx=1024) ---
PREFILL_TOKENS     = int(os.environ.get("PREFILL_TOKENS", 16))    # SQuAD question median ~15 tokens
DECODE_TOKENS      = int(os.environ.get("DECODE_TOKENS", 256))    # SamplingParams max_tokens=256 (measured median ~208)
NUM_REQUESTS       = int(os.environ.get("NUM_REQUESTS", 128))
BATCH_CAP          = int(os.environ.get("BATCH_CAP", 256))        # vLLM default --max-num-seqs (you did not override)
MAX_TOKENS_IN_BATCH= int(os.environ.get("MAX_TOKENS_IN_BATCH", 2048))  # vLLM V1 default chunk budget (verify for 0.14)
BLOCK_SIZE         = int(os.environ.get("BLOCK_SIZE", 16))        # vLLM default block size


def build_cmd(model, device, qps, scheduler):
    """vidur.main command (flags verified against Vidur main, 2026-08)."""
    cmd = [
        sys.executable, "-m", "vidur.main",
        "--replica_config_device", device,
        "--replica_config_model_name", model,
        "--cluster_config_num_replicas", "1",
        "--replica_config_tensor_parallel_size", "1",
        "--replica_config_num_pipeline_stages", "1",
        "--request_generator_config_type", "synthetic",
        "--synthetic_request_generator_config_num_requests", str(NUM_REQUESTS),
        # request lengths
        "--length_generator_config_type", "fixed",
        "--fixed_request_length_generator_config_prefill_tokens", str(PREFILL_TOKENS),
        "--fixed_request_length_generator_config_decode_tokens", str(DECODE_TOKENS),
        "--fixed_request_length_generator_config_max_tokens", str(PREFILL_TOKENS + DECODE_TOKENS),
        # arrival process (Poisson at your measured qps)
        "--interval_generator_config_type", "poisson",
        "--poisson_request_interval_generator_config_qps", str(qps),
        # scheduler
        "--replica_scheduler_config_type", scheduler,
        f"--{scheduler}_scheduler_config_batch_size_cap", str(BATCH_CAP),
        f"--{scheduler}_scheduler_config_block_size", str(BLOCK_SIZE),
    ]
    if scheduler == "vllm":   # chunked-prefill token budget (matches vLLM V1)
        cmd += ["--vllm_scheduler_config_max_tokens_in_batch", str(MAX_TOKENS_IN_BATCH)]
    return cmd


def parse_server_itl(out_dir):
    """Median per-decode-token latency (s/token) from Vidur's request_metrics.csv."""
    req = os.path.join(out_dir, "request_metrics.csv")
    if not os.path.exists(req):
        return np.nan
    d = pd.read_csv(req)
    return float(d["decode_time_execution_plus_preemption_normalized"].median())


def newest_output_dir(vidur_dir):
    outs = sorted(glob.glob(os.path.join(vidur_dir, "simulator_output", "*")), key=os.path.getmtime)
    return outs[-1] if outs else None


def run_config(vidur_dir, model, device, qps, scheduler):
    cmd = build_cmd(model, device, qps, scheduler)
    print("    $", " ".join(cmd))
    r = subprocess.run(cmd, cwd=vidur_dir, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"    [FAILED rc={r.returncode}]\n      " + "\n      ".join(r.stderr.strip().splitlines()[-8:]))
        return np.nan
    out_dir = newest_output_dir(vidur_dir)
    return parse_server_itl(out_dir) if out_dir else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--vidur-dir", required=True)
    ap.add_argument("--scheduler", default="vllm", choices=["vllm", "sarathi"])
    ap.add_argument("--mode", default="calibrate", choices=["calibrate", "fill"])
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["_device"] = df["gpu_db_name"].map(DEVICE_MAP)

    def has_profile(device, model):
        p = os.path.join(args.vidur_dir, "data", "profiling", "compute", device, model, "mlp.csv")
        return os.path.exists(p)

    # SERVER only (set VIDUR_SCENARIOS=server_low to skip the ~redundant high load),
    # on a supported device, for a model whose compute profile EXISTS.
    scenarios = os.environ.get("VIDUR_SCENARIOS", "server_low,server_high").split(",")
    sup = df[df["_device"].notna()
             & df["model"].isin(VIDUR_PROFILED_MODELS)
             & df["scenario"].isin(scenarios)].copy()
    sup = sup[sup.apply(lambda r: has_profile(r["_device"], r["model"]), axis=1)]
    combos = sup[["model", "gpu_db_name", "_device", "scenario", "lambda_qps"]].drop_duplicates()
    print(f"Runnable (server, profiled model, a100/h100): {len(combos)} configs")
    print(f"  models: {sorted(sup.model.unique())}")
    print(f"  GPUs:   {sorted(sup.gpu_db_name.unique())}")
    if combos.empty:
        print("Nothing to run. Profile your models on the GPU to extend coverage (see script footer).")
        return

    schedulers = ["vllm", "sarathi"] if args.mode == "calibrate" else [args.scheduler]
    if args.mode == "calibrate":
        combos = combos.head(2)
        print(f"\n== CALIBRATE: {len(combos)} configs x {schedulers} -> compare ITL to your measured values ==")

    for _, row in combos.iterrows():
        model, gpu, device, scenario, qps = (row["model"], row["gpu_db_name"], row["_device"],
                                             row["scenario"], float(row["lambda_qps"]))
        for sched in schedulers:
            print(f"\n[{sched}] {model} | {gpu} ({device}) | {scenario} | qps={qps}")
            itl = run_config(args.vidur_dir, model, device, qps, sched)
            print(f"    -> Vidur ITL = {itl} s/token")
            if args.mode == "fill":
                m = (df.model == model) & (df.gpu_db_name == gpu) & (df.scenario == scenario)
                df.loc[m, "vidur_itl"] = itl

    if args.mode == "fill":
        df.drop(columns=["_device"]).to_csv(args.csv, index=False)
        print(f"\nWrote Vidur server ITL into {args.csv} (offline left blank -- not comparable).")
    else:
        print("\nCalibrate done. Pick the scheduler whose ITL matches your measurements, set the "
              "config env vars to your benchmark, then run --mode fill.")


# -----------------------------------------------------------------------------
# To cover MORE than phi-2, profile your models on the GPU (needs --gres=gpu:1):
#   in the Vidur repo, run for each model on an A100/H100 node:
#     python -m vidur.profiling.mlp.main       --model <hf_name>
#     python -m vidur.profiling.attention.main --model <hf_name>
#   (see vidur/profiling/*/main.py --help for exact args). This writes
#   data/profiling/compute/<device>/<model>/ which Vidur then simulates on CPU.
#   That profiling step is the hardware/effort WattGPU avoids entirely.
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    main()
