#!/bin/bash
# =============================================================================
# Profile + simulate the WattGPU dense models with Vidur, matched to your
# sw-energy-benchmark setting (SQuAD prompts, max_tokens=256, ctx=1024, vLLM
# defaults). Produces Vidur SERVER-ITL predictions in data/vidur_predictions.csv.
#
# Run ONCE PER DEVICE, on a node with that GPU:
#   DEVICE=a100 sbatch --partition=<a100-part> --gres=gpu:1 vidur/run_vidur.slurm
#   DEVICE=h100 sbatch --partition=<h100-part> --gres=gpu:1 vidur/run_vidur.slurm
#
# Profiling needs the GPU + torch + sarathi-serve (Vidur's kernel backend).
# Simulation is CPU-only. The driver only simulates models whose profile exists,
# so it self-adjusts to what you've profiled.
# =============================================================================
#SBATCH --job-name=vidur-profile-sim
#SBATCH --output=vidur_%j.log
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
# Your cluster (ZHAW): A100 and H100 are on DIFFERENT node types (EPYC 7742 vs 7763),
# so submit to the matching partition per DEVICE. TODO: set partition/account:
##SBATCH --partition=<gpu-partition>
##SBATCH --account=<account>
set -euo pipefail

# NB: your nodes report CUDA 13.0 / driver 580. See the sarathi/torch note below --
# sarathi-serve's custom CUDA kernels were built for CUDA 12.x and may NOT build on
# CUDA 13; use a CUDA-12.x toolkit module/container for the profiling step if so.
# Set VIDUR_SCENARIOS=server_low to run only the low load (ITL is load-independent here).

DEVICE="${DEVICE:?set DEVICE=a100 or h100 to match the GPU you requested}"
WATTGPU_DIR="${WATTGPU_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
VIDUR_DIR="${VIDUR_DIR:-$HOME/vidur}"
CSV="${CSV:-$WATTGPU_DIR/data/vidur_predictions.csv}"

# --- benchmark-matched config (from your sw-energy-benchmark) ---
export PREFILL_TOKENS="${PREFILL_TOKENS:-16}"     # SQuAD question median ~15 tok
export DECODE_TOKENS="${DECODE_TOKENS:-256}"      # SamplingParams max_tokens=256 (measured median ~208)
export NUM_REQUESTS="${NUM_REQUESTS:-128}"
export BATCH_CAP="${BATCH_CAP:-256}"              # vLLM default --max-num-seqs
export MAX_TOKENS_IN_BATCH="${MAX_TOKENS_IN_BATCH:-2048}"
export BLOCK_SIZE="${BLOCK_SIZE:-16}"
export VIDUR_SCENARIOS="${VIDUR_SCENARIOS:-server_low}"   # only the low load (ITL is load-independent here)
CTX="${CTX:-1024}"                                # your CONTEXT_LENGTH / max_model_len

MODELS=(
  "meta-llama/Llama-2-13b-chat-hf" "meta-llama/Llama-3.1-8B-Instruct"
  "meta-llama/Llama-3.2-3B-Instruct" "mistralai/Mistral-7B-Instruct-v0.3"
  "microsoft/phi-4" "Qwen/Qwen2.5-3B-Instruct" "Qwen/Qwen2.5-0.5B-Instruct"
  "Qwen/Qwen2.5-7B-Instruct" "Qwen/Qwen3-14B" "deepseek-ai/deepseek-llm-7b-chat"
)

# module load cuda/12.x python/3.10   # TODO: your cluster modules

# --- Vidur setup (once) ---
if [ ! -d "$VIDUR_DIR/.git" ]; then git clone https://github.com/microsoft/vidur.git "$VIDUR_DIR"; fi
cd "$VIDUR_DIR"
if [ ! -d ".venv" ]; then
  python3.10 -m venv .venv; source .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt        # simulation deps (no torch)
  # --- PROFILER deps (GPU): torch + sarathi-serve. Your nodes run CUDA 13.0. ---
  # CRITICAL: sarathi-serve's custom CUDA kernels target CUDA 12.x and likely will
  # NOT build against CUDA 13. In order of preference:
  #   (a) module load a CUDA 12.x toolkit BEFORE building, e.g.  module load cuda/12.4
  #   (b) build/run inside Vidur's pinned container (see Vidur repo)
  #   (c) pip install torch --index-url https://download.pytorch.org/whl/cu124  (driver 580 is back-compatible)
  #       then install sarathi-serve per Vidur's environment-dev.yml
  echo "WARNING: build torch + sarathi-serve against a CUDA 12.x toolkit, NOT 13.0."
else
  source .venv/bin/activate
fi

# --- register the 10 WattGPU model configs (idempotent) ---
if ! grep -q "WattGPU dense models" vidur/config/model_config.py; then
  cat "$WATTGPU_DIR/vidur/wattgpu_model_configs.py" >> vidur/config/model_config.py
  echo "registered WattGPU model configs"
fi

# --- PROFILE each model on the GPU, place into data/profiling/compute/$DEVICE/<model>/ ---
POUT="$VIDUR_DIR/profiler_out"
for m in "${MODELS[@]}"; do
  echo "=== profiling $m on $DEVICE ==="
  python -m vidur.profiling.mlp.main       --models "$m" --num_gpus 1 \
      --num_tensor_parallel_workers 1 --max_tokens "$CTX" --output_dir "$POUT"
  python -m vidur.profiling.attention.main --models "$m" --num_gpus 1 \
      --num_tensor_parallel_workers 1 --max_model_len "$CTX" --max_seq_len "$CTX" --output_dir "$POUT"
  dest="$VIDUR_DIR/data/profiling/compute/$DEVICE/$m"; mkdir -p "$dest"
  cp "$(ls -dt "$POUT"/mlp/*/"$m"/mlp.csv | head -1)"             "$dest/mlp.csv"
  cp "$(ls -dt "$POUT"/attention/*/"$m"/attention.csv | head -1)" "$dest/attention.csv"
  echo "  -> $dest"
done
# CPU-overhead profile (once per device); tolerate absence
python -m vidur.profiling.cpu_overhead.main --num_gpus 1 --output_dir "$POUT" || \
  echo "cpu_overhead profiling skipped/failed (Vidur may fall back to defaults)"

# --- SIMULATE + fill predictions (CPU). Only profiled (device,model) run. ---
python "$WATTGPU_DIR/vidur/vidur_fill.py" \
    --csv "$CSV" --vidur-dir "$VIDUR_DIR" --scheduler vllm --mode fill

echo "Done for $DEVICE. Run again with DEVICE=<other> on the matching GPU for the second device."
