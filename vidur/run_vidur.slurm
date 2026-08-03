#!/bin/bash
# =============================================================================
# Profile + simulate the WattGPU+ dense models with Vidur, matched to the
# sw-energy-benchmark setting (SQuAD prompts, max_tokens=256, ctx=1024).
# Fills data/vidur_predictions.csv with Vidur SERVER-ITL predictions.
#
# Env: conda (your cluster has conda; no apptainer/module CUDA toolkit). We build
# sarathi-serve's CUDA kernels against a conda-provided CUDA 12.3 toolkit, for
# BOTH A100 (sm80) and H100 (sm90), in a PERSISTENT env reused by both jobs.
#
# Submit once per GPU node (DEVICE auto-detected from nvidia-smi):
#   sbatch --partition=gpu --nodelist=<A100_NODE> vidur/run_vidur.slurm
#   sbatch --partition=gpu --nodelist=<H100_NODE> vidur/run_vidur.slurm
# =============================================================================
#SBATCH --time=720
#SBATCH --job-name=vidur-profile-sim
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --account=init
#SBATCH --gres=gpu:1
#SBATCH --output=log/%j_%N__vidur.out
#SBATCH --error=log/%j_%N__vidur.err
set -euo pipefail

WATTGPU_DIR="${WATTGPU_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
VIDUR_DIR="${VIDUR_DIR:-$HOME/vidur}"
SARATHI_DIR="${SARATHI_DIR:-$HOME/sarathi-serve}"
ENV_PREFIX="${ENV_PREFIX:-$HOME/vidur-env}"       # persistent conda env (built once, reused)
CSV="$WATTGPU_DIR/data/vidur_predictions.csv"
CUDA_VER="${CUDA_VER:-12.3.2}"                     # sarathi tested with CUDA 12.3
mkdir -p "$WATTGPU_DIR/log"

# --- benchmark-matched config (from sw-energy-benchmark) ---
export PREFILL_TOKENS="${PREFILL_TOKENS:-16}"     # SQuAD question median ~15 tok
export DECODE_TOKENS="${DECODE_TOKENS:-256}"      # SamplingParams max_tokens=256
export NUM_REQUESTS="${NUM_REQUESTS:-128}"
export BATCH_CAP="${BATCH_CAP:-256}"              # vLLM default --max-num-seqs
export MAX_TOKENS_IN_BATCH="${MAX_TOKENS_IN_BATCH:-2048}"
export BLOCK_SIZE="${BLOCK_SIZE:-16}"
export VIDUR_SCENARIOS="${VIDUR_SCENARIOS:-server_low}"   # ITL is load-independent here
CTX="${CTX:-1024}"

# --- auto-detect the device from the GPU we landed on ---
command -v nvidia-smi >/dev/null || { echo "no nvidia-smi -> not a GPU node"; exit 1; }
GPU_NAME=$(nvidia-smi --query-gpu=gpu_name --format=csv,noheader,nounits | head -n1)
case "$GPU_NAME" in
  *A100*) DEVICE=a100 ;;
  *H100*) DEVICE=h100 ;;
  *) echo "Unsupported GPU '$GPU_NAME' (need A100/H100); target one with --nodelist."; exit 1 ;;
esac
echo "[$(date)] GPU='$GPU_NAME' -> DEVICE=$DEVICE"

# --- conda env: python 3.11 + CUDA toolkit + torch + sarathi-serve + vidur (built once) ---
CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"

if [ ! -d "$ENV_PREFIX" ]; then
  echo "[$(date)] building conda env $ENV_PREFIX (one-time; compiles sarathi kernels ~10-30 min)"
  conda create -y -p "$ENV_PREFIX" python=3.11
  conda activate "$ENV_PREFIX"
  # CUDA toolkit -> provides nvcc for building sarathi. If this exact pin is missing,
  # try:  conda install -y -c "nvidia/label/cuda-$CUDA_VER" cuda-toolkit
  conda install -y -c nvidia "cuda-toolkit=$CUDA_VER"
  export CUDA_HOME="$CONDA_PREFIX"
  export PATH="$CUDA_HOME/bin:$PATH"
  # torch (cu121 wheels run on your 13.0 driver via back-compat). Let sarathi re-pin
  # torch if its setup.py requires a specific version.
  pip install torch --index-url https://download.pytorch.org/whl/cu121
  # sarathi-serve: compile kernels for BOTH A100 (8.0) and H100 (9.0)
  [ -d "$SARATHI_DIR/.git" ] || git clone https://github.com/microsoft/sarathi-serve.git "$SARATHI_DIR"
  TORCH_CUDA_ARCH_LIST="8.0;9.0" pip install -e "$SARATHI_DIR"
  # vidur (simulator + profiler entry points)
  [ -d "$VIDUR_DIR/.git" ] || git clone https://github.com/microsoft/vidur.git "$VIDUR_DIR"
  pip install -r "$VIDUR_DIR/requirements.txt"
  pip install -e "$VIDUR_DIR"
else
  conda activate "$ENV_PREFIX"
  export CUDA_HOME="$CONDA_PREFIX"; export PATH="$CUDA_HOME/bin:$PATH"
fi
cd "$VIDUR_DIR"
python -c "import sarathi, vidur; print('sarathi+vidur import OK')"

# --- register the WattGPU+ model configs (idempotent) ---
grep -q "WattGPU dense models" vidur/config/model_config.py || \
  cat "$WATTGPU_DIR/vidur/wattgpu_model_configs.py" >> vidur/config/model_config.py

# --- profile each model on the GPU, place into data/profiling/compute/$DEVICE/<model>/ ---
MODELS=(
  "meta-llama/Llama-2-13b-chat-hf" "meta-llama/Llama-3.1-8B-Instruct"
  "meta-llama/Llama-3.2-3B-Instruct" "mistralai/Mistral-7B-Instruct-v0.3"
  "microsoft/phi-4" "Qwen/Qwen2.5-3B-Instruct" "Qwen/Qwen2.5-0.5B-Instruct"
  "Qwen/Qwen2.5-7B-Instruct" "Qwen/Qwen3-14B" "deepseek-ai/deepseek-llm-7b-chat"
)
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
done
python -m vidur.profiling.cpu_overhead.main --num_gpus 1 --output_dir "$POUT" || \
  echo "cpu_overhead profiling skipped (Vidur may fall back to defaults)"

# --- simulate + fill (CPU). Only profiled (device,model) run. ---
python "$WATTGPU_DIR/vidur/vidur_fill.py" \
    --csv "$CSV" --vidur-dir "$VIDUR_DIR" --scheduler vllm --mode fill

echo "[$(date)] Done for $DEVICE. Run again targeting the other GPU node (env is reused)."
