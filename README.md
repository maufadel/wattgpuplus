# WattGPU+: Estimating the Energy of LLM Inference Services on Unmeasured GPUs

Code and data of the paper *Estimating the Energy of LLM Inference Services on Unmeasured GPUs* (under review).
`WattGPU_plus_server_paper.ipynb` reproduces every table and figure of the paper, in the order they appear in the paper.

## Setup

```bash
uv venv --python 3.12 .venv && uv pip install -r requirements.txt   # or: python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/jupyter lab WattGPU_plus_server_paper.ipynb
```

Running all cells takes about 1 hour on an Apple GPU (MPS) and longer on CPU. TabPFN predictions are cached in
`.cache/wattgpu_notebook`, so later runs take a few minutes. Figures are written to `figures/`
(`figures/make_load_figure.py` redraws Figure 3 from the predictions the notebook saves).

Two downloads happen on first use:
- **TabPFN v3.5 weights** (Prior Labs, Hugging Face). Their license does not allow commercial use; the XGBoost models
  in the notebook are a fully open alternative.
- **ML.ENERGY benchmark v3** (Section 5.6), a gated Hugging Face dataset: accept its terms at
  https://huggingface.co/datasets/ml-energy/benchmark-v3, then run `hf auth login`. It is saved to `data/mlenergy/`
  and is not redistributed here.

## Data (`data/`)

| File | Content |
|---|---|
| `wattcounts_runs.csv` | Runs on the 8 server GPUs and 60 LLMs, one row per run, offline and server scenarios (Section 5.1). 50 LLMs come from the Watt Counts benchmark measurements; the 10 quantized LLMs (AWQ, w4a16, MXFP4) are new measurements of this paper, taken with the same benchmark |
| `load_tests.csv` | New load tests of Llama 3.1 8B and Llama 3.2 3B on 7 GPUs at 0.017 to 240 requests per second, one row per run (`load_test`: `rerun 2026-10` or `2025`) |
| `gpu_specs.csv` | GPU specifications from the manufacturer datasheets, as collected by the TechPowerUp GPU database, indexed by the `nvidia-smi` name; the H100 is the H100 NVL 94 GB |
| `llm_features.csv` | LLM features from the Hugging Face model configurations, indexed by model ID |
| `genz_predictions.csv`, `genz_itl_by_batch.csv`, `genz_mlenergy.csv` | Predictions of the GenZ baseline |
| `azure_conv_2024_per_minute.csv` | Azure LLM inference trace 2024 (conversation, 12-18 May 2024) from the [Azure Public Dataset](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md) (Microsoft; Stojkovic et al., DynamoLLM, HPCA 2025), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modified: we aggregated the requests and tokens per minute |
| `cloud_region_carbon.csv` | Google Cloud 2025 grid carbon intensity of five regions, from Google's published region data |

Per-run targets in `wattcounts_runs.csv` and `load_tests.csv`, computed from the raw measurement traces:

| Column | Definition |
|---|---|
| `power_mean_w` | Mean GPU power over the run |
| `power_p95_w` | 95th percentile of the power trace (target for offline runs) |
| `power_p5_w` | 5th percentile of the power trace (idle power, Figure 1) |
| `itl_mean_s` | Server runs: mean over requests of (end-to-end latency - TTFT) / (output tokens - 1) |
| `e2e_latency_mean_s`, `e2e_latency_max_s` | Mean and maximum end-to-end request latency |

The other columns are the run configuration and the totals reported by the benchmark (e.g. `lambda_qps`,
`generation_tokens_total`, `processed_queries`, `measurement_duration`).

`wattcounts_runs.csv` excludes runs that generated no tokens, the A100 PCIe, H100 PCIe and consumer RTX GPUs, and the
Falcon Mamba models. The raw power and latency traces will be released with the Watt Counts dataset.

## License

Code: Apache License 2.0 (`LICENSE`). Data in `data/` produced by the authors (the run, load-test, feature and GenZ
files): CC BY 4.0. The Azure trace remains under CC BY 4.0 (Microsoft) and the Google Cloud carbon intensities under the terms of their
source. `genz_mlenergy.csv` holds our GenZ predictions for the ML.ENERGY run configurations; no ML.ENERGY measurements
are included.
