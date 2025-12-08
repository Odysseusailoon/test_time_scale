# Bayesian LLM Sampling via Bias Tuning

Implementation of normalization-layer noise injection for Bayesian-style sampling with Qwen3 models.

## Overview

This project implements three approaches to generating diverse outputs from LLMs:

1. **NoisyQwen3** (normalization-layer noise): Injects learned noise into normalization layers. Most "Bayesian" but slowest (~1 call/min).

2. **vLLM + Logit Noise**: Perturbs final logits before sampling. Medium Bayesian flavor, ~50 calls/min.

3. **vLLM + Temperature**: Standard temperature-based sampling. Least Bayesian, fastest ~100 calls/min.

## Files

| File | Description |
|------|-------------|
| `noisy_qwen3.py` | NoisyQwen3 model class with normalization-layer noise |
| `noisy_server.py` | FastAPI server for NoisyQwen3 (port 8000) |
| `run_experiment.py` | SWE-Bench experiment runner |
| `vllm_logit_noise_server.py` | vLLM server with logit noise (port 8001) |
| `vllm_noisy_server.py` | vLLM server with temperature (port 8002) |

## Quick Start

### Installation

```bash
pip install -r requirements.txt
# For vLLM servers (optional):
pip install vllm
```

### Option A: NoisyQwen3 Server (True Bayesian Noise)

```bash
# Start server
python noisy_server.py --model_name Qwen/Qwen2.5-7B-Instruct --gpu_id 0,1

# Test
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is the capital of France?", "num_samples": 5}'
```

### Option B: vLLM with Logit Noise (~50x faster)

```bash
python vllm_logit_noise_server.py --model_name Qwen/Qwen2.5-7B-Instruct --sigma 0.1
```

### Option C: vLLM with Temperature (~100x faster)

```bash
python vllm_noisy_server.py --model_name Qwen/Qwen2.5-7B-Instruct --default_temperature 0.7
```

## Running Experiments

```bash
# Best-of-N sampling experiment
python run_experiment.py \
  --server_url http://localhost:8000 \
  --num_samples 5 \
  --max_questions 10 \
  --output_dir ./results
```

## API Endpoints

### `/generate` (POST)
```json
{
  "prompt": "Your prompt here",
  "max_new_tokens": 256,
  "num_samples": 5,
  "include_noise": true,
  "temperature": 0.0
}
```

### `/batch_generate` (POST)
```json
{
  "prompts": ["prompt1", "prompt2"],
  "num_samples_per_prompt": 5
}
```

### `/health` (GET)
Returns server status and model info.

## Key Concept

With `temperature=0` and `include_noise=true`, all diversity comes from the learned noise distribution in normalization layers rather than sampling temperature. Each bias vector produces a deterministic (greedy) output, enabling Best-of-N selection where a test passes if at least one of N outputs is correct.
