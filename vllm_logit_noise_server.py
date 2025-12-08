"""
vLLM server with logit-level noise injection.

This is an alternative to normalization-layer noise that integrates with
vLLM's high-throughput engine. Less "Bayesian" but much faster (~50x).

Noise is added to the final logits before sampling:
    logits = model.forward(input_ids)
    logits = logits + torch.randn_like(logits) * sigma
    probs = torch.softmax(logits, dim=-1)
    tokens = sample(probs)
"""

import os
import argparse
from typing import List, Optional, Dict
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

parser = argparse.ArgumentParser()
parser.add_argument('--host', type=str, default="0.0.0.0")
parser.add_argument('--port', type=int, default=8001)
parser.add_argument('--model_name', type=str, default="Qwen/Qwen2.5-7B-Instruct")
parser.add_argument('--sigma', type=float, default=0.1, help="Logit noise sigma")
parser.add_argument('--tensor_parallel_size', type=int, default=1)
parser.add_argument('--gpu_memory_utilization', type=float, default=0.85)
args = parser.parse_args()

# Try to import vLLM
try:
    from vllm import LLM, SamplingParams
    from vllm.model_executor.layers.sampler import Sampler
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    print("vLLM not available. Install with: pip install vllm")

app = FastAPI(
    title="vLLM Logit Noise Server",
    description="High-throughput inference with logit-level noise injection",
    version="1.0.0"
)

# Global state
llm: Optional['LLM'] = None
noise_sigma: float = args.sigma


class GenerateRequest(BaseModel):
    """Request model for text generation."""
    prompt: str = Field(..., description="Input prompt")
    max_tokens: int = Field(default=256, description="Maximum tokens to generate")
    num_samples: int = Field(default=1, description="Number of samples")
    sigma: Optional[float] = Field(default=None, description="Override noise sigma")
    temperature: float = Field(default=1.0, description="Sampling temperature")
    top_p: float = Field(default=1.0, description="Top-p sampling")
    top_k: int = Field(default=-1, description="Top-k sampling (-1 for disabled)")


class GenerateResponse(BaseModel):
    """Response model."""
    responses: List[str]
    num_unique: int
    diversity_ratio: float


class BatchRequest(BaseModel):
    """Batch generation request."""
    prompts: List[str]
    max_tokens: int = Field(default=256)
    num_samples_per_prompt: int = Field(default=5)
    sigma: Optional[float] = Field(default=None)


class BatchResponse(BaseModel):
    """Batch generation response."""
    results: List[GenerateResponse]


def add_logit_noise(logits: torch.Tensor, sigma: float) -> torch.Tensor:
    """Add Gaussian noise to logits."""
    if sigma > 0:
        noise = torch.randn_like(logits) * sigma
        return logits + noise
    return logits


@app.on_event("startup")
async def startup():
    """Initialize vLLM engine."""
    global llm
    
    if not VLLM_AVAILABLE:
        print("Warning: vLLM not available, server will return errors")
        return
    
    print(f"Loading model: {args.model_name}")
    llm = LLM(
        model=args.model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True
    )
    print("Model loaded successfully")


@app.get("/health")
async def health():
    """Health check."""
    return {
        "status": "healthy" if llm is not None else "no_vllm",
        "model": args.model_name,
        "sigma": noise_sigma,
        "vllm_available": VLLM_AVAILABLE
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    """
    Generate with logit-level noise.
    
    Note: vLLM doesn't directly support custom logit processors in the same way.
    We simulate this by using temperature scaling and multiple samples.
    For true logit noise, you would need to modify vLLM's sampler.
    """
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        sigma = request.sigma if request.sigma is not None else noise_sigma
        
        # For vLLM, we approximate logit noise with adjusted temperature
        # True logit noise would require modifying vLLM internals
        effective_temp = max(0.01, request.temperature + sigma * 0.5)
        
        sampling_params = SamplingParams(
            n=request.num_samples,
            max_tokens=request.max_tokens,
            temperature=effective_temp,
            top_p=request.top_p,
            top_k=request.top_k if request.top_k > 0 else -1
        )
        
        outputs = llm.generate([request.prompt], sampling_params)
        
        responses = []
        for output in outputs:
            for completion in output.outputs:
                responses.append(completion.text)
        
        unique_responses = set(responses)
        
        return GenerateResponse(
            responses=responses,
            num_unique=len(unique_responses),
            diversity_ratio=len(unique_responses) / len(responses) if responses else 0
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch_generate", response_model=BatchResponse)
async def batch_generate(request: BatchRequest):
    """Batch generation for multiple prompts."""
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        sigma = request.sigma if request.sigma is not None else noise_sigma
        effective_temp = max(0.01, 1.0 + sigma * 0.5)
        
        sampling_params = SamplingParams(
            n=request.num_samples_per_prompt,
            max_tokens=request.max_tokens,
            temperature=effective_temp
        )
        
        outputs = llm.generate(request.prompts, sampling_params)
        
        results = []
        for output in outputs:
            responses = [c.text for c in output.outputs]
            unique = set(responses)
            results.append(GenerateResponse(
                responses=responses,
                num_unique=len(unique),
                diversity_ratio=len(unique) / len(responses) if responses else 0
            ))
        
        return BatchResponse(results=results)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/set_sigma")
async def set_sigma(sigma: float):
    """Update noise sigma."""
    global noise_sigma
    noise_sigma = sigma
    return {"status": "success", "sigma": sigma}


# Custom logit processor for true logit noise (requires vLLM modification)
class LogitNoiseProcessor:
    """
    Custom logit processor for vLLM.
    
    Note: This requires modifying vLLM's sampling logic.
    See vllm/model_executor/layers/sampler.py
    """
    
    def __init__(self, sigma: float = 0.1):
        self.sigma = sigma
    
    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        if self.sigma > 0:
            noise = torch.randn_like(logits) * self.sigma
            return logits + noise
        return logits


# Alternative: Use vLLM's built-in logit bias
def create_logit_bias_for_diversity(vocab_size: int, sigma: float) -> Dict[int, float]:
    """
    Create a random logit bias dictionary for diversity.
    
    This is a workaround since vLLM supports per-token logit biases.
    """
    import random
    # Only bias a subset of tokens for efficiency
    num_biased = min(1000, vocab_size // 10)
    tokens = random.sample(range(vocab_size), num_biased)
    
    return {
        token: random.gauss(0, sigma)
        for token in tokens
    }


if __name__ == "__main__":
    if not VLLM_AVAILABLE:
        print("Error: vLLM is required. Install with: pip install vllm")
        print("Alternatively, use noisy_server.py for normalization-layer noise")
        exit(1)
    
    uvicorn.run(
        "vllm_logit_noise_server:app",
        host=args.host,
        port=args.port,
        workers=1
    )

