"""
vLLM server with temperature-based variation.

This is the fastest option (~100 calls/min) but least "Bayesian" as
diversity comes purely from temperature-based sampling.
"""

import os
import argparse
from typing import List, Optional
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

parser = argparse.ArgumentParser()
parser.add_argument('--host', type=str, default="0.0.0.0")
parser.add_argument('--port', type=int, default=8002)
parser.add_argument('--model_name', type=str, default="Qwen/Qwen2.5-7B-Instruct")
parser.add_argument('--tensor_parallel_size', type=int, default=1)
parser.add_argument('--gpu_memory_utilization', type=float, default=0.85)
parser.add_argument('--default_temperature', type=float, default=0.7)
args = parser.parse_args()

# Try to import vLLM
try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    print("vLLM not available. Install with: pip install vllm")

app = FastAPI(
    title="vLLM Temperature Server",
    description="High-throughput inference with temperature-based sampling",
    version="1.0.0"
)

llm: Optional['LLM'] = None


class GenerateRequest(BaseModel):
    """Generation request."""
    prompt: str
    max_tokens: int = Field(default=256)
    num_samples: int = Field(default=1)
    temperature: float = Field(default=0.7)
    top_p: float = Field(default=0.95)
    top_k: int = Field(default=50)
    presence_penalty: float = Field(default=0.0)
    frequency_penalty: float = Field(default=0.0)


class GenerateResponse(BaseModel):
    """Generation response."""
    responses: List[str]
    num_unique: int
    diversity_ratio: float


class BatchRequest(BaseModel):
    """Batch request."""
    prompts: List[str]
    max_tokens: int = Field(default=256)
    num_samples_per_prompt: int = Field(default=5)
    temperature: float = Field(default=0.7)
    top_p: float = Field(default=0.95)


class BatchResponse(BaseModel):
    """Batch response."""
    results: List[GenerateResponse]


class TemperatureExperimentRequest(BaseModel):
    """Request for temperature sweep experiment."""
    prompt: str
    temperatures: List[float] = Field(default=[0.3, 0.5, 0.7, 0.9, 1.0])
    samples_per_temp: int = Field(default=3)
    max_tokens: int = Field(default=256)


class TemperatureExperimentResponse(BaseModel):
    """Response for temperature experiment."""
    results: dict  # temp -> responses


@app.on_event("startup")
async def startup():
    """Initialize vLLM."""
    global llm
    
    if not VLLM_AVAILABLE:
        return
    
    print(f"Loading: {args.model_name}")
    llm = LLM(
        model=args.model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True
    )
    print("Model loaded")


@app.get("/health")
async def health():
    """Health check."""
    return {
        "status": "healthy" if llm else "no_vllm",
        "model": args.model_name,
        "vllm_available": VLLM_AVAILABLE
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    """Generate with temperature sampling."""
    if not llm:
        raise HTTPException(503, "Model not loaded")
    
    try:
        params = SamplingParams(
            n=request.num_samples,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k if request.top_k > 0 else -1,
            presence_penalty=request.presence_penalty,
            frequency_penalty=request.frequency_penalty
        )
        
        outputs = llm.generate([request.prompt], params)
        responses = [c.text for o in outputs for c in o.outputs]
        unique = set(responses)
        
        return GenerateResponse(
            responses=responses,
            num_unique=len(unique),
            diversity_ratio=len(unique) / len(responses) if responses else 0
        )
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/batch_generate", response_model=BatchResponse)
async def batch_generate(request: BatchRequest):
    """Batch generation."""
    if not llm:
        raise HTTPException(503, "Model not loaded")
    
    try:
        params = SamplingParams(
            n=request.num_samples_per_prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p
        )
        
        outputs = llm.generate(request.prompts, params)
        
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
        raise HTTPException(500, str(e))


@app.post("/temperature_experiment", response_model=TemperatureExperimentResponse)
async def temperature_experiment(request: TemperatureExperimentRequest):
    """
    Run temperature sweep experiment.
    
    Generates samples at multiple temperatures to analyze
    diversity vs quality tradeoff.
    """
    if not llm:
        raise HTTPException(503, "Model not loaded")
    
    try:
        results = {}
        
        for temp in request.temperatures:
            params = SamplingParams(
                n=request.samples_per_temp,
                max_tokens=request.max_tokens,
                temperature=temp,
                top_p=0.95
            )
            
            outputs = llm.generate([request.prompt], params)
            responses = [c.text for o in outputs for c in o.outputs]
            unique = set(responses)
            
            results[str(temp)] = {
                "responses": responses,
                "num_unique": len(unique),
                "diversity_ratio": len(unique) / len(responses) if responses else 0
            }
        
        return TemperatureExperimentResponse(results=results)
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/best_of_n")
async def best_of_n(
    prompt: str,
    n: int = 5,
    max_tokens: int = 256,
    temperature: float = 0.7,
    evaluator_prompt: Optional[str] = None
):
    """
    Best-of-N sampling with optional self-evaluation.
    
    Generates N samples and optionally uses the model itself
    to rank/select the best one.
    """
    if not llm:
        raise HTTPException(503, "Model not loaded")
    
    try:
        # Generate N samples
        params = SamplingParams(
            n=n,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95
        )
        
        outputs = llm.generate([prompt], params)
        responses = [c.text for o in outputs for c in o.outputs]
        
        # If evaluator prompt is provided, use model to rank
        best_response = responses[0]
        if evaluator_prompt and len(responses) > 1:
            # Create evaluation prompt
            eval_prompt = evaluator_prompt.format(
                prompt=prompt,
                responses="\n".join([f"{i+1}. {r}" for i, r in enumerate(responses)])
            )
            
            eval_params = SamplingParams(
                n=1,
                max_tokens=10,
                temperature=0.0
            )
            
            eval_outputs = llm.generate([eval_prompt], eval_params)
            eval_text = eval_outputs[0].outputs[0].text.strip()
            
            # Try to parse selected index
            try:
                idx = int(eval_text.split()[0]) - 1
                if 0 <= idx < len(responses):
                    best_response = responses[idx]
            except (ValueError, IndexError):
                pass
        
        return {
            "all_responses": responses,
            "best_response": best_response,
            "num_samples": len(responses),
            "num_unique": len(set(responses))
        }
    except Exception as e:
        raise HTTPException(500, str(e))


if __name__ == "__main__":
    if not VLLM_AVAILABLE:
        print("Error: vLLM required. Install: pip install vllm")
        exit(1)
    
    uvicorn.run(
        "vllm_noisy_server:app",
        host=args.host,
        port=args.port,
        workers=1
    )

