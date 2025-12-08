"""
NoisyQwen3 - Qwen3 model with normalization-layer noise injection for Bayesian-style sampling.

This implementation follows the NoisyLlama pattern but adapted for Qwen3 architecture.
Noise is injected into normalization layers to create diverse outputs while using greedy decoding.
"""

import os
import argparse
from enum import Enum
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.nn import Parameter
from typing import Optional, List, Tuple, Union
import copy

# Set CUDA devices before importing transformers
parser = argparse.ArgumentParser()
parser.add_argument('--weight_path', type=str, default=None)
parser.add_argument('--is_eval', type=bool, default=True)
parser.add_argument('--gpu_id', type=str, default="0")
parser.add_argument('--model_name', type=str, default="Qwen/Qwen2.5-7B-Instruct")
parser.add_argument('--sigma', type=float, default=0.016)
parser.add_argument('--num_samples', type=int, default=5)
args, _ = parser.parse_known_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from transformers import Qwen2ForCausalLM, Qwen2Config

# Configuration
CHOSEN_LAYERS = list(range(0, 32))  # All layers by default
weight_dtype = torch.bfloat16


class NoisyRMSNorm(nn.Module):
    """RMSNorm with optional noise injection for Bayesian sampling."""
    
    def __init__(self, original_norm: nn.Module, layer_idx: int, sigma: float = 0.016):
        super().__init__()
        self.original_norm = original_norm
        self.layer_idx = layer_idx
        self.sigma = sigma
        self.noise_enabled = True
        self.bias_vector = None  # Will be set externally for deterministic noise
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Apply original normalization
        output = self.original_norm(hidden_states)
        
        # Inject noise if enabled
        if self.noise_enabled and self.training is False:
            if self.bias_vector is not None:
                # Use pre-generated bias vector for deterministic sampling
                noise = self.bias_vector.to(output.device, output.dtype)
                # Broadcast noise across sequence length
                if noise.dim() == 1:
                    noise = noise.unsqueeze(0).unsqueeze(0)
                output = output + noise
            else:
                # Generate random noise
                noise = torch.randn_like(output) * self.sigma
                output = output + noise
        
        return output


class NoisyQwen3(Qwen2ForCausalLM):
    """
    Qwen3 model with normalization-layer noise injection for Bayesian-style sampling.
    
    This allows generating diverse outputs while using greedy decoding (temperature=0),
    with all diversity coming from the learned noise distribution in normalization layers.
    """
    
    def __init__(self, config: Qwen2Config, **kwargs):
        super().__init__(config)
        self.noise_std = kwargs.get('noise_std', 0.016)
        self.hidden_dimension = config.hidden_size
        self.noisy_layers = []
        self.noisy_bias_matrix = None
        self._chosen_layers = []
        
    def apply_noisy_bias_matrix(self, layers: List[int], sigma: float = 0.016):
        """
        Apply noise injection to specified normalization layers.
        
        Args:
            layers: List of layer indices to apply noise to
            sigma: Standard deviation of the noise
        """
        self._chosen_layers = layers
        self.noisy_layers = []
        
        # Create learnable bias matrix for all chosen layers
        num_layers = len(layers)
        self.noisy_bias_matrix = nn.Parameter(
            torch.zeros(num_layers * 2, self.hidden_dimension)  # *2 for input_layernorm and post_attention_layernorm
        )
        
        # Wrap normalization layers
        for idx, layer_idx in enumerate(layers):
            if layer_idx < len(self.model.layers):
                layer = self.model.layers[layer_idx]
                
                # Wrap input_layernorm
                if hasattr(layer, 'input_layernorm'):
                    noisy_norm = NoisyRMSNorm(layer.input_layernorm, layer_idx, sigma)
                    layer.input_layernorm = noisy_norm
                    self.noisy_layers.append(noisy_norm)
                
                # Wrap post_attention_layernorm
                if hasattr(layer, 'post_attention_layernorm'):
                    noisy_norm = NoisyRMSNorm(layer.post_attention_layernorm, layer_idx, sigma)
                    layer.post_attention_layernorm = noisy_norm
                    self.noisy_layers.append(noisy_norm)
        
        print(f"Applied noise to {len(self.noisy_layers)} normalization layers across {len(layers)} transformer layers")
    
    def generate_bias_vectors(self, n: int = 5) -> torch.Tensor:
        """
        Generate n independent bias vectors for sampling.
        
        Args:
            n: Number of bias vectors to generate
            
        Returns:
            Tensor of shape (n, num_noisy_layers, hidden_dim)
        """
        num_noisy_layers = len(self.noisy_layers)
        # Sample from learned distribution (mu, sigma parameterization)
        if self.noisy_bias_matrix is not None:
            mu = self.noisy_bias_matrix[:num_noisy_layers]
            log_sigma = self.noisy_bias_matrix[num_noisy_layers:]
            sigma = torch.exp(log_sigma).clamp(min=1e-6, max=1.0)
            
            # Sample n vectors
            bias_vectors = []
            for _ in range(n):
                eps = torch.randn_like(mu)
                bias = mu + sigma * eps
                bias_vectors.append(bias)
            
            return torch.stack(bias_vectors, dim=0)
        else:
            # Fallback to random noise
            return torch.randn(n, num_noisy_layers, self.hidden_dimension) * self.noise_std
    
    def set_bias_vectors(self, bias_vectors: torch.Tensor, batch_idx: int = 0):
        """
        Set bias vectors for all noisy layers.
        
        Args:
            bias_vectors: Tensor of shape (num_noisy_layers, hidden_dim) or (batch, num_noisy_layers, hidden_dim)
            batch_idx: Which batch index to use if bias_vectors has batch dimension
        """
        if bias_vectors.dim() == 3:
            bias_vectors = bias_vectors[batch_idx]
        
        for idx, noisy_layer in enumerate(self.noisy_layers):
            if idx < bias_vectors.shape[0]:
                noisy_layer.bias_vector = bias_vectors[idx]
    
    def clear_bias_vectors(self):
        """Clear all bias vectors (revert to random noise)."""
        for noisy_layer in self.noisy_layers:
            noisy_layer.bias_vector = None
    
    def enable_noise(self, enabled: bool = True):
        """Enable or disable noise injection."""
        for noisy_layer in self.noisy_layers:
            noisy_layer.noise_enabled = enabled
    
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        bias_vectors: Optional[torch.Tensor] = None,
        include_noise: bool = True,
        **kwargs
    ):
        """
        Generate with optional bias vector injection.
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            bias_vectors: Pre-generated bias vectors (batch, num_layers, hidden_dim)
            include_noise: Whether to include noise during generation
            **kwargs: Additional arguments for generate()
        """
        self.enable_noise(include_noise)
        
        if bias_vectors is not None and bias_vectors.shape[0] == input_ids.shape[0]:
            # Generate each sample with its own bias vector
            outputs = []
            for i in range(input_ids.shape[0]):
                self.set_bias_vectors(bias_vectors, batch_idx=i)
                single_input = input_ids[i:i+1]
                single_mask = attention_mask[i:i+1] if attention_mask is not None else None
                
                output = super().generate(
                    input_ids=single_input,
                    attention_mask=single_mask,
                    **kwargs
                )
                outputs.append(output)
            
            # Pad and concatenate outputs
            max_len = max(o.shape[1] for o in outputs)
            padded_outputs = []
            for o in outputs:
                if o.shape[1] < max_len:
                    padding = torch.full(
                        (o.shape[0], max_len - o.shape[1]),
                        self.config.pad_token_id or 0,
                        device=o.device,
                        dtype=o.dtype
                    )
                    o = torch.cat([o, padding], dim=1)
                padded_outputs.append(o)
            
            result = torch.cat(padded_outputs, dim=0)
            self.clear_bias_vectors()
            
            # Return in expected format
            if kwargs.get('return_dict_in_generate', False):
                from transformers.generation.utils import GenerateDecoderOnlyOutput
                return GenerateDecoderOnlyOutput(sequences=result)
            return result
        else:
            return super().generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **kwargs
            )
    
    def save_noise_parameters(self, save_directory: str):
        """Save noise parameters to directory."""
        os.makedirs(save_directory, exist_ok=True)
        if self.noisy_bias_matrix is not None:
            torch.save(
                self.noisy_bias_matrix,
                os.path.join(save_directory, "noisy_bias_matrix.pt")
            )
    
    def load_noise_parameters(self, load_directory: str):
        """Load noise parameters from directory."""
        path = os.path.join(load_directory, "noisy_bias_matrix.pt")
        if os.path.exists(path):
            self.noisy_bias_matrix = nn.Parameter(torch.load(path))
            print(f"Loaded noise parameters from {path}")


def create_noisy_qwen3(
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    layers: Optional[List[int]] = None,
    sigma: float = 0.016
) -> Tuple[NoisyQwen3, AutoTokenizer]:
    """
    Factory function to create a NoisyQwen3 model.
    
    Args:
        model_name: HuggingFace model name or path
        device: Device to load model on
        dtype: Model dtype
        layers: List of layers to apply noise to (default: all)
        sigma: Noise standard deviation
        
    Returns:
        Tuple of (model, tokenizer)
    """
    config = AutoConfig.from_pretrained(model_name)
    
    if layers is None:
        layers = list(range(config.num_hidden_layers))
    
    model = NoisyQwen3.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device
    )
    model.apply_noisy_bias_matrix(layers=layers, sigma=sigma)
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer


# Testing code
if __name__ == "__main__":
    print("Testing NoisyQwen3...")
    
    model_name = args.model_name
    device = f"cuda:{args.gpu_id.split(',')[0].strip()}"
    
    print(f"Loading model: {model_name}")
    model, tokenizer = create_noisy_qwen3(
        model_name=model_name,
        device=device,
        layers=CHOSEN_LAYERS[:min(len(CHOSEN_LAYERS), 28)],  # Qwen2.5-7B has 28 layers
        sigma=args.sigma
    )
    
    if args.is_eval:
        model.noisy_bias_matrix.requires_grad_(False)
        
        # Test generation with different bias vectors
        prompt = "What is the capital of France?"
        num_samples = args.num_samples
        
        print(f"\nGenerating {num_samples} responses for: '{prompt}'")
        
        # Prepare inputs
        inputs = tokenizer([prompt] * num_samples, return_tensors='pt', padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate bias vectors
        bias_vectors = model.generate_bias_vectors(n=num_samples).to(device)
        
        # Generate with noise
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False,  # Greedy decoding
                return_dict_in_generate=True,
                bias_vectors=bias_vectors,
                include_noise=True
            )
        
        # Decode responses
        responses = []
        for idx, seq in enumerate(outputs.sequences):
            response = seq[inputs['input_ids'][idx].shape[0]:]
            decoded = tokenizer.decode(response, skip_special_tokens=True)
            responses.append(decoded)
            print(f"\nResponse {idx + 1}: {decoded}")
        
        # Check diversity
        unique_responses = set(responses)
        print(f"\n{'='*50}")
        print(f"Generated {len(unique_responses)} unique responses out of {num_samples}")
        print(f"Diversity ratio: {len(unique_responses)/num_samples:.2%}")

