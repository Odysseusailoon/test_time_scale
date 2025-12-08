"""
SWE-Bench experiment runner for NoisyQwen3.

Runs Best-of-N sampling experiments using the NoisyQwen3 server.
For each question, samples N independent bias vectors and marks the test
as passing if at least one output produces the correct result.
"""

import os
import json
import time
import argparse
import requests
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd


@dataclass
class ExperimentConfig:
    """Configuration for SWE-Bench experiment."""
    server_url: str = "http://localhost:8000"
    num_samples: int = 5  # N for Best-of-N
    max_new_tokens: int = 2048
    include_noise: bool = True
    timeout: int = 300  # 5 minutes per request
    output_dir: str = "./results"
    max_questions: Optional[int] = None  # Limit for testing


@dataclass
class QuestionResult:
    """Result for a single question."""
    question_id: str
    prompt: str
    responses: List[str]
    num_unique: int
    diversity_ratio: float
    passed: bool  # At least one correct
    correct_indices: List[int]
    time_seconds: float


class SWEBenchRunner:
    """Runner for SWE-Bench experiments with NoisyQwen3."""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.results: List[QuestionResult] = []
    
    def check_server_health(self) -> bool:
        """Check if the server is healthy."""
        try:
            response = requests.get(
                f"{self.config.server_url}/health",
                timeout=10
            )
            data = response.json()
            return data.get("model_loaded", False)
        except Exception as e:
            print(f"Server health check failed: {e}")
            return False
    
    def generate_samples(self, prompt: str) -> Tuple[List[str], int, float]:
        """Generate N samples for a prompt."""
        try:
            response = requests.post(
                f"{self.config.server_url}/generate",
                json={
                    "prompt": prompt,
                    "max_new_tokens": self.config.max_new_tokens,
                    "num_samples": self.config.num_samples,
                    "include_noise": self.config.include_noise,
                    "temperature": 0.0  # Greedy decoding
                },
                timeout=self.config.timeout
            )
            response.raise_for_status()
            data = response.json()
            return (
                data["responses"],
                data["num_unique"],
                data["diversity_ratio"]
            )
        except Exception as e:
            print(f"Generation failed: {e}")
            return [], 0, 0.0
    
    def evaluate_response(
        self,
        response: str,
        expected: str,
        evaluator: Optional[callable] = None
    ) -> bool:
        """
        Evaluate if a response is correct.
        
        Override this method for custom evaluation logic.
        """
        if evaluator is not None:
            return evaluator(response, expected)
        
        # Default: exact match (case-insensitive, stripped)
        return response.strip().lower() == expected.strip().lower()
    
    def run_question(
        self,
        question_id: str,
        prompt: str,
        expected: str,
        evaluator: Optional[callable] = None
    ) -> QuestionResult:
        """Run experiment for a single question."""
        start_time = time.time()
        
        responses, num_unique, diversity_ratio = self.generate_samples(prompt)
        
        # Evaluate each response
        correct_indices = []
        for idx, response in enumerate(responses):
            if self.evaluate_response(response, expected, evaluator):
                correct_indices.append(idx)
        
        elapsed = time.time() - start_time
        
        return QuestionResult(
            question_id=question_id,
            prompt=prompt,
            responses=responses,
            num_unique=num_unique,
            diversity_ratio=diversity_ratio,
            passed=len(correct_indices) > 0,
            correct_indices=correct_indices,
            time_seconds=elapsed
        )
    
    def run_experiments(
        self,
        questions: List[Dict],
        evaluator: Optional[callable] = None
    ) -> Dict:
        """
        Run experiments on a list of questions.
        
        Args:
            questions: List of dicts with keys: id, prompt, expected
            evaluator: Optional custom evaluation function
            
        Returns:
            Summary statistics
        """
        if not self.check_server_health():
            raise RuntimeError("Server is not healthy")
        
        # Limit questions if configured
        if self.config.max_questions:
            questions = questions[:self.config.max_questions]
        
        print(f"Running experiments on {len(questions)} questions")
        print(f"Samples per question: {self.config.num_samples}")
        print(f"Noise enabled: {self.config.include_noise}")
        
        self.results = []
        
        for question in tqdm(questions, desc="Processing questions"):
            result = self.run_question(
                question_id=question["id"],
                prompt=question["prompt"],
                expected=question["expected"],
                evaluator=evaluator
            )
            self.results.append(result)
            
            # Print progress
            if result.passed:
                print(f"✓ {question['id']}: PASSED ({len(result.correct_indices)}/{self.config.num_samples} correct)")
            else:
                print(f"✗ {question['id']}: FAILED (0/{self.config.num_samples} correct)")
        
        return self.compute_summary()
    
    def compute_summary(self) -> Dict:
        """Compute summary statistics from results."""
        if not self.results:
            return {}
        
        num_passed = sum(1 for r in self.results if r.passed)
        total = len(self.results)
        
        avg_diversity = sum(r.diversity_ratio for r in self.results) / total
        avg_time = sum(r.time_seconds for r in self.results) / total
        total_time = sum(r.time_seconds for r in self.results)
        
        return {
            "total_questions": total,
            "passed": num_passed,
            "failed": total - num_passed,
            "pass_rate": num_passed / total,
            "samples_per_question": self.config.num_samples,
            "avg_diversity_ratio": avg_diversity,
            "avg_time_per_question": avg_time,
            "total_time_seconds": total_time,
            "noise_enabled": self.config.include_noise
        }
    
    def save_results(self, filename: Optional[str] = None):
        """Save results to JSON file."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        if filename is None:
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            filename = f"results_{timestamp}.json"
        
        filepath = os.path.join(self.config.output_dir, filename)
        
        data = {
            "config": {
                "server_url": self.config.server_url,
                "num_samples": self.config.num_samples,
                "max_new_tokens": self.config.max_new_tokens,
                "include_noise": self.config.include_noise
            },
            "summary": self.compute_summary(),
            "results": [
                {
                    "question_id": r.question_id,
                    "prompt": r.prompt,
                    "responses": r.responses,
                    "num_unique": r.num_unique,
                    "diversity_ratio": r.diversity_ratio,
                    "passed": r.passed,
                    "correct_indices": r.correct_indices,
                    "time_seconds": r.time_seconds
                }
                for r in self.results
            ]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Results saved to {filepath}")
        return filepath


def load_swe_bench_lite(path: Optional[str] = None) -> List[Dict]:
    """
    Load SWE-Bench Lite dataset.
    
    Returns list of dicts with: id, prompt, expected
    """
    # Placeholder - implement actual loading logic
    # For now, return sample questions
    return [
        {
            "id": "sample_1",
            "prompt": "Write a Python function to reverse a string.",
            "expected": "def reverse_string(s):\n    return s[::-1]"
        },
        {
            "id": "sample_2",
            "prompt": "Write a function to find the maximum element in a list.",
            "expected": "def find_max(lst):\n    return max(lst)"
        }
    ]


def main():
    parser = argparse.ArgumentParser(description="Run SWE-Bench experiments")
    parser.add_argument('--server_url', type=str, default="http://localhost:8000")
    parser.add_argument('--num_samples', type=int, default=5)
    parser.add_argument('--max_new_tokens', type=int, default=2048)
    parser.add_argument('--no_noise', action='store_true')
    parser.add_argument('--max_questions', type=int, default=None)
    parser.add_argument('--output_dir', type=str, default="./results")
    parser.add_argument('--dataset_path', type=str, default=None)
    args = parser.parse_args()
    
    config = ExperimentConfig(
        server_url=args.server_url,
        num_samples=args.num_samples,
        max_new_tokens=args.max_new_tokens,
        include_noise=not args.no_noise,
        max_questions=args.max_questions,
        output_dir=args.output_dir
    )
    
    runner = SWEBenchRunner(config)
    
    # Load questions
    questions = load_swe_bench_lite(args.dataset_path)
    print(f"Loaded {len(questions)} questions")
    
    # Run experiments
    summary = runner.run_experiments(questions)
    
    # Print summary
    print("\n" + "="*50)
    print("EXPERIMENT SUMMARY")
    print("="*50)
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    
    # Save results
    runner.save_results()


if __name__ == "__main__":
    main()

