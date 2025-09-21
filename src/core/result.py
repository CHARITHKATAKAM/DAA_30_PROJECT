"""
Optimization result data structure
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional
import time


@dataclass
class OptimizationResult:
    """Container for optimization algorithm results"""
    
    solution: Any
    cost: float
    time_elapsed: float
    iterations: int
    strategy_name: str
    problem_name: str
    metadata: Optional[Dict] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    @property
    def cost_per_second(self) -> float:
        """Cost improvement per second of computation"""
        return self.cost / max(self.time_elapsed, 1e-6)
    
    def __str__(self) -> str:
        return (f"{self.strategy_name} on {self.problem_name}: "
                f"cost={self.cost:.2f}, time={self.time_elapsed:.4f}s, "
                f"iterations={self.iterations}")
    
    def to_dict(self) -> Dict:
        """Convert result to dictionary for serialization"""
        return {
            'solution': self.solution,
            'cost': self.cost,
            'time_elapsed': self.time_elapsed,
            'iterations': self.iterations,
            'strategy_name': self.strategy_name,
            'problem_name': self.problem_name,
            'metadata': self.metadata
        }
