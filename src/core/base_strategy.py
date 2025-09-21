"""
Abstract base class for optimization strategies
"""
from abc import ABC, abstractmethod
from typing import Any, Tuple, Dict, Optional


class OptimizationStrategy(ABC):
    """Abstract base class for optimization algorithms"""
    
    def __init__(self, name: str):
        self.name = name
        self.parameters = {}
    
    @abstractmethod
    def solve(self, problem: 'OptimizationProblem') -> Tuple[Any, int, Optional[Dict]]:
        """
        Solve the optimization problem
        
        Returns:
            Tuple of (solution, iterations, metadata)
        """
        pass
    
    def set_parameters(self, **kwargs) -> None:
        """Set algorithm-specific parameters"""
        self.parameters.update(kwargs)
    
    def get_parameters(self) -> Dict:
        """Get current algorithm parameters"""
        return self.parameters.copy()
    
    def __str__(self) -> str:
        return f"{self.name} Strategy"
