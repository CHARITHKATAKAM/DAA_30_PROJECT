"""
Dynamic Programming strategy implementation
"""
from typing import Any, Tuple, Dict, Optional
from ..core.base_strategy import OptimizationStrategy


class DynamicProgrammingStrategy(OptimizationStrategy):
    """Dynamic Programming strategy with memoization"""
    
    def __init__(self):
        super().__init__("Dynamic Programming")
        self.set_parameters(
            memoization=True,           # Use memoization cache
            bottom_up=True,             # Bottom-up vs top-down approach
            space_optimization=False,   # Optimize space complexity
            cache_size_limit=None       # Limit cache size (None = unlimited)
        )
    
    def solve(self, problem: 'OptimizationProblem') -> Tuple[Any, int, Optional[Dict]]:
        """
        Solve using dynamic programming with memoization
        """
        if hasattr(problem, 'solve_dynamic_programming'):
            return problem.solve_dynamic_programming(self.parameters)
        else:
            raise NotImplementedError(
                f"Dynamic Programming strategy not implemented for {problem.__class__.__name__}"
            )
