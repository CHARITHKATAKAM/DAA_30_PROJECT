"""
Greedy strategy implementation
"""
from typing import Any, Tuple, Dict, Optional
from ..core.base_strategy import OptimizationStrategy


class GreedyStrategy(OptimizationStrategy):
    """Greedy heuristic strategy"""
    
    def __init__(self):
        super().__init__("Greedy")
        self.set_parameters(
            selection_criteria="min_cost",  # How to select next element
            early_termination=False,        # Stop early if criteria met
            randomization=False             # Add randomness to selection
        )
    
    def solve(self, problem: 'OptimizationProblem') -> Tuple[Any, int, Optional[Dict]]:
        """
        Solve using greedy approach - always pick locally optimal choice
        """
        # Delegate to problem-specific greedy implementation
        if hasattr(problem, 'solve_greedy'):
            return problem.solve_greedy(self.parameters)
        else:
            raise NotImplementedError(
                f"Greedy strategy not implemented for {problem.__class__.__name__}"
            )
