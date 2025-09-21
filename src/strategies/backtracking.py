"""
Backtracking strategy implementation
"""
from typing import Any, Tuple, Dict, Optional
from ..core.base_strategy import OptimizationStrategy


class BacktrackingStrategy(OptimizationStrategy):
    """Backtracking search strategy"""
    
    def __init__(self):
        super().__init__("Backtracking")
        self.set_parameters(
            constraint_propagation=True,  # Use constraint propagation
            variable_ordering="most_constrained",  # Variable selection heuristic
            value_ordering="least_constraining",   # Value selection heuristic
            early_termination=False,      # Stop at first valid solution
            max_depth=None               # Maximum search depth
        )
    
    def solve(self, problem: 'OptimizationProblem') -> Tuple[Any, int, Optional[Dict]]:
        """
        Solve using backtracking search with pruning
        """
        if hasattr(problem, 'solve_backtracking'):
            return problem.solve_backtracking(self.parameters)
        else:
            raise NotImplementedError(
                f"Backtracking strategy not implemented for {problem.__class__.__name__}"
            )
