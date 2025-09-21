"""
Knapsack Problem implementation
"""
import numpy as np
import random
from typing import List, Tuple, Dict, Optional, Any
from collections import deque
import heapq

from ..core.base_problem import OptimizationProblem


class Knapsack(OptimizationProblem):
    """0/1 Knapsack Problem implementation"""
    
    def __init__(self):
        super().__init__("Knapsack")
        self.items = None  # List of (weight, value) tuples
        self.capacity = 0
        self.n_items = 0
    
    def load_data(self, data: Any) -> None:
        """Load knapsack data"""
        if isinstance(data, dict):
            self.items = data['items']  # List of (weight, value) tuples
            self.capacity = data['capacity']
        else:
            # Assume it's a tuple of (items, capacity)
            self.items, self.capacity = data
        
        self.n_items = len(self.items)
    
    def validate_solution(self, solution: List[int]) -> bool:
        """Validate knapsack solution (binary vector)"""
        if not isinstance(solution, list):
            return False
        if len(solution) != self.n_items:
            return False
        if not all(x in [0, 1] for x in solution):
            return False
        
        # Check capacity constraint
        total_weight = sum(self.items[i][0] * solution[i] for i in range(self.n_items))
        return total_weight <= self.capacity
    
    def calculate_cost(self, solution: List[int]) -> float:
        """Calculate total value (we want to maximize, so return negative for minimization)"""
        if not self.validate_solution(solution):
            return float('-inf')  # Invalid solution has worst possible value
        
        total_value = sum(self.items[i][1] * solution[i] for i in range(self.n_items))
        return -total_value  # Negative because we're maximizing value
    
    def get_problem_size(self) -> int:
        """Return number of items"""
        return self.n_items
    
    def get_solution_value(self, solution: List[int]) -> float:
        """Get actual value (positive) of solution"""
        return -self.calculate_cost(solution)
    
    def get_solution_weight(self, solution: List[int]) -> float:
        """Get total weight of solution"""
        return sum(self.items[i][0] * solution[i] for i in range(self.n_items))
    
    # Strategy-specific implementations
    
    def solve_greedy(self, params: Dict) -> Tuple[List[int], int, Dict]:
        """Greedy Knapsack: Sort by value/weight ratio and take best items"""
        # Calculate value/weight ratios
        ratios = [(self.items[i][1] / self.items[i][0], i) for i in range(self.n_items)]
        ratios.sort(reverse=True)  # Sort by ratio descending
        
        solution = [0] * self.n_items
        current_weight = 0
        iterations = 0
        
        for ratio, item_idx in ratios:
            iterations += 1
            item_weight, item_value = self.items[item_idx]
            
            if current_weight + item_weight <= self.capacity:
                solution[item_idx] = 1
                current_weight += item_weight
        
        metadata = {
            "selection_order": [idx for _, idx in ratios],
            "final_weight": current_weight,
            "final_value": self.get_solution_value(solution)
        }
        return solution, iterations, metadata
    
    def solve_divide_conquer(self, params: Dict) -> Tuple[List[int], int, Dict]:
        """Divide & Conquer Knapsack: Split items and solve subproblems"""
        if self.n_items <= params.get('min_subproblem_size', 2):
            # Base case: solve optimally
            return self._solve_optimal_small()
        
        # Divide items into two groups
        mid = self.n_items // 2
        group1_items = self.items[:mid]
        group2_items = self.items[mid:]
        
        # Generate all possible solutions for each group
        group1_solutions = self._generate_all_solutions(group1_items, self.capacity)
        group2_solutions = self._generate_all_solutions(group2_items, self.capacity)
        
        # Find best combination
        best_value = 0
        best_solution = [0] * self.n_items
        iterations = 0
        
        for weight1, value1, sol1 in group1_solutions:
            for weight2, value2, sol2 in group2_solutions:
                iterations += 1
                if weight1 + weight2 <= self.capacity:
                    total_value = value1 + value2
                    if total_value > best_value:
                        best_value = total_value
                        best_solution = sol1 + sol2
        
        metadata = {
            "group1_solutions": len(group1_solutions),
            "group2_solutions": len(group2_solutions),
            "combinations_checked": iterations
        }
        return best_solution, iterations, metadata
    
    def solve_dynamic_programming(self, params: Dict) -> Tuple[List[int], int, Dict]:
        """DP Knapsack using classic 2D table approach"""
        n = self.n_items
        W = self.capacity
        
        # DP table: dp[i][w] = maximum value using first i items with weight limit w
        dp = [[0 for _ in range(W + 1)] for _ in range(n + 1)]
        
        iterations = 0
        
        # Fill the DP table
        for i in range(1, n + 1):
            weight, value = self.items[i - 1]
            for w in range(W + 1):
                iterations += 1
                
                # Don't take item i
                dp[i][w] = dp[i - 1][w]
                
                # Take item i if possible
                if weight <= w:
                    dp[i][w] = max(dp[i][w], dp[i - 1][w - weight] + value)
        
        # Reconstruct solution
        solution = [0] * n
        w = W
        for i in range(n, 0, -1):
            if dp[i][w] != dp[i - 1][w]:
                solution[i - 1] = 1
                w -= self.items[i - 1][0]
        
        metadata = {
            "table_size": (n + 1) * (W + 1),
            "optimal_value": dp[n][W],
            "space_used": f"{n + 1} x {W + 1}"
        }
        return solution, iterations, metadata
    
    def solve_backtracking(self, params: Dict) -> Tuple[List[int], int, Dict]:
        """Backtracking Knapsack with pruning"""
        best_solution = [0] * self.n_items
        best_value = 0
        iterations = 0
        
        def upper_bound(index: int, current_weight: int, current_value: int) -> float:
            """Compute upper bound using fractional knapsack"""
            if index >= self.n_items:
                return current_value
            
            remaining_capacity = self.capacity - current_weight
            bound = current_value
            
            # Add items greedily (fractionally if needed)
            for i in range(index, self.n_items):
                weight, value = self.items[i]
                if weight <= remaining_capacity:
                    bound += value
                    remaining_capacity -= weight
                else:
                    # Take fraction of item
                    bound += (remaining_capacity / weight) * value
                    break
            
            return bound
        
        def backtrack(index: int, current_solution: List[int], current_weight: int, current_value: int):
            nonlocal best_solution, best_value, iterations
            iterations += 1
            
            if index == self.n_items:
                if current_value > best_value:
                    best_value = current_value
                    best_solution = current_solution.copy()
                return
            
            # Pruning: check upper bound
            if upper_bound(index, current_weight, current_value) <= best_value:
                return
            
            weight, value = self.items[index]
            
            # Try taking the item
            if current_weight + weight <= self.capacity:
                current_solution[index] = 1
                backtrack(index + 1, current_solution, current_weight + weight, current_value + value)
                current_solution[index] = 0
            
            # Try not taking the item
            backtrack(index + 1, current_solution, current_weight, current_value)
        
        # Sort items by value/weight ratio for better pruning
        indexed_items = [(i, self.items[i][1] / self.items[i][0]) for i in range(self.n_items)]
        indexed_items.sort(key=lambda x: x[1], reverse=True)
        
        # Reorder items
        original_items = self.items.copy()
        reordered_items = [original_items[i] for i, _ in indexed_items]
        self.items = reordered_items
        
        backtrack(0, [0] * self.n_items, 0, 0)
        
        # Restore original order and adjust solution
        item_mapping = {new_idx: orig_idx for new_idx, (orig_idx, _) in enumerate(indexed_items)}
        final_solution = [0] * self.n_items
        for new_idx, val in enumerate(best_solution):
            final_solution[item_mapping[new_idx]] = val
        
        self.items = original_items  # Restore original order
        
        metadata = {
            "best_value": best_value,
            "total_iterations": iterations,
            "pruning_used": True
        }
        return final_solution, iterations, metadata
    
    def solve_branch_bound(self, params: Dict) -> Tuple[List[int], int, Dict]:
        """Branch & Bound Knapsack with best-first search"""
        best_solution = [0] * self.n_items
        best_value = 0
        nodes_explored = 0
        max_nodes = params.get('max_nodes', 10000)
        
        # Priority queue: (-upper_bound, index, solution, weight, value)
        # Use negative upper bound for max-heap behavior
        pq = [(-self._fractional_bound(0, 0, 0), 0, [0] * self.n_items, 0, 0)]
        
        while pq and nodes_explored < max_nodes:
            neg_bound, index, solution, weight, value = heapq.heappop(pq)
            nodes_explored += 1
            
            # If bound is worse than current best, prune
            if -neg_bound <= best_value:
                continue
            
            if index == self.n_items:
                if value > best_value:
                    best_value = value
                    best_solution = solution.copy()
                continue
            
            item_weight, item_value = self.items[index]
            
            # Branch 1: Take the item
            if weight + item_weight <= self.capacity:
                new_solution = solution.copy()
                new_solution[index] = 1
                new_weight = weight + item_weight
                new_value = value + item_value
                new_bound = self._fractional_bound(index + 1, new_weight, new_value)
                
                if new_bound > best_value:
                    heapq.heappush(pq, (-new_bound, index + 1, new_solution, new_weight, new_value))
            
            # Branch 2: Don't take the item
            new_bound = self._fractional_bound(index + 1, weight, value)
            if new_bound > best_value:
                heapq.heappush(pq, (-new_bound, index + 1, solution.copy(), weight, value))
        
        metadata = {
            "nodes_explored": nodes_explored,
            "best_value": best_value,
            "queue_size": len(pq)
        }
        return best_solution, nodes_explored, metadata
    
    def _fractional_bound(self, index: int, weight: int, value: int) -> float:
        """Compute fractional knapsack upper bound"""
        if index >= self.n_items:
            return value
        
        remaining_capacity = self.capacity - weight
        bound = value
        
        for i in range(index, self.n_items):
            item_weight, item_value = self.items[i]
            if item_weight <= remaining_capacity:
                bound += item_value
                remaining_capacity -= item_weight
            else:
                # Take fraction
                bound += (remaining_capacity / item_weight) * item_value
                break
        
        return bound
    
    def _generate_all_solutions(self, items: List[Tuple[int, int]], capacity: int) -> List[Tuple[int, int, List[int]]]:
        """Generate all feasible solutions for a subset of items"""
        solutions = []
        n = len(items)
        
        for mask in range(1 << n):  # All 2^n combinations
            solution = [(mask >> i) & 1 for i in range(n)]
            weight = sum(items[i][0] * solution[i] for i in range(n))
            value = sum(items[i][1] * solution[i] for i in range(n))
            
            if weight <= capacity:
                solutions.append((weight, value, solution))
        
        return solutions
    
    def _solve_optimal_small(self) -> Tuple[List[int], int, Dict]:
        """Solve small instance optimally by trying all combinations"""
        best_solution = [0] * self.n_items
        best_value = 0
        iterations = 0
        
        for mask in range(1 << self.n_items):
            iterations += 1
            solution = [(mask >> i) & 1 for i in range(self.n_items)]
            
            if self.validate_solution(solution):
                value = self.get_solution_value(solution)
                if value > best_value:
                    best_value = value
                    best_solution = solution
        
        metadata = {"optimal_value": best_value}
        return best_solution, iterations, metadata
    
    @classmethod
    def generate_random_instance(cls, size: int, **kwargs) -> 'Knapsack':
        """Generate random knapsack instance"""
        knapsack = cls()
        
        np.random.seed(kwargs.get('seed', None))
        
        # Generate random weights and values
        min_weight = kwargs.get('min_weight', 1)
        max_weight = kwargs.get('max_weight', 20)
        min_value = kwargs.get('min_value', 1)
        max_value = kwargs.get('max_value', 30)
        
        items = []
        for _ in range(size):
            weight = np.random.randint(min_weight, max_weight + 1)
            value = np.random.randint(min_value, max_value + 1)
            items.append((weight, value))
        
        # Set capacity to approximately 50% of total weight
        total_weight = sum(item[0] for item in items)
        capacity = kwargs.get('capacity_ratio', 0.5) * total_weight
        
        knapsack.load_data({'items': items, 'capacity': int(capacity)})
        return knapsack
    
    @classmethod
    def from_file(cls, filepath: str) -> 'Knapsack':
        """Load knapsack from file (format: capacity on first line, then weight value pairs)"""
        knapsack = cls()
        items = []
        
        with open(filepath, 'r') as f:
            capacity = int(f.readline().strip())
            for line in f:
                if line.strip():
                    weight, value = map(int, line.strip().split())
                    items.append((weight, value))
        
        knapsack.load_data({'items': items, 'capacity': capacity})
        return knapsack
