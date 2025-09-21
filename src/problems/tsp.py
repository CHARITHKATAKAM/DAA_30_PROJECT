"""
Traveling Salesman Problem implementation
"""
import numpy as np
import random
from typing import List, Tuple, Dict, Optional, Any
from itertools import permutations
import heapq

from ..core.base_problem import OptimizationProblem


class TSP(OptimizationProblem):
    """Traveling Salesman Problem implementation"""
    
    def __init__(self):
        super().__init__("TSP")
        self.cities = None
        self.distance_matrix = None
        self.n_cities = 0
    
    def load_data(self, data: Any) -> None:
        """Load TSP data - can be coordinates or distance matrix"""
        if isinstance(data, dict):
            if 'coordinates' in data:
                self.cities = np.array(data['coordinates'])
                self.n_cities = len(self.cities)
                self._compute_distance_matrix()
            elif 'distance_matrix' in data:
                self.distance_matrix = np.array(data['distance_matrix'])
                self.n_cities = len(self.distance_matrix)
        else:
            # Assume it's coordinates
            self.cities = np.array(data)
            self.n_cities = len(self.cities)
            self._compute_distance_matrix()
    
    def _compute_distance_matrix(self) -> None:
        """Compute Euclidean distance matrix from coordinates"""
        n = self.n_cities
        self.distance_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    self.distance_matrix[i][j] = np.linalg.norm(
                        self.cities[i] - self.cities[j]
                    )
    
    def validate_solution(self, solution: List[int]) -> bool:
        """Validate TSP tour"""
        if not isinstance(solution, list):
            return False
        if len(solution) != self.n_cities:
            return False
        if set(solution) != set(range(self.n_cities)):
            return False
        return True
    
    def calculate_cost(self, solution: List[int]) -> float:
        """Calculate total tour distance"""
        if not self.validate_solution(solution):
            return float('inf')
        
        total_distance = 0.0
        for i in range(len(solution)):
            from_city = solution[i]
            to_city = solution[(i + 1) % len(solution)]
            total_distance += self.distance_matrix[from_city][to_city]
        return total_distance
    
    def get_problem_size(self) -> int:
        """Return number of cities"""
        return self.n_cities
    
    # Strategy-specific implementations
    
    def solve_greedy(self, params: Dict) -> Tuple[List[int], int, Dict]:
        """Greedy TSP: Always go to nearest unvisited city"""
        if self.n_cities <= 1:
            return list(range(self.n_cities)), 1, {}
        
        # Start from city 0
        current_city = 0
        unvisited = set(range(1, self.n_cities))
        tour = [current_city]
        iterations = 0
        
        while unvisited:
            iterations += 1
            # Find nearest unvisited city
            nearest_city = min(unvisited, 
                             key=lambda city: self.distance_matrix[current_city][city])
            tour.append(nearest_city)
            unvisited.remove(nearest_city)
            current_city = nearest_city
        
        metadata = {"start_city": 0, "strategy": "nearest_neighbor"}
        return tour, iterations, metadata
    
    def solve_divide_conquer(self, params: Dict) -> Tuple[List[int], int, Dict]:
        """Divide & Conquer TSP using recursive partitioning"""
        if self.n_cities <= params.get('min_subproblem_size', 3):
            # Base case: solve small problem optimally
            return self._solve_optimal_small(), self.n_cities, {}
        
        # Divide cities into two roughly equal groups
        cities_list = list(range(self.n_cities))
        mid = len(cities_list) // 2
        
        # Simple geographical partitioning if coordinates available
        if self.cities is not None:
            # Sort by x-coordinate and divide
            sorted_cities = sorted(cities_list, key=lambda i: self.cities[i][0])
            group1 = sorted_cities[:mid]
            group2 = sorted_cities[mid:]
        else:
            # Random partitioning
            random.shuffle(cities_list)
            group1 = cities_list[:mid]
            group2 = cities_list[mid:]
        
        # Find best connecting edges between groups
        min_cost = float('inf')
        best_connection = None
        
        for i in group1:
            for j in group2:
                cost = self.distance_matrix[i][j] + self.distance_matrix[j][i]
                if cost < min_cost:
                    min_cost = cost
                    best_connection = (i, j)
        
        # Create tour by connecting groups
        tour = group1 + group2
        
        metadata = {"groups": [group1, group2], "connection": best_connection}
        return tour, len(cities_list), metadata
    
    def solve_dynamic_programming(self, params: Dict) -> Tuple[List[int], int, Dict]:
        """DP TSP using simplified approach"""
        if self.n_cities > 15:  # DP becomes impractical for large instances
            # Fall back to greedy for large instances
            return self.solve_greedy(params)
        
        if self.n_cities <= 2:
            # Handle trivial cases
            return list(range(self.n_cities)), 1, {}
        
        # For small instances, use a simplified DP approach
        n = self.n_cities
        
        # Use permutation-based DP for small instances
        from itertools import permutations
        
        best_cost = float('inf')
        best_path = None
        iterations = 0
        
        # Try all permutations starting from city 0
        for perm in permutations(range(1, n)):
            iterations += 1
            path = [0] + list(perm)
            cost = self.calculate_cost(path)
            
            if cost < best_cost:
                best_cost = cost
                best_path = path
        
        metadata = {"optimal_cost": best_cost, "permutations_checked": iterations}
        return best_path if best_path else list(range(n)), iterations, metadata
    
    def solve_backtracking(self, params: Dict) -> Tuple[List[int], int, Dict]:
        """Backtracking TSP with pruning"""
        best_tour = None
        best_cost = float('inf')
        iterations = 0
        
        def backtrack(tour: List[int], visited: set, current_cost: float):
            nonlocal best_tour, best_cost, iterations
            iterations += 1
            
            # Pruning: if current cost already exceeds best, backtrack
            if current_cost >= best_cost:
                return
            
            if len(tour) == self.n_cities:
                # Complete tour, add return to start
                total_cost = current_cost + self.distance_matrix[tour[-1]][tour[0]]
                if total_cost < best_cost:
                    best_cost = total_cost
                    best_tour = tour.copy()
                return
            
            # Try adding each unvisited city
            for next_city in range(self.n_cities):
                if next_city not in visited:
                    new_cost = current_cost + self.distance_matrix[tour[-1]][next_city]
                    tour.append(next_city)
                    visited.add(next_city)
                    backtrack(tour, visited, new_cost)
                    tour.pop()
                    visited.remove(next_city)
        
        # Start backtracking from city 0
        backtrack([0], {0}, 0.0)
        
        metadata = {"best_cost": best_cost, "total_iterations": iterations}
        return best_tour if best_tour else [0], iterations, metadata
    
    def solve_branch_bound(self, params: Dict) -> Tuple[List[int], int, Dict]:
        """Branch & Bound TSP with lower bound pruning"""
        best_tour = None
        best_cost = float('inf')
        nodes_explored = 0
        max_nodes = params.get('max_nodes', 10000)
        
        # Priority queue: (lower_bound, tour, visited_set)
        pq = [(self._compute_lower_bound(set()), [0], {0})]
        
        while pq and nodes_explored < max_nodes:
            lower_bound, tour, visited = heapq.heappop(pq)
            nodes_explored += 1
            
            # Pruning: if lower bound exceeds best known solution
            if lower_bound >= best_cost:
                continue
            
            if len(tour) == self.n_cities:
                # Complete tour
                total_cost = self._calculate_tour_cost(tour)
                if total_cost < best_cost:
                    best_cost = total_cost
                    best_tour = tour.copy()
                continue
            
            # Branch: try adding each unvisited city
            for next_city in range(self.n_cities):
                if next_city not in visited:
                    new_tour = tour + [next_city]
                    new_visited = visited | {next_city}
                    new_bound = self._compute_lower_bound(new_visited, new_tour)
                    
                    if new_bound < best_cost:
                        heapq.heappush(pq, (new_bound, new_tour, new_visited))
        
        metadata = {
            "nodes_explored": nodes_explored,
            "best_cost": best_cost,
            "queue_size": len(pq)
        }
        return best_tour if best_tour else [0], nodes_explored, metadata
    
    def _compute_lower_bound(self, visited: set, tour: List[int] = None) -> float:
        """Compute lower bound for branch & bound"""
        if not tour:
            tour = []
        
        # Simple lower bound: sum of minimum outgoing edges for unvisited cities
        bound = 0.0
        
        # Add cost of current partial tour
        if len(tour) > 1:
            for i in range(len(tour) - 1):
                bound += self.distance_matrix[tour[i]][tour[i + 1]]
        
        # Add minimum edges for unvisited cities
        unvisited = set(range(self.n_cities)) - visited
        for city in unvisited:
            min_edge = float('inf')
            for other in range(self.n_cities):
                if other != city:
                    min_edge = min(min_edge, self.distance_matrix[city][other])
            if min_edge != float('inf'):
                bound += min_edge
        
        # Add return to start if tour is complete
        if len(tour) == self.n_cities:
            bound += self.distance_matrix[tour[-1]][tour[0]]
        
        return bound
    
    def _calculate_tour_cost(self, tour: List[int]) -> float:
        """Calculate total cost including return to start"""
        cost = 0.0
        for i in range(len(tour)):
            from_city = tour[i]
            to_city = tour[(i + 1) % len(tour)]
            cost += self.distance_matrix[from_city][to_city]
        return cost
    
    def _solve_optimal_small(self) -> List[int]:
        """Solve small TSP instance optimally by trying all permutations"""
        if self.n_cities <= 1:
            return list(range(self.n_cities))
        
        best_tour = None
        best_cost = float('inf')
        
        # Fix first city as 0 to avoid duplicate rotations
        for perm in permutations(range(1, self.n_cities)):
            tour = [0] + list(perm)
            cost = self.calculate_cost(tour)
            if cost < best_cost:
                best_cost = cost
                best_tour = tour
        
        return best_tour if best_tour else list(range(self.n_cities))
    
    @classmethod
    def generate_random_instance(cls, size: int, **kwargs) -> 'TSP':
        """Generate random TSP instance"""
        tsp = cls()
        
        # Generate random city coordinates
        np.random.seed(kwargs.get('seed', None))
        coordinates = np.random.uniform(0, 100, (size, 2))
        
        tsp.load_data({'coordinates': coordinates})
        return tsp
    
    @classmethod
    def from_file(cls, filepath: str) -> 'TSP':
        """Load TSP from file (simple format: one coordinate pair per line)"""
        tsp = cls()
        coordinates = []
        
        with open(filepath, 'r') as f:
            for line in f:
                if line.strip():
                    x, y = map(float, line.strip().split())
                    coordinates.append([x, y])
        
        tsp.load_data({'coordinates': coordinates})
        return tsp
