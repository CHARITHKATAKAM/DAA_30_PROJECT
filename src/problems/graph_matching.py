"""
Graph Matching Problem implementation
"""
import numpy as np
import random
from typing import List, Tuple, Dict, Optional, Any, Set
import networkx as nx
from collections import deque
import heapq

from ..core.base_problem import OptimizationProblem


class GraphMatching(OptimizationProblem):
    """Maximum Weight Perfect Matching Problem implementation"""
    
    def __init__(self):
        super().__init__("Graph Matching")
        self.graph = None
        self.nodes = []
        self.edges = []
        self.n_nodes = 0
    
    def load_data(self, data: Any) -> None:
        """Load graph data"""
        if isinstance(data, dict):
            if 'networkx_graph' in data:
                self.graph = data['networkx_graph']
                self.nodes = list(self.graph.nodes())
                self.edges = list(self.graph.edges(data=True))
            elif 'edges' in data:
                # Edge list format: [(u, v, weight), ...]
                self.edges = data['edges']
                nodes_set = set()
                for u, v, _ in self.edges:
                    nodes_set.add(u)
                    nodes_set.add(v)
                self.nodes = sorted(list(nodes_set))
                
                # Create NetworkX graph
                self.graph = nx.Graph()
                self.graph.add_nodes_from(self.nodes)
                for u, v, weight in self.edges:
                    self.graph.add_edge(u, v, weight=weight)
        else:
            # Assume it's a NetworkX graph
            self.graph = data
            self.nodes = list(self.graph.nodes())
            self.edges = list(self.graph.edges(data=True))
        
        self.n_nodes = len(self.nodes)
    
    def validate_solution(self, solution: List[Tuple[int, int]]) -> bool:
        """Validate matching solution"""
        if not isinstance(solution, list):
            return False
        
        # Check if all edges exist in graph
        for u, v in solution:
            if not self.graph.has_edge(u, v):
                return False
        
        # Check if each node appears at most once (perfect matching)
        used_nodes = set()
        for u, v in solution:
            if u in used_nodes or v in used_nodes:
                return False
            used_nodes.add(u)
            used_nodes.add(v)
        
        return True
    
    def calculate_cost(self, solution: List[Tuple[int, int]]) -> float:
        """Calculate total weight (negative for maximization)"""
        if not self.validate_solution(solution):
            return float('inf')  # Invalid solution has worst cost
        
        total_weight = 0.0
        for u, v in solution:
            total_weight += self.graph[u][v].get('weight', 1.0)
        
        return -total_weight  # Negative because we maximize weight
    
    def get_problem_size(self) -> int:
        """Return number of nodes"""
        return self.n_nodes
    
    def get_solution_weight(self, solution: List[Tuple[int, int]]) -> float:
        """Get actual weight (positive) of solution"""
        return -self.calculate_cost(solution)
    
    def is_perfect_matching(self, solution: List[Tuple[int, int]]) -> bool:
        """Check if solution is a perfect matching"""
        used_nodes = set()
        for u, v in solution:
            used_nodes.add(u)
            used_nodes.add(v)
        return len(used_nodes) == self.n_nodes
    
    # Strategy-specific implementations
    
    def solve_greedy(self, params: Dict) -> Tuple[List[Tuple[int, int]], int, Dict]:
        """Greedy Matching: Always pick heaviest available edge"""
        # Sort edges by weight (descending)
        edge_list = [(u, v, data['weight']) for u, v, data in self.graph.edges(data=True)]
        edge_list.sort(key=lambda x: x[2], reverse=True)
        
        matching = []
        used_nodes = set()
        iterations = 0
        
        for u, v, weight in edge_list:
            iterations += 1
            if u not in used_nodes and v not in used_nodes:
                matching.append((u, v))
                used_nodes.add(u)
                used_nodes.add(v)
        
        metadata = {
            "total_weight": self.get_solution_weight(matching),
            "edges_considered": len(edge_list),
            "is_perfect": self.is_perfect_matching(matching)
        }
        return matching, iterations, metadata
    
    def solve_divide_conquer(self, params: Dict) -> Tuple[List[Tuple[int, int]], int, Dict]:
        """Divide & Conquer: Partition graph and solve subproblems"""
        if self.n_nodes <= params.get('min_subproblem_size', 4):
            return self._solve_optimal_small()
        
        # Simple graph partitioning: alternate assignment
        group1 = [node for i, node in enumerate(self.nodes) if i % 2 == 0]
        group2 = [node for i, node in enumerate(self.nodes) if i % 2 == 1]
        
        # Create subgraphs
        subgraph1 = self.graph.subgraph(group1)
        subgraph2 = self.graph.subgraph(group2)
        
        # Solve subproblems recursively (simplified: use greedy)
        matching1 = self._greedy_matching_subgraph(subgraph1)
        matching2 = self._greedy_matching_subgraph(subgraph2)
        
        # Find cross edges between groups
        cross_edges = []
        for u in group1:
            for v in group2:
                if self.graph.has_edge(u, v):
                    weight = self.graph[u][v].get('weight', 1.0)
                    cross_edges.append((u, v, weight))
        
        cross_edges.sort(key=lambda x: x[2], reverse=True)
        
        # Add cross edges greedily
        used_nodes = set()
        for u, v in matching1 + matching2:
            used_nodes.add(u)
            used_nodes.add(v)
        
        cross_matching = []
        for u, v, weight in cross_edges:
            if u not in used_nodes and v not in used_nodes:
                cross_matching.append((u, v))
                used_nodes.add(u)
                used_nodes.add(v)
        
        final_matching = matching1 + matching2 + cross_matching
        iterations = len(group1) + len(group2) + len(cross_edges)
        
        metadata = {
            "group1_size": len(group1),
            "group2_size": len(group2),
            "cross_edges": len(cross_edges),
            "submatching1": len(matching1),
            "submatching2": len(matching2),
            "cross_matching": len(cross_matching)
        }
        return final_matching, iterations, metadata
    
    def solve_dynamic_programming(self, params: Dict) -> Tuple[List[Tuple[int, int]], int, Dict]:
        """DP Matching using bitmask DP"""
        if self.n_nodes > 20:  # DP becomes impractical
            return self.solve_greedy(params)
        
        # Bitmask DP: dp[mask] = maximum weight matching for nodes in mask
        n = self.n_nodes
        dp = {}
        parent = {}
        
        def solve_dp(mask: int) -> float:
            if mask in dp:
                return dp[mask]
            
            if mask == 0:
                dp[mask] = 0
                return 0
            
            if bin(mask).count('1') == 1:
                # Single node - no matching possible
                dp[mask] = 0
                return 0
            
            best_weight = 0
            best_edge = None
            
            # Find first set bit
            first_node = -1
            for i in range(n):
                if mask & (1 << i):
                    first_node = i
                    break
            
            # Try pairing first_node with every other node in the mask
            for i in range(first_node + 1, n):
                if mask & (1 << i):  # Node i is in the mask
                    node1, node2 = self.nodes[first_node], self.nodes[i]
                    if self.graph.has_edge(node1, node2):
                        weight = self.graph[node1][node2].get('weight', 1.0)
                        # Remove both nodes from mask
                        new_mask = mask & ~(1 << first_node) & ~(1 << i)
                        total_weight = weight + solve_dp(new_mask)
                        
                        if total_weight > best_weight:
                            best_weight = total_weight
                            best_edge = (first_node, i)
            
            dp[mask] = best_weight
            if best_edge:
                parent[mask] = best_edge
            return best_weight
        
        # Solve for all nodes
        full_mask = (1 << n) - 1
        optimal_weight = solve_dp(full_mask)
        
        # Reconstruct solution
        matching = []
        current_mask = full_mask
        
        while current_mask in parent:
            i, j = parent[current_mask]
            node1, node2 = self.nodes[i], self.nodes[j]
            matching.append((node1, node2))
            current_mask = current_mask & ~(1 << i) & ~(1 << j)
        
        metadata = {
            "optimal_weight": optimal_weight,
            "states_computed": len(dp),
            "is_perfect": self.is_perfect_matching(matching)
        }
        return matching, len(dp), metadata
    
    def solve_backtracking(self, params: Dict) -> Tuple[List[Tuple[int, int]], int, Dict]:
        """Backtracking with pruning"""
        best_matching = []
        best_weight = 0
        iterations = 0
        
        def upper_bound(used_nodes: Set, current_weight: float) -> float:
            """Compute upper bound using greedy on remaining nodes"""
            remaining_nodes = [node for node in self.nodes if node not in used_nodes]
            if len(remaining_nodes) < 2:
                return current_weight
            
            # Get edges among remaining nodes
            remaining_edges = []
            for i, u in enumerate(remaining_nodes):
                for j, v in enumerate(remaining_nodes[i+1:], i+1):
                    if self.graph.has_edge(u, v):
                        weight = self.graph[u][v].get('weight', 1.0)
                        remaining_edges.append((u, v, weight))
            
            # Greedy matching on remaining
            remaining_edges.sort(key=lambda x: x[2], reverse=True)
            temp_used = set()
            bound = current_weight
            
            for u, v, weight in remaining_edges:
                if u not in temp_used and v not in temp_used:
                    bound += weight
                    temp_used.add(u)
                    temp_used.add(v)
            
            return bound
        
        def backtrack(node_idx: int, matching: List[Tuple[int, int]], 
                     used_nodes: Set, current_weight: float):
            nonlocal best_matching, best_weight, iterations
            iterations += 1
            
            # Pruning
            if upper_bound(used_nodes, current_weight) <= best_weight:
                return
            
            if node_idx >= self.n_nodes:
                if current_weight > best_weight:
                    best_weight = current_weight
                    best_matching = matching.copy()
                return
            
            current_node = self.nodes[node_idx]
            
            # If current node is already used, skip
            if current_node in used_nodes:
                backtrack(node_idx + 1, matching, used_nodes, current_weight)
                return
            
            # Try pairing with each unused neighbor
            paired = False
            for neighbor in self.graph.neighbors(current_node):
                if neighbor not in used_nodes and neighbor in self.nodes[node_idx+1:]:
                    weight = self.graph[current_node][neighbor].get('weight', 1.0)
                    
                    # Add edge to matching
                    matching.append((current_node, neighbor))
                    used_nodes.add(current_node)
                    used_nodes.add(neighbor)
                    
                    backtrack(node_idx + 1, matching, used_nodes, current_weight + weight)
                    
                    # Backtrack
                    matching.pop()
                    used_nodes.remove(current_node)
                    used_nodes.remove(neighbor)
                    paired = True
            
            # Option to leave current node unmatched
            if not paired or not params.get('require_perfect', False):
                backtrack(node_idx + 1, matching, used_nodes, current_weight)
        
        backtrack(0, [], set(), 0.0)
        
        metadata = {
            "best_weight": best_weight,
            "total_iterations": iterations,
            "is_perfect": self.is_perfect_matching(best_matching)
        }
        return best_matching, iterations, metadata
    
    def solve_branch_bound(self, params: Dict) -> Tuple[List[Tuple[int, int]], int, Dict]:
        """Branch & Bound using best-first search"""
        best_matching = []
        best_weight = 0
        nodes_explored = 0
        max_nodes = params.get('max_nodes', 10000)
        
        # Priority queue: (-upper_bound, node_idx, matching, used_nodes, current_weight)
        pq = [(-self._compute_upper_bound(set(), 0.0), 0, [], set(), 0.0)]
        
        while pq and nodes_explored < max_nodes:
            neg_bound, node_idx, matching, used_nodes, weight = heapq.heappop(pq)
            nodes_explored += 1
            
            if -neg_bound <= best_weight:
                continue
            
            if node_idx >= self.n_nodes:
                if weight > best_weight:
                    best_weight = weight
                    best_matching = matching.copy()
                continue
            
            current_node = self.nodes[node_idx]
            
            if current_node in used_nodes:
                # Node already used, skip
                new_bound = self._compute_upper_bound(used_nodes, weight)
                if new_bound > best_weight:
                    heapq.heappush(pq, (-new_bound, node_idx + 1, matching.copy(), 
                                      used_nodes.copy(), weight))
                continue
            
            # Branch: try pairing with each neighbor
            for neighbor in self.graph.neighbors(current_node):
                if (neighbor not in used_nodes and 
                    neighbor in self.nodes[node_idx+1:]):
                    
                    edge_weight = self.graph[current_node][neighbor].get('weight', 1.0)
                    new_matching = matching + [(current_node, neighbor)]
                    new_used = used_nodes | {current_node, neighbor}
                    new_weight = weight + edge_weight
                    new_bound = self._compute_upper_bound(new_used, new_weight)
                    
                    if new_bound > best_weight:
                        heapq.heappush(pq, (-new_bound, node_idx + 1, new_matching, 
                                          new_used, new_weight))
            
            # Branch: leave node unmatched
            new_bound = self._compute_upper_bound(used_nodes, weight)
            if new_bound > best_weight:
                heapq.heappush(pq, (-new_bound, node_idx + 1, matching.copy(), 
                              used_nodes.copy(), weight))
        
        metadata = {
            "nodes_explored": nodes_explored,
            "best_weight": best_weight,
            "queue_size": len(pq),
            "is_perfect": self.is_perfect_matching(best_matching)
        }
        return best_matching, nodes_explored, metadata
    
    def _compute_upper_bound(self, used_nodes: Set, current_weight: float) -> float:
        """Compute upper bound for branch & bound"""
        remaining_nodes = [node for node in self.nodes if node not in used_nodes]
        if len(remaining_nodes) < 2:
            return current_weight
        
        # Greedy matching on remaining nodes
        remaining_edges = []
        for i, u in enumerate(remaining_nodes):
            for j, v in enumerate(remaining_nodes[i+1:], i+1):
                if self.graph.has_edge(u, v):
                    weight = self.graph[u][v].get('weight', 1.0)
                    remaining_edges.append((u, v, weight))
        
        remaining_edges.sort(key=lambda x: x[2], reverse=True)
        temp_used = set()
        bound = current_weight
        
        for u, v, weight in remaining_edges:
            if u not in temp_used and v not in temp_used:
                bound += weight
                temp_used.add(u)
                temp_used.add(v)
        
        return bound
    
    def _greedy_matching_subgraph(self, subgraph) -> List[Tuple[int, int]]:
        """Greedy matching for subgraph"""
        edges = [(u, v, data['weight']) for u, v, data in subgraph.edges(data=True)]
        edges.sort(key=lambda x: x[2], reverse=True)
        
        matching = []
        used = set()
        
        for u, v, weight in edges:
            if u not in used and v not in used:
                matching.append((u, v))
                used.add(u)
                used.add(v)
        
        return matching
    
    def _solve_optimal_small(self) -> Tuple[List[Tuple[int, int]], int, Dict]:
        """Solve small instance optimally"""
        best_matching = []
        best_weight = 0
        iterations = 0
        
        # Generate all possible matchings (simplified)
        edges = list(self.graph.edges())
        n_edges = len(edges)
        
        # Try all subsets of edges
        for mask in range(1 << n_edges):
            iterations += 1
            candidate_edges = [edges[i] for i in range(n_edges) if mask & (1 << i)]
            
            # Check if it's a valid matching
            used_nodes = set()
            valid = True
            for u, v in candidate_edges:
                if u in used_nodes or v in used_nodes:
                    valid = False
                    break
                used_nodes.add(u)
                used_nodes.add(v)
            
            if valid:
                weight = sum(self.graph[u][v].get('weight', 1.0) for u, v in candidate_edges)
                if weight > best_weight:
                    best_weight = weight
                    best_matching = candidate_edges
        
        metadata = {"optimal_weight": best_weight}
        return best_matching, iterations, metadata
    
    @classmethod
    def generate_random_instance(cls, size: int, **kwargs) -> 'GraphMatching':
        """Generate random graph matching instance"""
        graph_matching = cls()
        
        np.random.seed(kwargs.get('seed', None))
        
        # Create random graph
        edge_prob = kwargs.get('edge_probability', 0.3)
        min_weight = kwargs.get('min_weight', 1)
        max_weight = kwargs.get('max_weight', 10)
        
        G = nx.Graph()
        nodes = list(range(size))
        G.add_nodes_from(nodes)
        
        for i in range(size):
            for j in range(i + 1, size):
                if np.random.random() < edge_prob:
                    weight = np.random.uniform(min_weight, max_weight)
                    G.add_edge(i, j, weight=weight)
        
        graph_matching.load_data({'networkx_graph': G})
        return graph_matching
    
    @classmethod
    def from_file(cls, filepath: str) -> 'GraphMatching':
        """Load graph from edge list file (format: u v weight per line)"""
        graph_matching = cls()
        edges = []
        
        with open(filepath, 'r') as f:
            for line in f:
                if line.strip():
                    parts = line.strip().split()
                    u, v = int(parts[0]), int(parts[1])
                    weight = float(parts[2]) if len(parts) > 2 else 1.0
                    edges.append((u, v, weight))
        
        graph_matching.load_data({'edges': edges})
        return graph_matching
