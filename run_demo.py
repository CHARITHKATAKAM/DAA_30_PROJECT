#!/usr/bin/env python3
"""
Demo script for the Combinatorial Optimization Framework

This script provides a simple entry point to test the framework.
"""

import sys
import os

# Add current directory to path for absolute imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.problems.tsp import TSP
from src.problems.knapsack import Knapsack
from src.problems.graph_matching import GraphMatching

from src.strategies.greedy import GreedyStrategy
from src.strategies.dynamic_programming import DynamicProgrammingStrategy
from src.strategies.backtracking import BacktrackingStrategy


def main():
    """Run a simple demonstration of the framework"""
    print("=" * 60)
    print("Combinatorial Optimization: Multi-Strategy Framework Demo")
    print("=" * 60)
    
    # Test TSP
    print("\n1. Testing TSP with 8 cities...")
    tsp = TSP.generate_random_instance(8, seed=42)
    
    strategies = [
        GreedyStrategy(),
        DynamicProgrammingStrategy(),
        BacktrackingStrategy()
    ]
    
    print(f"\nProblem: TSP with {tsp.get_problem_size()} cities")
    print("-" * 50)
    print(f"{'Strategy':<20} {'Cost':<10} {'Time (s)':<10} {'Iterations':<10}")
    print("-" * 50)
    
    for strategy in strategies:
        try:
            result = tsp.solve(strategy)
            print(f"{strategy.name:<20} {result.cost:<10.2f} "
                  f"{result.time_elapsed:<10.4f} {result.iterations:<10}")
        except Exception as e:
            print(f"{strategy.name:<20} {'ERROR':<10} {str(e)[:30]:<25}")
    
    # Test Knapsack
    print("\n\n2. Testing Knapsack with 10 items...")
    knapsack = Knapsack.generate_random_instance(10, seed=42)
    
    print(f"\nProblem: Knapsack with {knapsack.get_problem_size()} items")
    print(f"Capacity: {knapsack.capacity}")
    print("-" * 60)
    print(f"{'Strategy':<20} {'Value':<10} {'Weight':<10} {'Time (s)':<10}")
    print("-" * 60)
    
    for strategy in strategies:
        try:
            result = knapsack.solve(strategy)
            value = knapsack.get_solution_value(result.solution)
            weight = knapsack.get_solution_weight(result.solution)
            print(f"{strategy.name:<20} {value:<10.1f} {weight:<10.1f} "
                  f"{result.time_elapsed:<10.4f}")
        except Exception as e:
            print(f"{strategy.name:<20} {'ERROR':<10} {str(e)[:30]:<25}")
    
    # Test Graph Matching
    print("\n\n3. Testing Graph Matching with 6 nodes...")
    graph = GraphMatching.generate_random_instance(6, seed=42, edge_probability=0.5)
    
    print(f"\nProblem: Graph with {graph.get_problem_size()} nodes")
    print(f"Number of edges: {len(graph.edges)}")
    print("-" * 70)
    print(f"{'Strategy':<20} {'Weight':<10} {'Edges':<10} {'Perfect':<10} {'Time (s)':<10}")
    print("-" * 70)
    
    for strategy in strategies:
        try:
            result = graph.solve(strategy)
            weight = graph.get_solution_weight(result.solution)
            num_edges = len(result.solution)
            is_perfect = graph.is_perfect_matching(result.solution)
            print(f"{strategy.name:<20} {weight:<10.2f} {num_edges:<10} "
                  f"{str(is_perfect):<10} {result.time_elapsed:<10.4f}")
        except Exception as e:
            print(f"{strategy.name:<20} {'ERROR':<10} {str(e)[:30]:<25}")
    
    print("\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("- Run 'python examples/simple_usage.py' for more examples")
    print("- Run 'python examples/complete_benchmark.py --quick' for quick benchmark")
    print("- Run 'python examples/complete_benchmark.py' for full benchmark")
    print("- Check 'docs/Getting_Started.md' for detailed documentation")


if __name__ == "__main__":
    main()
