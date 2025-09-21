#!/usr/bin/env python3
"""
Simple usage examples for the Combinatorial Optimization Framework
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.problems.tsp import TSP
from src.problems.knapsack import Knapsack
from src.problems.graph_matching import GraphMatching

from src.strategies.greedy import GreedyStrategy
from src.strategies.dynamic_programming import DynamicProgrammingStrategy
from src.strategies.backtracking import BacktrackingStrategy


def tsp_example():
    """Simple TSP example"""
    print("=" * 50)
    print("TSP Example")
    print("=" * 50)
    
    # Create a small TSP instance
    tsp = TSP.generate_random_instance(8, seed=42)
    print(f"Generated TSP with {tsp.get_problem_size()} cities")
    
    # Solve with different strategies
    strategies = [GreedyStrategy(), DynamicProgrammingStrategy(), BacktrackingStrategy()]
    
    for strategy in strategies:
        result = tsp.solve(strategy)
        print(f"\n{strategy.name}:")
        print(f"  Tour: {result.solution}")
        print(f"  Distance: {result.cost:.2f}")
        print(f"  Time: {result.time_elapsed:.4f} seconds")
        print(f"  Iterations: {result.iterations}")


def knapsack_example():
    """Simple Knapsack example"""
    print("\n" + "=" * 50)
    print("Knapsack Example")
    print("=" * 50)
    
    # Create a knapsack instance
    knapsack = Knapsack.generate_random_instance(12, seed=42, capacity_ratio=0.5)
    print(f"Generated Knapsack with {knapsack.get_problem_size()} items")
    print(f"Capacity: {knapsack.capacity}")
    
    # Show items
    print("\nItems (weight, value):")
    for i, (weight, value) in enumerate(knapsack.items):
        ratio = value / weight
        print(f"  Item {i}: ({weight}, {value}) - ratio: {ratio:.2f}")
    
    # Solve with different strategies
    strategies = [GreedyStrategy(), DynamicProgrammingStrategy(), BacktrackingStrategy()]
    
    for strategy in strategies:
        result = knapsack.solve(strategy)
        solution_value = knapsack.get_solution_value(result.solution)
        solution_weight = knapsack.get_solution_weight(result.solution)
        
        print(f"\n{strategy.name}:")
        print(f"  Solution: {result.solution}")
        print(f"  Value: {solution_value}")
        print(f"  Weight: {solution_weight}/{knapsack.capacity}")
        print(f"  Time: {result.time_elapsed:.4f} seconds")
        print(f"  Iterations: {result.iterations}")


def graph_matching_example():
    """Simple Graph Matching example"""
    print("\n" + "=" * 50)
    print("Graph Matching Example")
    print("=" * 50)
    
    # Create a graph matching instance
    graph = GraphMatching.generate_random_instance(8, seed=42, edge_probability=0.4)
    print(f"Generated graph with {graph.get_problem_size()} nodes")
    print(f"Number of edges: {len(graph.edges)}")
    
    # Show some edges
    print("\nSample edges (node1, node2, weight):")
    for i, (u, v, data) in enumerate(graph.graph.edges(data=True)):
        if i < 5:  # Show first 5 edges
            print(f"  ({u}, {v}): {data['weight']:.2f}")
    
    # Solve with different strategies
    strategies = [GreedyStrategy(), DynamicProgrammingStrategy(), BacktrackingStrategy()]
    
    for strategy in strategies:
        result = graph.solve(strategy)
        solution_weight = graph.get_solution_weight(result.solution)
        is_perfect = graph.is_perfect_matching(result.solution)
        
        print(f"\n{strategy.name}:")
        print(f"  Matching: {result.solution}")
        print(f"  Total weight: {solution_weight:.2f}")
        print(f"  Perfect matching: {is_perfect}")
        print(f"  Time: {result.time_elapsed:.4f} seconds")
        print(f"  Iterations: {result.iterations}")


def comparison_example():
    """Compare strategies on the same problem"""
    print("\n" + "=" * 50)
    print("Strategy Comparison")
    print("=" * 50)
    
    # Create identical problems
    tsp = TSP.generate_random_instance(10, seed=123)
    
    strategies = [
        GreedyStrategy(),
        DynamicProgrammingStrategy(),
        BacktrackingStrategy()
    ]
    
    print("Solving the same 10-city TSP with different strategies:\n")
    print(f"{'Strategy':<20} {'Cost':<10} {'Time (s)':<10} {'Iterations':<12}")
    print("-" * 60)
    
    results = []
    for strategy in strategies:
        result = tsp.solve(strategy)
        results.append(result)
        print(f"{strategy.name:<20} {result.cost:<10.2f} "
              f"{result.time_elapsed:<10.4f} {result.iterations:<12}")
    
    # Find best solution
    best_result = min(results, key=lambda r: r.cost)
    print(f"\nBest solution: {best_result.strategy_name} "
          f"with cost {best_result.cost:.2f}")


if __name__ == "__main__":
    # Run all examples
    tsp_example()
    knapsack_example() 
    graph_matching_example()
    comparison_example()
    
    print("\n" + "=" * 50)
    print("Examples completed!")
    print("=" * 50)
