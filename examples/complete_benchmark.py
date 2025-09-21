#!/usr/bin/env python3
"""
Complete benchmark example for the Combinatorial Optimization Framework

This script demonstrates how to:
1. Generate datasets
2. Run comprehensive benchmarks
3. Analyze results
4. Create visualizations
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.problems.tsp import TSP
from src.problems.knapsack import Knapsack
from src.problems.graph_matching import GraphMatching

from src.strategies.greedy import GreedyStrategy
from src.strategies.divide_conquer import DivideConquerStrategy
from src.strategies.dynamic_programming import DynamicProgrammingStrategy
from src.strategies.backtracking import BacktrackingStrategy
from src.strategies.branch_bound import BranchBoundStrategy

from src.benchmark.benchmark_runner import BenchmarkRunner, BenchmarkConfig
from src.benchmark.performance_analyzer import PerformanceAnalyzer
from src.visualization.result_plotter import ResultPlotter
from src.datasets.generators import DatasetGenerator

import time


def main():
    """Run complete benchmark suite"""
    print("=" * 60)
    print("Combinatorial Optimization: Multi-Strategy Benchmark")
    print("=" * 60)
    
    # 1. Generate datasets
    print("\n1. Generating benchmark datasets...")
    dataset_suite = DatasetGenerator.generate_benchmark_suite("data")
    
    # 2. Configure benchmark
    config = BenchmarkConfig(
        problem_sizes=[5, 10, 15, 20, 25],  # Start with smaller sizes
        num_trials=3,
        timeout_seconds=60.0,  # 1 minute timeout per algorithm
        memory_limit_mb=512.0,
        save_results=True,
        results_dir="results"
    )
    
    runner = BenchmarkRunner(config)
    
    # 3. Define strategies to test
    strategies = [
        GreedyStrategy(),
        DivideConquerStrategy(),
        DynamicProgrammingStrategy(),
        BacktrackingStrategy(),
        BranchBoundStrategy()
    ]
    
    print(f"\nTesting {len(strategies)} strategies:")
    for strategy in strategies:
        print(f"  - {strategy.name}")
    
    # 4. Run benchmarks for each problem type
    all_results = []
    
    # TSP Benchmark
    print("\n2. Running TSP benchmarks...")
    tsp_results = runner.run_benchmark(TSP, strategies)
    all_results.extend(tsp_results)
    
    # Knapsack Benchmark
    print("\n3. Running Knapsack benchmarks...")
    knapsack_results = runner.run_benchmark(Knapsack, strategies)
    all_results.extend(knapsack_results)
    
    # Graph Matching Benchmark
    print("\n4. Running Graph Matching benchmarks...")
    graph_results = runner.run_benchmark(GraphMatching, strategies)
    all_results.extend(graph_results)
    
    # 5. Save results
    print("\n5. Saving results...")
    results_file = runner.save_results()
    print(f"Results saved to: {results_file}")
    
    # 6. Analyze results
    print("\n6. Analyzing results...")
    analyzer = PerformanceAnalyzer(all_results)
    
    # Generate analysis tables
    print("\nPerformance Summary:")
    performance_summary = analyzer.get_performance_summary()
    print(performance_summary.head(10))
    
    print("\nSuccess Rates:")
    success_rates = analyzer.get_success_rates()
    print(success_rates)
    
    print("\nAlgorithm Rankings (by average time):")
    rankings = analyzer.get_algorithm_rankings('wall_time', ascending=True)
    print(rankings.head(10))
    
    # Export detailed analysis
    analysis_file = f"results/analysis_{int(time.time())}.xlsx"
    analyzer.export_analysis(analysis_file)
    print(f"Detailed analysis exported to: {analysis_file}")
    
    # 7. Create visualizations
    print("\n7. Creating visualizations...")
    plotter = ResultPlotter(all_results)
    plotter.generate_report("report")
    
    print("\n" + "=" * 60)
    print("Benchmark Complete!")
    print("=" * 60)
    print("\nResults summary:")
    print(f"  - Raw results: {results_file}")
    print(f"  - Analysis: {analysis_file}")
    print(f"  - Visualizations: report/ directory")
    print(f"  - Interactive dashboard: report/interactive_dashboard.html")
    
    # 8. Print key insights
    print_key_insights(analyzer)


def print_key_insights(analyzer: PerformanceAnalyzer):
    """Print key insights from the benchmark"""
    print("\n" + "=" * 40)
    print("KEY INSIGHTS")
    print("=" * 40)
    
    # Best performing strategies
    rankings = analyzer.get_algorithm_rankings('wall_time', ascending=True)
    if not rankings.empty:
        print("\nFastest algorithms by problem:")
        for problem in rankings['problem_name'].unique():
            best = rankings[rankings['problem_name'] == problem].iloc[0]
            print(f"  {problem}: {best['strategy_name']}")
    
    # Success rates
    success_rates = analyzer.get_success_rates()
    if not success_rates.empty:
        print("\nMost reliable algorithms:")
        top_success = success_rates.nlargest(5, 'success_rate')
        for _, row in top_success.iterrows():
            print(f"  {row['strategy_name']} on {row['problem_name']}: "
                  f"{row['success_rate']:.1%}")
    
    # Scalability analysis
    scalability = analyzer.get_scalability_analysis('wall_time')
    if not scalability.empty:
        best_scaling = scalability.nsmallest(5, 'growth_rate')
        print("\nBest scaling algorithms:")
        for _, row in best_scaling.iterrows():
            print(f"  {row['strategy_name']} on {row['problem_name']}: "
                  f"{row['growth_rate']:.2f}x growth rate")


def run_quick_demo():
    """Run a quick demonstration with small problem sizes"""
    print("Running quick demo...")
    
    # Create small problem instances
    tsp = TSP.generate_random_instance(8, seed=42)
    knapsack = Knapsack.generate_random_instance(10, seed=42)
    graph = GraphMatching.generate_random_instance(6, seed=42)
    
    strategies = [
        GreedyStrategy(),
        DynamicProgrammingStrategy(),
        BacktrackingStrategy()
    ]
    
    problems = [
        ("TSP", tsp),
        ("Knapsack", knapsack), 
        ("Graph Matching", graph)
    ]
    
    print("\nProblem | Strategy | Cost | Time (s)")
    print("-" * 45)
    
    for prob_name, problem in problems:
        for strategy in strategies:
            try:
                result = problem.solve(strategy)
                print(f"{prob_name:12} | {strategy.name:15} | "
                      f"{result.cost:8.2f} | {result.time_elapsed:8.4f}")
            except Exception as e:
                print(f"{prob_name:12} | {strategy.name:15} | "
                      f"{'ERROR':8} | {str(e)[:20]:8}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Combinatorial Optimization Benchmark")
    parser.add_argument("--quick", action="store_true", 
                       help="Run quick demo instead of full benchmark")
    
    args = parser.parse_args()
    
    if args.quick:
        run_quick_demo()
    else:
        main()
