# Getting Started

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Verify Installation

Run the quick demo to verify everything works:

```bash
cd examples
python complete_benchmark.py --quick
```

## Quick Start

### 1. Basic Problem Solving

```python
from src.problems.tsp import TSP
from src.strategies.greedy import GreedyStrategy

# Create a problem instance
tsp = TSP.generate_random_instance(10, seed=42)

# Solve with greedy strategy
strategy = GreedyStrategy()
result = tsp.solve(strategy)

print(f"Tour cost: {result.cost:.2f}")
print(f"Computation time: {result.time_elapsed:.4f} seconds")
```

### 2. Compare Multiple Strategies

```python
from src.strategies import *

strategies = [
    GreedyStrategy(),
    DynamicProgrammingStrategy(),
    BacktrackingStrategy()
]

print("Strategy Comparison:")
print("-" * 40)

for strategy in strategies:
    result = tsp.solve(strategy)
    print(f"{strategy.name:20} | Cost: {result.cost:8.2f} | "
          f"Time: {result.time_elapsed:8.4f}s")
```

### 3. Run Benchmarks

```python
from src.benchmark.benchmark_runner import BenchmarkRunner, BenchmarkConfig

# Configure benchmark
config = BenchmarkConfig(
    problem_sizes=[5, 10, 15, 20],
    num_trials=3,
    timeout_seconds=30
)

# Run benchmark
runner = BenchmarkRunner(config)
results = runner.run_benchmark(TSP, strategies)

# Save results
results_file = runner.save_results()
print(f"Results saved to: {results_file}")
```

### 4. Analyze Results

```python
from src.benchmark.performance_analyzer import PerformanceAnalyzer

# Create analyzer
analyzer = PerformanceAnalyzer(results)

# Get performance summary
summary = analyzer.get_performance_summary()
print(summary)

# Get algorithm rankings
rankings = analyzer.get_algorithm_rankings('wall_time')
print(rankings)

# Export detailed analysis
analyzer.export_analysis('analysis.xlsx')
```

### 5. Create Visualizations

```python
from src.visualization.result_plotter import ResultPlotter

# Create plotter
plotter = ResultPlotter(results)

# Generate comprehensive report
plotter.generate_report('report')

# Individual plots
plotter.plot_performance_comparison('TSP', 'wall_time')
plotter.plot_pareto_frontier('TSP', 'wall_time', 'solution_cost')
```

## Problem Types

### Traveling Salesman Problem (TSP)

Find the shortest route visiting all cities exactly once.

```python
from src.problems.tsp import TSP

# From coordinates
tsp = TSP()
coordinates = [(0, 0), (1, 1), (2, 0), (1, -1)]
tsp.load_data({'coordinates': coordinates})

# Random instance
tsp = TSP.generate_random_instance(20)

# From file
tsp = TSP.from_file('data/tsp_instance.txt')
```

### Knapsack Problem

Select items to maximize value while staying within weight limit.

```python
from src.problems.knapsack import Knapsack

# Manual creation
knapsack = Knapsack()
items = [(10, 60), (20, 100), (30, 120)]  # (weight, value)
capacity = 50
knapsack.load_data({'items': items, 'capacity': capacity})

# Random instance
knapsack = Knapsack.generate_random_instance(15, capacity_ratio=0.5)
```

### Graph Matching

Find maximum weight perfect matching in a graph.

```python
from src.problems.graph_matching import GraphMatching
import networkx as nx

# From NetworkX graph
G = nx.Graph()
G.add_edge(0, 1, weight=5)
G.add_edge(1, 2, weight=3)
G.add_edge(2, 3, weight=7)

matching = GraphMatching()
matching.load_data({'networkx_graph': G})

# Random instance
matching = GraphMatching.generate_random_instance(10, edge_probability=0.3)
```

## Optimization Strategies

### Greedy Heuristics

Fast approximate solutions using local optimization.

```python
from src.strategies.greedy import GreedyStrategy

strategy = GreedyStrategy()
strategy.set_parameters(
    selection_criteria="min_cost",
    randomization=False
)
```

### Divide & Conquer

Recursive problem decomposition.

```python
from src.strategies.divide_conquer import DivideConquerStrategy

strategy = DivideConquerStrategy()
strategy.set_parameters(
    min_subproblem_size=3,
    partition_method="balanced"
)
```

### Dynamic Programming

Optimal solutions with memoization.

```python
from src.strategies.dynamic_programming import DynamicProgrammingStrategy

strategy = DynamicProgrammingStrategy()
strategy.set_parameters(
    memoization=True,
    bottom_up=True
)
```

### Backtracking

Exhaustive search with pruning.

```python
from src.strategies.backtracking import BacktrackingStrategy

strategy = BacktrackingStrategy()
strategy.set_parameters(
    constraint_propagation=True,
    early_termination=False
)
```

### Branch & Bound

Intelligent search space pruning.

```python
from src.strategies.branch_bound import BranchBoundStrategy

strategy = BranchBoundStrategy()
strategy.set_parameters(
    branching_strategy="best_first",
    max_nodes=10000
)
```

## Dataset Generation

### Generate Benchmark Suite

```python
from src.datasets.generators import DatasetGenerator

# Generate complete benchmark suite
suite = DatasetGenerator.generate_benchmark_suite("data")

# Generate specific problem datasets
tsp_datasets = DatasetGenerator.generate_tsp_datasets(
    sizes=[10, 20, 30],
    num_instances=5,
    output_dir="data/tsp"
)
```

### Dataset Types

- **TSP**: Random uniform, clustered, circular, grid
- **Knapsack**: Uncorrelated, weakly correlated, strongly correlated, inverse correlated
- **Graph Matching**: Random, scale-free, small-world, complete

## Advanced Usage

### Custom Problem Implementation

```python
from src.core.base_problem import OptimizationProblem

class MyProblem(OptimizationProblem):
    def __init__(self):
        super().__init__("MyProblem")
    
    def load_data(self, data):
        # Load problem-specific data
        pass
    
    def validate_solution(self, solution):
        # Check solution feasibility
        return True
    
    def calculate_cost(self, solution):
        # Calculate objective value
        return 0.0
    
    def get_problem_size(self):
        # Return problem dimension
        return 0
    
    # Implement strategy-specific methods
    def solve_greedy(self, params):
        # Greedy implementation
        return solution, iterations, metadata
```

### Custom Strategy Implementation

```python
from src.core.base_strategy import OptimizationStrategy

class MyStrategy(OptimizationStrategy):
    def __init__(self):
        super().__init__("MyStrategy")
    
    def solve(self, problem):
        # Implementation
        solution = None
        iterations = 0
        metadata = {}
        
        return solution, iterations, metadata
```

## Best Practices

### Performance Optimization

1. **Start Small**: Test with small problem sizes first
2. **Use Timeouts**: Set reasonable timeout limits
3. **Monitor Memory**: Watch memory usage for large instances
4. **Cache Results**: Save results for later analysis

### Benchmarking Guidelines

1. **Multiple Trials**: Run multiple trials for statistical significance
2. **Controlled Environment**: Use consistent hardware/software
3. **Problem Diversity**: Test various problem types and sizes
4. **Document Setup**: Record benchmark configuration

### Analysis Tips

1. **Compare Fairly**: Use same problem instances across strategies
2. **Statistical Tests**: Use significance testing for comparisons
3. **Multiple Metrics**: Consider time, quality, and reliability
4. **Visualize Results**: Use plots to identify patterns

## Troubleshooting

### Common Issues

1. **Memory Errors**: Reduce problem size or enable memory limits
2. **Timeout Errors**: Increase timeout or use faster strategies
3. **Import Errors**: Check Python path and dependencies
4. **Platform Issues**: Some features may be platform-specific

### Performance Issues

1. **Slow DP**: Dynamic programming is exponential - use for small instances only
2. **Backtracking Timeout**: Backtracking can be very slow - set timeouts
3. **Large Graphs**: Graph matching is intensive - limit to ~30 nodes

### Getting Help

1. Check the API Reference for detailed documentation
2. Look at examples in the `examples/` directory
3. Review the source code for implementation details
4. Check for algorithm-specific limitations and requirements
