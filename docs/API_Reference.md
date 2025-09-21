# API Reference

## Core Classes

### OptimizationProblem

Abstract base class for all optimization problems.

#### Methods

- `load_data(data)`: Load problem-specific data
- `validate_solution(solution)`: Check if solution is feasible
- `calculate_cost(solution)`: Calculate objective value
- `get_problem_size()`: Return problem dimension
- `solve(strategy)`: Solve using given strategy

#### Class Methods

- `generate_random_instance(size, **kwargs)`: Create random instance
- `from_file(filepath)`: Load instance from file

### OptimizationStrategy

Abstract base class for all optimization strategies.

#### Methods

- `solve(problem)`: Solve the given problem
- `set_parameters(**kwargs)`: Configure strategy parameters
- `get_parameters()`: Get current parameters

### OptimizationResult

Container for solution results.

#### Attributes

- `solution`: The actual solution
- `cost`: Objective value
- `time_elapsed`: Computation time
- `iterations`: Number of iterations
- `strategy_name`: Strategy used
- `problem_name`: Problem type
- `metadata`: Additional algorithm data

## Problem Classes

### TSP (Traveling Salesman Problem)

Implements the classic TSP with multiple solution strategies.

#### Data Format
- Coordinates: List of (x, y) tuples
- Distance matrix: 2D array of distances

#### Solution Format
- List of city indices representing the tour

#### Strategies Implemented
- Greedy (nearest neighbor)
- Divide & Conquer (geographical partitioning)
- Dynamic Programming (Held-Karp)
- Backtracking (with pruning)
- Branch & Bound (with lower bounds)

### Knapsack (0/1 Knapsack Problem)

Classic knapsack optimization problem.

#### Data Format
- Items: List of (weight, value) tuples
- Capacity: Maximum weight limit

#### Solution Format
- Binary list indicating which items to take

#### Strategies Implemented
- Greedy (value/weight ratio)
- Divide & Conquer (item partitioning)
- Dynamic Programming (2D table)
- Backtracking (with upper bounds)
- Branch & Bound (fractional bounds)

### GraphMatching (Maximum Weight Perfect Matching)

Find maximum weight matching in a graph.

#### Data Format
- NetworkX graph with weighted edges
- Edge list: [(u, v, weight), ...]

#### Solution Format
- List of matched edge tuples

#### Strategies Implemented
- Greedy (heaviest edge first)
- Divide & Conquer (graph partitioning)
- Dynamic Programming (bitmask DP)
- Backtracking (with constraint propagation)
- Branch & Bound (matching bounds)

## Strategy Classes

### GreedyStrategy

Fast heuristic making locally optimal choices.

#### Parameters
- `selection_criteria`: How to choose next element
- `early_termination`: Stop early if criteria met
- `randomization`: Add randomness to selection

### DivideConquerStrategy

Recursive problem decomposition.

#### Parameters
- `min_subproblem_size`: Base case threshold
- `merge_strategy`: How to combine solutions
- `partition_method`: Division strategy

### DynamicProgrammingStrategy

Optimal solutions with memoization.

#### Parameters
- `memoization`: Enable caching
- `bottom_up`: Bottom-up vs top-down
- `space_optimization`: Memory optimization
- `cache_size_limit`: Cache size limit

### BacktrackingStrategy

Exhaustive search with pruning.

#### Parameters
- `constraint_propagation`: Use constraints
- `variable_ordering`: Variable selection heuristic
- `value_ordering`: Value selection heuristic
- `early_termination`: Stop at first solution
- `max_depth`: Maximum search depth

### BranchBoundStrategy

Intelligent search space pruning.

#### Parameters
- `branching_strategy`: Node expansion strategy
- `bounding_function`: Bound computation method
- `node_selection`: Next node selection
- `pruning_threshold`: Pruning cutoff
- `max_nodes`: Maximum nodes to explore

## Benchmark Classes

### BenchmarkRunner

Runs comprehensive performance benchmarks.

#### Constructor
```python
BenchmarkRunner(config: BenchmarkConfig)
```

#### Methods
- `run_benchmark(problem_class, strategies, **kwargs)`: Run benchmark
- `save_results(filename)`: Save results to file
- `get_results()`: Get all results
- `clear_results()`: Clear stored results

### BenchmarkConfig

Configuration for benchmark runs.

#### Parameters
- `problem_sizes`: List of problem sizes to test
- `num_trials`: Number of trials per configuration
- `timeout_seconds`: Maximum time per algorithm
- `memory_limit_mb`: Memory limit
- `save_results`: Whether to save results
- `results_dir`: Output directory

### PerformanceAnalyzer

Analyzes benchmark results.

#### Methods
- `get_success_rates()`: Calculate success rates
- `get_performance_summary()`: Performance statistics
- `compare_strategies(problem_name, metric)`: Strategy comparison
- `get_scalability_analysis(metric)`: Scalability analysis
- `find_pareto_frontier(problem_name, x_metric, y_metric)`: Pareto analysis
- `get_algorithm_rankings(metric)`: Rank algorithms
- `export_analysis(filename)`: Export to Excel

## Visualization Classes

### ResultPlotter

Creates visualizations for results.

#### Methods
- `plot_performance_comparison(problem_name, metric)`: Performance plots
- `plot_scalability_heatmap(metric)`: Scalability heatmap
- `plot_pareto_frontier(problem_name, x_metric, y_metric)`: Pareto plots
- `plot_success_rates()`: Success rate charts
- `create_interactive_dashboard()`: Interactive dashboard
- `generate_report(output_dir)`: Complete visual report

## Dataset Classes

### DatasetGenerator

Generates benchmark datasets.

#### Static Methods
- `generate_tsp_datasets(sizes, num_instances, output_dir)`: TSP datasets
- `generate_knapsack_datasets(sizes, num_instances, output_dir)`: Knapsack datasets
- `generate_graph_matching_datasets(sizes, num_instances, output_dir)`: Graph datasets
- `generate_benchmark_suite(output_dir)`: Complete benchmark suite

## Usage Examples

### Basic Usage
```python
from src.problems.tsp import TSP
from src.strategies.greedy import GreedyStrategy

# Create problem
tsp = TSP.generate_random_instance(20)

# Solve
strategy = GreedyStrategy()
result = tsp.solve(strategy)

print(f"Cost: {result.cost}")
print(f"Time: {result.time_elapsed}")
```

### Benchmark Usage
```python
from src.benchmark.benchmark_runner import BenchmarkRunner, BenchmarkConfig
from src.problems.tsp import TSP
from src.strategies import *

# Configure benchmark
config = BenchmarkConfig(
    problem_sizes=[10, 20, 30],
    num_trials=5,
    timeout_seconds=60
)

# Run benchmark
runner = BenchmarkRunner(config)
strategies = [GreedyStrategy(), DynamicProgrammingStrategy()]
results = runner.run_benchmark(TSP, strategies)

# Save and analyze
runner.save_results()
```

### Analysis Usage
```python
from src.benchmark.performance_analyzer import PerformanceAnalyzer
from src.visualization.result_plotter import ResultPlotter

# Analyze results
analyzer = PerformanceAnalyzer(results)
summary = analyzer.get_performance_summary()
rankings = analyzer.get_algorithm_rankings()

# Create visualizations
plotter = ResultPlotter(results)
plotter.generate_report("output")
```
