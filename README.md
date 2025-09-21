# Combinatorial Optimization: Multi-Strategy Approach

A comprehensive framework for solving combinatorial optimization problems using multiple algorithmic strategies with performance comparison and analysis tools.

## 🎯 Overview

This project implements and compares **five different algorithmic approaches** for solving classic combinatorial optimization problems:

- 🚀 **Greedy Heuristics**: Fast, approximate solutions using local optimization
- 🔄 **Divide & Conquer**: Problem decomposition and recursive solving  
- 💾 **Dynamic Programming**: Optimal solutions with memoization and subproblem caching
- 🔍 **Backtracking**: Exhaustive search with intelligent pruning
- 🌳 **Branch & Bound**: Search space pruning with bounding functions

## 📊 Problems Implemented

| Problem | Description | Solution Space | Complexity |
|---------|-------------|----------------|------------|
| **TSP** | Traveling Salesman Problem | Tour permutations | O(n!) |
| **Knapsack** | 0/1 Knapsack optimization | Binary selections | O(2^n) |
| **Graph Matching** | Maximum weight perfect matching | Edge combinations | O(n!) |

## 🏗️ Project Structure

```
├── src/
│   ├── core/           # Abstract base classes and interfaces
│   ├── problems/       # TSP, Knapsack, Graph Matching implementations
│   ├── strategies/     # 5 algorithmic strategy implementations
│   ├── benchmark/      # Performance testing and analysis framework
│   ├── visualization/  # Result plotting and interactive dashboards
│   └── datasets/       # Data generators and real-world loaders
├── examples/           # Usage examples and tutorials
├── docs/              # Comprehensive documentation
├── data/              # Generated benchmark datasets
└── results/           # Benchmark outputs and analysis
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd combinatorial-optimization

# Install dependencies
pip install -r requirements.txt

# Run demo
python run_demo.py
```

### Basic Usage

```python
from src.problems.tsp import TSP
from src.strategies import GreedyStrategy, DynamicProgrammingStrategy

# Create problem instance
tsp = TSP.generate_random_instance(15, seed=42)

# Solve using different strategies  
greedy_result = tsp.solve(GreedyStrategy())
dp_result = tsp.solve(DynamicProgrammingStrategy())

# Compare results
print(f"Greedy: cost={greedy_result.cost:.2f}, time={greedy_result.time_elapsed:.4f}s")
print(f"DP: cost={dp_result.cost:.2f}, time={dp_result.time_elapsed:.4f}s")
```

### Comprehensive Benchmark

```python
from src.benchmark.benchmark_runner import BenchmarkRunner, BenchmarkConfig
from src.problems.tsp import TSP
from src.strategies import *

# Configure benchmark
config = BenchmarkConfig(
    problem_sizes=[10, 20, 30, 40],
    num_trials=5,
    timeout_seconds=60
)

# Run benchmark
runner = BenchmarkRunner(config)
strategies = [GreedyStrategy(), DynamicProgrammingStrategy(), BacktrackingStrategy()]
results = runner.run_benchmark(TSP, strategies)

# Analyze and visualize
from src.benchmark.performance_analyzer import PerformanceAnalyzer
from src.visualization.result_plotter import ResultPlotter

analyzer = PerformanceAnalyzer(results)
plotter = ResultPlotter(results)

# Generate comprehensive report
analyzer.export_analysis('analysis.xlsx')
plotter.generate_report('report/')
```

## 📈 Features

### 🧠 Multiple Algorithm Strategies
- **5 distinct approaches** with different time/quality trade-offs
- **Configurable parameters** for each strategy
- **Strategy-specific optimizations** for each problem type

### 🔬 Comprehensive Benchmarking
- **Automated performance testing** across problem sizes
- **Statistical analysis** with multiple trials
- **Resource monitoring** (time, memory, CPU usage)
- **Configurable timeouts** and limits

### 📊 Advanced Analytics
- **Performance comparisons** across strategies
- **Scalability analysis** with growth rate calculations
- **Pareto frontier analysis** for time vs. quality trade-offs
- **Statistical significance testing**

### 🎨 Rich Visualizations
- **Interactive dashboards** with Plotly
- **Performance comparison charts**
- **Scalability heatmaps**
- **Success rate analysis**

### 🗄️ Dataset Generation
- **Multiple dataset types** per problem (random, clustered, etc.)
- **Scalable problem instances** from small to large
- **Real-world inspired distributions**

## 📋 Algorithm Details

### Greedy Strategies
| Problem | Approach | Time Complexity | Quality |
|---------|----------|----------------|---------|
| TSP | Nearest Neighbor | O(n²) | ~25% above optimal |
| Knapsack | Value/Weight Ratio | O(n log n) | Good approximation |
| Graph Matching | Heaviest Edge First | O(E log E) | 2-approximation |

### Dynamic Programming
| Problem | Approach | Time Complexity | Space Complexity |
|---------|----------|----------------|------------------|
| TSP | Held-Karp | O(n²2ⁿ) | O(n2ⁿ) |
| Knapsack | 2D Table | O(nW) | O(nW) |
| Graph Matching | Bitmask DP | O(n²2ⁿ) | O(2ⁿ) |

### Advanced Techniques
- **Branch & Bound**: Intelligent pruning with lower/upper bounds
- **Backtracking**: Constraint propagation and variable ordering
- **Divide & Conquer**: Problem-specific partitioning strategies

## 🎯 Use Cases

### 📚 Educational
- **Algorithm comparison** and analysis
- **Performance trade-off** understanding
- **Computational complexity** demonstration

### 🔬 Research
- **Benchmark standardization** for new algorithms
- **Performance baseline** establishment
- **Algorithm behavior** analysis

### 🏭 Industrial
- **Algorithm selection** for specific problem instances
- **Performance prediction** and capacity planning
- **Solution quality** vs. **time budget** optimization

## 📖 Examples

### Simple Comparison
```python
# Quick algorithm comparison
python examples/simple_usage.py
```

### Full Benchmark Suite
```python
# Comprehensive performance analysis
python examples/complete_benchmark.py
```

### Custom Problem
```python
# Implement your own optimization problem
from src.core.base_problem import OptimizationProblem

class MyProblem(OptimizationProblem):
    # Implement required methods
    pass
```

## 📚 Documentation

- **[Getting Started](docs/Getting_Started.md)**: Installation and basic usage
- **[API Reference](docs/API_Reference.md)**: Comprehensive API documentation
- **[Examples](examples/)**: Code examples and tutorials

## 🚦 Performance Expectations

| Problem Size | Greedy | DP | Backtracking | Branch & Bound |
|--------------|--------|----|--------------|--------------| 
| Small (≤20) | Instant | Fast | Slow | Medium |
| Medium (≤50) | Instant | Slow* | Very Slow* | Slow* |
| Large (≤100) | Instant | N/A** | N/A** | N/A** |

*May timeout depending on problem instance  
**Not feasible for these algorithms

## 🔧 Configuration

### Benchmark Settings
```python
config = BenchmarkConfig(
    problem_sizes=[5, 10, 15, 20],     # Problem dimensions to test
    num_trials=3,                       # Statistical reliability
    timeout_seconds=60,                 # Per-algorithm timeout
    memory_limit_mb=1024,              # Memory constraint
)
```

### Strategy Parameters
```python
# Customize algorithm behavior
strategy = GreedyStrategy()
strategy.set_parameters(
    selection_criteria="min_cost",
    randomization=False
)
```

## 🏆 Results

The framework generates multiple types of output:

1. **Raw Results**: JSON files with detailed performance data
2. **Analysis Reports**: Excel files with statistical analysis
3. **Visualizations**: Interactive HTML dashboards and static plots
4. **Summary Tables**: Performance comparisons and rankings

## 📄 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Areas for enhancement:
- Additional optimization problems
- New algorithmic strategies  
- Performance optimizations
- Visualization improvements
- Documentation enhancements
#   D A A _ 3 0 _ P R O J E C T  
 