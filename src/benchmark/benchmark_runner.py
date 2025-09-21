"""
Benchmark runner for comparing optimization strategies
"""
import time
import psutil
import gc
from typing import List, Dict, Any, Type, Optional
from dataclasses import dataclass, asdict
import json
from pathlib import Path

from ..core.base_problem import OptimizationProblem
from ..core.base_strategy import OptimizationStrategy
from ..core.result import OptimizationResult


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark runs"""
    problem_sizes: List[int]
    num_trials: int = 3
    timeout_seconds: float = 300.0
    memory_limit_mb: float = 1024.0
    save_results: bool = True
    results_dir: str = "results"


@dataclass 
class SystemMetrics:
    """System resource usage metrics"""
    peak_memory_mb: float
    avg_cpu_percent: float
    wall_time: float
    user_time: float
    system_time: float


@dataclass
class BenchmarkResult:
    """Complete benchmark result for one problem-strategy combination"""
    problem_name: str
    strategy_name: str
    problem_size: int
    trial_number: int
    success: bool
    error_message: Optional[str]
    
    # Solution metrics
    solution_cost: Optional[float]
    solution_value: Optional[float]  # For maximization problems
    iterations: Optional[int]
    
    # Performance metrics
    wall_time: float
    user_time: float
    system_time: float
    peak_memory_mb: float
    cpu_percent: float
    
    # Algorithm-specific metadata
    metadata: Optional[Dict] = None


class BenchmarkRunner:
    """Runs comprehensive benchmarks across problems and strategies"""
    
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.results: List[BenchmarkResult] = []
        
        # Create results directory
        Path(self.config.results_dir).mkdir(exist_ok=True)
    
    def run_benchmark(self, 
                     problem_class: Type[OptimizationProblem],
                     strategies: List[OptimizationStrategy],
                     **problem_kwargs) -> List[BenchmarkResult]:
        """Run benchmark for a problem class with multiple strategies"""
        
        print(f"Running benchmark for {problem_class.__name__}")
        problem_results = []
        
        for size in self.config.problem_sizes:
            print(f"  Problem size: {size}")
            
            for trial in range(self.config.num_trials):
                print(f"    Trial {trial + 1}/{self.config.num_trials}")
                
                # Generate problem instance
                try:
                    problem = problem_class.generate_random_instance(
                        size, seed=trial, **problem_kwargs
                    )
                except Exception as e:
                    print(f"    Failed to generate problem instance: {e}")
                    continue
                
                for strategy in strategies:
                    print(f"      Strategy: {strategy.name}")
                    
                    result = self._run_single_benchmark(
                        problem, strategy, size, trial
                    )
                    problem_results.append(result)
                    self.results.append(result)
                    
                    if result.success:
                        print(f"        ✓ Cost: {result.solution_cost:.2f}, "
                              f"Time: {result.wall_time:.4f}s")
                    else:
                        print(f"        ✗ Error: {result.error_message}")
        
        return problem_results
    
    def _run_single_benchmark(self, 
                             problem: OptimizationProblem,
                             strategy: OptimizationStrategy,
                             size: int,
                             trial: int) -> BenchmarkResult:
        """Run single benchmark iteration with resource monitoring"""
        
        # Initialize result
        result = BenchmarkResult(
            problem_name=problem.name,
            strategy_name=strategy.name,
            problem_size=size,
            trial_number=trial,
            success=False,
            error_message=None,
            solution_cost=None,
            solution_value=None,
            iterations=None,
            wall_time=0.0,
            user_time=0.0,
            system_time=0.0,
            peak_memory_mb=0.0,
            cpu_percent=0.0
        )
        
        try:
            # Start monitoring
            process = psutil.Process()
            initial_memory = process.memory_info().rss / 1024 / 1024
            start_times = process.times()
            start_wall_time = time.time()
            
            # Force garbage collection before benchmark
            gc.collect()
            
            # Run the algorithm with timeout
            optimization_result = self._run_with_timeout(
                problem, strategy, self.config.timeout_seconds
            )
            
            # Stop monitoring
            end_wall_time = time.time()
            end_times = process.times()
            final_memory = process.memory_info().rss / 1024 / 1024
            
            # Calculate metrics
            result.wall_time = end_wall_time - start_wall_time
            result.user_time = end_times.user - start_times.user
            result.system_time = end_times.system - start_times.system
            result.peak_memory_mb = max(final_memory - initial_memory, 0)
            result.cpu_percent = process.cpu_percent()
            
            # Extract solution metrics
            result.solution_cost = optimization_result.cost
            result.iterations = optimization_result.iterations
            result.metadata = optimization_result.metadata
            
            # For maximization problems, extract actual value
            if hasattr(problem, 'get_solution_value'):
                result.solution_value = problem.get_solution_value(
                    optimization_result.solution
                )
            
            result.success = True
            
        except TimeoutError:
            result.error_message = f"Timeout after {self.config.timeout_seconds}s"
        except MemoryError:
            result.error_message = f"Memory limit exceeded ({self.config.memory_limit_mb}MB)"
        except Exception as e:
            result.error_message = str(e)
        
        return result
    
    def _run_with_timeout(self, 
                         problem: OptimizationProblem,
                         strategy: OptimizationStrategy,
                         timeout: float) -> OptimizationResult:
        """Run optimization with timeout"""
        import signal
        
        def timeout_handler(signum, frame):
            raise TimeoutError("Algorithm timeout")
        
        # Set timeout alarm (Unix only)
        try:
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(int(timeout))
            
            result = problem.solve(strategy)
            
            signal.alarm(0)  # Cancel alarm
            return result
            
        except AttributeError:
            # Windows - no SIGALRM, just run normally
            # TODO: Implement threading-based timeout for Windows
            return problem.solve(strategy)
    
    def save_results(self, filename: Optional[str] = None) -> str:
        """Save benchmark results to JSON file"""
        if not filename:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"benchmark_results_{timestamp}.json"
        
        filepath = Path(self.config.results_dir) / filename
        
        # Convert results to dict format
        results_data = {
            'config': asdict(self.config),
            'results': [asdict(result) for result in self.results],
            'summary': self._generate_summary()
        }
        
        with open(filepath, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        print(f"Results saved to {filepath}")
        return str(filepath)
    
    def _generate_summary(self) -> Dict:
        """Generate summary statistics"""
        if not self.results:
            return {}
        
        summary = {
            'total_runs': len(self.results),
            'successful_runs': sum(1 for r in self.results if r.success),
            'problems': list(set(r.problem_name for r in self.results)),
            'strategies': list(set(r.strategy_name for r in self.results)),
            'problem_sizes': list(set(r.problem_size for r in self.results))
        }
        
        # Performance statistics
        successful_results = [r for r in self.results if r.success]
        if successful_results:
            times = [r.wall_time for r in successful_results]
            memories = [r.peak_memory_mb for r in successful_results]
            
            summary.update({
                'avg_time': sum(times) / len(times),
                'min_time': min(times),
                'max_time': max(times),
                'avg_memory': sum(memories) / len(memories),
                'max_memory': max(memories)
            })
        
        return summary
    
    def get_results(self) -> List[BenchmarkResult]:
        """Get all benchmark results"""
        return self.results.copy()
    
    def clear_results(self):
        """Clear all stored results"""
        self.results.clear()
    
    @classmethod
    def load_results(cls, filepath: str) -> 'BenchmarkRunner':
        """Load benchmark results from file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Reconstruct config
        config = BenchmarkConfig(**data['config'])
        runner = cls(config)
        
        # Reconstruct results
        for result_data in data['results']:
            result = BenchmarkResult(**result_data)
            runner.results.append(result)
        
        return runner
