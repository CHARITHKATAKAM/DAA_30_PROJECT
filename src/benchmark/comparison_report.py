"""
Comparison report generator for benchmark results
"""
from typing import List, Dict, Any
import pandas as pd
from .benchmark_runner import BenchmarkResult


class ComparisonReport:
    """Generates comparison reports from benchmark results"""
    
    def __init__(self, results: List[BenchmarkResult]):
        self.results = results
    
    def generate_summary_report(self) -> Dict[str, Any]:
        """Generate a summary comparison report"""
        if not self.results:
            return {}
        
        # Group by problem and strategy
        summary = {}
        
        for result in self.results:
            if not result.success:
                continue
                
            key = f"{result.problem_name}_{result.strategy_name}"
            
            if key not in summary:
                summary[key] = {
                    'problem': result.problem_name,
                    'strategy': result.strategy_name,
                    'sizes': [],
                    'costs': [],
                    'times': [],
                    'iterations': []
                }
            
            summary[key]['sizes'].append(result.problem_size)
            summary[key]['costs'].append(result.solution_cost)
            summary[key]['times'].append(result.time_elapsed)
            summary[key]['iterations'].append(result.iterations)
        
        # Calculate averages
        for key, data in summary.items():
            data['avg_cost'] = sum(data['costs']) / len(data['costs'])
            data['avg_time'] = sum(data['times']) / len(data['times'])
            data['avg_iterations'] = sum(data['iterations']) / len(data['iterations'])
            data['min_cost'] = min(data['costs'])
            data['max_cost'] = max(data['costs'])
        
        return summary
    
    def get_best_strategies(self) -> Dict[str, str]:
        """Get the best strategy for each problem type"""
        summary = self.generate_summary_report()
        best_strategies = {}
        
        # Group by problem
        problems = {}
        for key, data in summary.items():
            problem = data['problem']
            if problem not in problems:
                problems[problem] = []
            problems[problem].append(data)
        
        # Find best strategy for each problem
        for problem, strategies in problems.items():
            best_strategy = min(strategies, key=lambda x: x['avg_cost'])
            best_strategies[problem] = best_strategy['strategy']
        
        return best_strategies
    
    def get_performance_ranking(self) -> List[Dict[str, Any]]:
        """Get performance ranking of all strategies"""
        summary = self.generate_summary_report()
        
        # Calculate overall performance score (lower is better)
        rankings = []
        for key, data in summary.items():
            # Normalize cost and time (assuming lower is better)
            # This is a simple scoring - in practice you might want more sophisticated metrics
            score = data['avg_cost'] * data['avg_time']
            
            rankings.append({
                'problem': data['problem'],
                'strategy': data['strategy'],
                'avg_cost': data['avg_cost'],
                'avg_time': data['avg_time'],
                'avg_iterations': data['avg_iterations'],
                'performance_score': score
            })
        
        # Sort by performance score
        rankings.sort(key=lambda x: x['performance_score'])
        
        return rankings
