"""
Performance analysis tools for benchmark results
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import asdict
import statistics

from .benchmark_runner import BenchmarkResult


class PerformanceAnalyzer:
    """Analyzes and compares performance across strategies and problem sizes"""
    
    def __init__(self, results: List[BenchmarkResult]):
        self.results = results
        self.df = self._results_to_dataframe()
    
    def _results_to_dataframe(self) -> pd.DataFrame:
        """Convert benchmark results to pandas DataFrame"""
        data = []
        for result in self.results:
            row = asdict(result)
            data.append(row)
        
        return pd.DataFrame(data)
    
    def get_success_rates(self) -> pd.DataFrame:
        """Calculate success rates by problem and strategy"""
        success_df = self.df.groupby(['problem_name', 'strategy_name']).agg({
            'success': ['count', 'sum']
        }).round(3)
        
        success_df.columns = ['total_runs', 'successful_runs']
        success_df['success_rate'] = (
            success_df['successful_runs'] / success_df['total_runs']
        ).round(3)
        
        return success_df.reset_index()
    
    def get_performance_summary(self, group_by: List[str] = None) -> pd.DataFrame:
        """Get performance summary statistics"""
        if group_by is None:
            group_by = ['problem_name', 'strategy_name', 'problem_size']
        
        # Filter only successful runs
        successful_df = self.df[self.df['success'] == True].copy()
        
        if successful_df.empty:
            return pd.DataFrame()
        
        summary = successful_df.groupby(group_by).agg({
            'wall_time': ['mean', 'std', 'min', 'max'],
            'peak_memory_mb': ['mean', 'std', 'min', 'max'],
            'solution_cost': ['mean', 'std', 'min', 'max'],
            'iterations': ['mean', 'std', 'min', 'max'],
            'success': 'count'
        }).round(4)
        
        # Flatten column names
        summary.columns = ['_'.join(col).strip() for col in summary.columns]
        summary = summary.rename(columns={'success_count': 'num_trials'})
        
        return summary.reset_index()
    
    def compare_strategies(self, 
                          problem_name: str, 
                          metric: str = 'wall_time') -> pd.DataFrame:
        """Compare strategies for a specific problem"""
        problem_df = self.df[
            (self.df['problem_name'] == problem_name) & 
            (self.df['success'] == True)
        ].copy()
        
        if problem_df.empty:
            return pd.DataFrame()
        
        comparison = problem_df.groupby(['strategy_name', 'problem_size']).agg({
            metric: ['mean', 'std', 'min', 'max'],
            'success': 'count'
        }).round(4)
        
        comparison.columns = ['_'.join(col).strip() for col in comparison.columns]
        comparison = comparison.rename(columns={'success_count': 'trials'})
        
        return comparison.reset_index()
    
    def get_scalability_analysis(self, 
                                metric: str = 'wall_time') -> pd.DataFrame:
        """Analyze how each strategy scales with problem size"""
        successful_df = self.df[self.df['success'] == True].copy()
        
        if successful_df.empty:
            return pd.DataFrame()
        
        scalability = successful_df.groupby(['problem_name', 'strategy_name', 'problem_size']).agg({
            metric: 'mean'
        }).reset_index()
        
        # Calculate growth rate between consecutive sizes
        growth_rates = []
        
        for problem in scalability['problem_name'].unique():
            for strategy in scalability['strategy_name'].unique():
                subset = scalability[
                    (scalability['problem_name'] == problem) &
                    (scalability['strategy_name'] == strategy)
                ].sort_values('problem_size')
                
                if len(subset) > 1:
                    sizes = subset['problem_size'].values
                    values = subset[metric].values
                    
                    for i in range(1, len(sizes)):
                        size_ratio = sizes[i] / sizes[i-1]
                        value_ratio = values[i] / values[i-1]
                        growth_rate = value_ratio / size_ratio
                        
                        growth_rates.append({
                            'problem_name': problem,
                            'strategy_name': strategy,
                            'from_size': sizes[i-1],
                            'to_size': sizes[i],
                            'size_ratio': size_ratio,
                            'value_ratio': value_ratio,
                            'growth_rate': growth_rate
                        })
        
        return pd.DataFrame(growth_rates)
    
    def find_pareto_frontier(self, 
                           problem_name: str,
                           x_metric: str = 'wall_time',
                           y_metric: str = 'solution_cost') -> pd.DataFrame:
        """Find Pareto frontier of strategies (time vs quality trade-off)"""
        problem_df = self.df[
            (self.df['problem_name'] == problem_name) & 
            (self.df['success'] == True)
        ].copy()
        
        if problem_df.empty:
            return pd.DataFrame()
        
        # Get average performance for each strategy-size combination
        performance = problem_df.groupby(['strategy_name', 'problem_size']).agg({
            x_metric: 'mean',
            y_metric: 'mean'
        }).reset_index()
        
        pareto_points = []
        
        for size in performance['problem_size'].unique():
            size_df = performance[performance['problem_size'] == size].copy()
            
            # For each point, check if it's dominated
            for idx, row in size_df.iterrows():
                is_pareto = True
                
                for _, other_row in size_df.iterrows():
                    if (other_row[x_metric] <= row[x_metric] and 
                        other_row[y_metric] <= row[y_metric] and
                        (other_row[x_metric] < row[x_metric] or 
                         other_row[y_metric] < row[y_metric])):
                        is_pareto = False
                        break
                
                if is_pareto:
                    pareto_points.append({
                        'strategy_name': row['strategy_name'],
                        'problem_size': row['problem_size'],
                        x_metric: row[x_metric],
                        y_metric: row[y_metric],
                        'is_pareto': True
                    })
        
        return pd.DataFrame(pareto_points)
    
    def get_statistical_significance(self, 
                                   problem_name: str,
                                   metric: str = 'wall_time',
                                   alpha: float = 0.05) -> pd.DataFrame:
        """Perform statistical significance tests between strategies"""
        from scipy import stats
        
        problem_df = self.df[
            (self.df['problem_name'] == problem_name) & 
            (self.df['success'] == True)
        ].copy()
        
        if problem_df.empty:
            return pd.DataFrame()
        
        results = []
        strategies = problem_df['strategy_name'].unique()
        
        for size in problem_df['problem_size'].unique():
            size_df = problem_df[problem_df['problem_size'] == size]
            
            for i, strategy1 in enumerate(strategies):
                for j, strategy2 in enumerate(strategies[i+1:], i+1):
                    data1 = size_df[size_df['strategy_name'] == strategy1][metric]
                    data2 = size_df[size_df['strategy_name'] == strategy2][metric]
                    
                    if len(data1) > 1 and len(data2) > 1:
                        # Perform t-test
                        statistic, p_value = stats.ttest_ind(data1, data2)
                        
                        results.append({
                            'problem_size': size,
                            'strategy1': strategy1,
                            'strategy2': strategy2,
                            'statistic': statistic,
                            'p_value': p_value,
                            'significant': p_value < alpha,
                            'strategy1_mean': data1.mean(),
                            'strategy2_mean': data2.mean(),
                            'strategy1_std': data1.std(),
                            'strategy2_std': data2.std()
                        })
        
        return pd.DataFrame(results)
    
    def get_algorithm_rankings(self, 
                             metric: str = 'wall_time',
                             ascending: bool = True) -> pd.DataFrame:
        """Rank algorithms by performance metric"""
        successful_df = self.df[self.df['success'] == True].copy()
        
        if successful_df.empty:
            return pd.DataFrame()
        
        # Calculate average performance
        avg_performance = successful_df.groupby(['problem_name', 'strategy_name']).agg({
            metric: 'mean'
        }).reset_index()
        
        rankings = []
        
        for problem in avg_performance['problem_name'].unique():
            problem_data = avg_performance[
                avg_performance['problem_name'] == problem
            ].sort_values(metric, ascending=ascending)
            
            for rank, (_, row) in enumerate(problem_data.iterrows(), 1):
                rankings.append({
                    'problem_name': problem,
                    'strategy_name': row['strategy_name'],
                    'rank': rank,
                    f'avg_{metric}': row[metric]
                })
        
        return pd.DataFrame(rankings)
    
    def get_robustness_analysis(self) -> pd.DataFrame:
        """Analyze robustness (consistency) of algorithms"""
        successful_df = self.df[self.df['success'] == True].copy()
        
        if successful_df.empty:
            return pd.DataFrame()
        
        robustness = successful_df.groupby(['problem_name', 'strategy_name']).agg({
            'wall_time': ['mean', 'std', lambda x: x.std() / x.mean()],  # CV
            'solution_cost': ['mean', 'std', lambda x: x.std() / x.mean()],
            'peak_memory_mb': ['mean', 'std'],
            'success': 'count'
        }).round(4)
        
        # Flatten column names
        robustness.columns = ['_'.join(col).strip() for col in robustness.columns]
        
        # Rename coefficient of variation columns
        robustness = robustness.rename(columns={
            'wall_time_<lambda>': 'wall_time_cv',
            'solution_cost_<lambda>': 'solution_cost_cv',
            'success_count': 'num_trials'
        })
        
        return robustness.reset_index()
    
    def export_analysis(self, filename: str):
        """Export complete analysis to Excel file"""
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # Write each analysis to different sheets
            self.get_success_rates().to_excel(writer, sheet_name='Success_Rates', index=False)
            self.get_performance_summary().to_excel(writer, sheet_name='Performance_Summary', index=False)
            self.get_scalability_analysis().to_excel(writer, sheet_name='Scalability', index=False)
            self.get_algorithm_rankings().to_excel(writer, sheet_name='Rankings', index=False)
            self.get_robustness_analysis().to_excel(writer, sheet_name='Robustness', index=False)
            
            # Raw data
            self.df.to_excel(writer, sheet_name='Raw_Data', index=False)
        
        print(f"Analysis exported to {filename}")
