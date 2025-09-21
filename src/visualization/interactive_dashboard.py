"""
Interactive dashboard for visualization
"""
from typing import List, Dict, Any
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

from ..benchmark.benchmark_runner import BenchmarkResult


class InteractiveDashboard:
    """Creates interactive dashboards for benchmark results"""
    
    def __init__(self, results: List[BenchmarkResult]):
        self.results = results
    
    def create_performance_dashboard(self) -> go.Figure:
        """Create an interactive performance dashboard"""
        if not self.results:
            return go.Figure()
        
        # Convert results to DataFrame for easier manipulation
        df = pd.DataFrame([
            {
                'problem': r.problem_name,
                'strategy': r.strategy_name,
                'size': r.problem_size,
                'cost': r.solution_cost,
                'time': r.time_elapsed,
                'iterations': r.iterations,
                'success': r.success
            }
            for r in self.results if r.success
        ])
        
        if df.empty:
            return go.Figure()
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Performance vs Size', 'Success Rates', 
                           'Time Distribution', 'Cost Distribution'),
            specs=[[{"secondary_y": False}, {"type": "bar"}],
                   [{"type": "box"}, {"type": "box"}]]
        )
        
        # Performance vs Size
        for strategy in df['strategy'].unique():
            strategy_data = df[df['strategy'] == strategy]
            avg_performance = strategy_data.groupby('size')['time'].mean()
            
            fig.add_trace(
                go.Scatter(x=avg_performance.index, y=avg_performance.values,
                          mode='lines+markers', name=f'{strategy} (Time)',
                          line=dict(width=3)),
                row=1, col=1
            )
        
        # Success Rates
        success_rates = df.groupby(['problem', 'strategy']).size().reset_index(name='count')
        for problem in success_rates['problem'].unique():
            problem_data = success_rates[success_rates['problem'] == problem]
            
            fig.add_trace(
                go.Bar(x=problem_data['strategy'], y=problem_data['count'],
                      name=f'{problem} (Success)'),
                row=1, col=2
            )
        
        # Time Distribution
        for strategy in df['strategy'].unique():
            strategy_times = df[df['strategy'] == strategy]['time']
            
            fig.add_trace(
                go.Box(y=strategy_times, name=strategy),
                row=2, col=1
            )
        
        # Cost Distribution
        for strategy in df['strategy'].unique():
            strategy_costs = df[df['strategy'] == strategy]['cost']
            
            fig.add_trace(
                go.Box(y=strategy_costs, name=strategy),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title_text="Combinatorial Optimization Performance Dashboard",
            showlegend=True,
            height=800
        )
        
        return fig
    
    def create_comparison_chart(self) -> go.Figure:
        """Create a comparison chart showing strategy performance"""
        if not self.results:
            return go.Figure()
        
        # Group results by problem and strategy
        comparison_data = {}
        
        for result in self.results:
            if not result.success:
                continue
                
            key = f"{result.problem_name}_{result.strategy_name}"
            if key not in comparison_data:
                comparison_data[key] = {
                    'problem': result.problem_name,
                    'strategy': result.strategy_name,
                    'costs': [],
                    'times': []
                }
            
            comparison_data[key]['costs'].append(result.solution_cost)
            comparison_data[key]['times'].append(result.time_elapsed)
        
        # Create bar chart
        fig = go.Figure()
        
        strategies = list(set(data['strategy'] for data in comparison_data.values()))
        problems = list(set(data['problem'] for data in comparison_data.values()))
        
        for i, strategy in enumerate(strategies):
            costs = []
            for problem in problems:
                key = f"{problem}_{strategy}"
                if key in comparison_data:
                    avg_cost = sum(comparison_data[key]['costs']) / len(comparison_data[key]['costs'])
                    costs.append(avg_cost)
                else:
                    costs.append(0)
            
            fig.add_trace(go.Bar(
                name=strategy,
                x=problems,
                y=costs
            ))
        
        fig.update_layout(
            title="Average Cost by Strategy and Problem",
            xaxis_title="Problem",
            yaxis_title="Average Cost",
            barmode='group'
        )
        
        return fig
