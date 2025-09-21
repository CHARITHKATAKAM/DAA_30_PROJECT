"""
Visualization tools for benchmark results
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from ..benchmark.benchmark_runner import BenchmarkResult
from ..benchmark.performance_analyzer import PerformanceAnalyzer


class ResultPlotter:
    """Creates visualizations for benchmark results"""
    
    def __init__(self, results: List[BenchmarkResult]):
        self.results = results
        self.analyzer = PerformanceAnalyzer(results)
        
        # Set plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_performance_comparison(self, 
                                  problem_name: str,
                                  metric: str = 'wall_time',
                                  log_scale: bool = False,
                                  save_path: Optional[str] = None) -> plt.Figure:
        """Plot performance comparison across strategies"""
        comparison_df = self.analyzer.compare_strategies(problem_name, metric)
        
        if comparison_df.empty:
            print(f"No data for problem: {problem_name}")
            return None
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        strategies = comparison_df['strategy_name'].unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(strategies)))
        
        for i, strategy in enumerate(strategies):
            strategy_data = comparison_df[comparison_df['strategy_name'] == strategy]
            
            x = strategy_data['problem_size']
            y = strategy_data[f'{metric}_mean']
            yerr = strategy_data[f'{metric}_std']
            
            ax.errorbar(x, y, yerr=yerr, label=strategy, 
                       marker='o', linewidth=2, capsize=5, color=colors[i])
        
        ax.set_xlabel('Problem Size')
        ax.set_ylabel(f'{metric.replace("_", " ").title()}')
        ax.set_title(f'{problem_name}: {metric.replace("_", " ").title()} vs Problem Size')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if log_scale:
            ax.set_yscale('log')
            ax.set_xscale('log')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_scalability_heatmap(self, 
                                metric: str = 'wall_time',
                                save_path: Optional[str] = None) -> plt.Figure:
        """Plot scalability heatmap showing growth rates"""
        scalability_df = self.analyzer.get_scalability_analysis(metric)
        
        if scalability_df.empty:
            print("No scalability data available")
            return None
        
        # Pivot for heatmap
        pivot_df = scalability_df.pivot_table(
            values='growth_rate',
            index=['problem_name', 'strategy_name'],
            columns=['from_size', 'to_size'],
            aggfunc='mean'
        )
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        sns.heatmap(pivot_df, annot=True, fmt='.2f', cmap='RdYlBu_r',
                   center=1.0, ax=ax, cbar_kws={'label': 'Growth Rate'})
        
        ax.set_title(f'Algorithm Scalability: {metric.replace("_", " ").title()} Growth Rates')
        ax.set_xlabel('Problem Size Transition')
        ax.set_ylabel('Problem - Strategy')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_pareto_frontier(self, 
                           problem_name: str,
                           x_metric: str = 'wall_time',
                           y_metric: str = 'solution_cost',
                           save_path: Optional[str] = None) -> plt.Figure:
        """Plot Pareto frontier (trade-off analysis)"""
        pareto_df = self.analyzer.find_pareto_frontier(problem_name, x_metric, y_metric)
        
        # Get all points for comparison
        problem_df = self.analyzer.df[
            (self.analyzer.df['problem_name'] == problem_name) & 
            (self.analyzer.df['success'] == True)
        ]
        
        if problem_df.empty:
            print(f"No data for problem: {problem_name}")
            return None
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot all points
        for strategy in problem_df['strategy_name'].unique():
            strategy_data = problem_df[problem_df['strategy_name'] == strategy]
            ax.scatter(strategy_data[x_metric], strategy_data[y_metric], 
                      label=strategy, alpha=0.6, s=60)
        
        # Highlight Pareto frontier
        if not pareto_df.empty:
            pareto_sorted = pareto_df.sort_values(x_metric)
            ax.plot(pareto_sorted[x_metric], pareto_sorted[y_metric], 
                   'r-', linewidth=3, alpha=0.8, label='Pareto Frontier')
            ax.scatter(pareto_sorted[x_metric], pareto_sorted[y_metric], 
                      c='red', s=100, marker='*', edgecolors='black', 
                      linewidths=1, label='Pareto Optimal')
        
        ax.set_xlabel(f'{x_metric.replace("_", " ").title()}')
        ax.set_ylabel(f'{y_metric.replace("_", " ").title()}')
        ax.set_title(f'{problem_name}: Pareto Frontier Analysis')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_success_rates(self, save_path: Optional[str] = None) -> plt.Figure:
        """Plot success rates by problem and strategy"""
        success_df = self.analyzer.get_success_rates()
        
        if success_df.empty:
            print("No success rate data available")
            return None
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create grouped bar chart
        problems = success_df['problem_name'].unique()
        strategies = success_df['strategy_name'].unique()
        
        x = np.arange(len(problems))
        width = 0.8 / len(strategies)
        
        for i, strategy in enumerate(strategies):
            strategy_data = []
            for problem in problems:
                rate = success_df[
                    (success_df['problem_name'] == problem) & 
                    (success_df['strategy_name'] == strategy)
                ]['success_rate']
                strategy_data.append(rate.iloc[0] if not rate.empty else 0)
            
            ax.bar(x + i * width, strategy_data, width, label=strategy)
        
        ax.set_xlabel('Problem')
        ax.set_ylabel('Success Rate')
        ax.set_title('Algorithm Success Rates by Problem')
        ax.set_xticks(x + width * (len(strategies) - 1) / 2)
        ax.set_xticklabels(problems)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, 1.05)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_interactive_dashboard(self) -> go.Figure:
        """Create interactive Plotly dashboard"""
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Performance vs Size', 'Success Rates', 
                           'Memory Usage', 'Solution Quality'),
            specs=[[{"secondary_y": False}, {"type": "bar"}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        successful_df = self.analyzer.df[self.analyzer.df['success'] == True]
        
        if successful_df.empty:
            return fig
        
        # Performance vs Size (top-left)
        for strategy in successful_df['strategy_name'].unique():
            strategy_data = successful_df[successful_df['strategy_name'] == strategy]
            perf_summary = strategy_data.groupby('problem_size')['wall_time'].mean()
            
            fig.add_trace(
                go.Scatter(x=perf_summary.index, y=perf_summary.values,
                          mode='lines+markers', name=f'{strategy} (Time)',
                          line=dict(width=3)),
                row=1, col=1
            )
        
        # Success Rates (top-right)
        success_df = self.analyzer.get_success_rates()
        if not success_df.empty:
            for strategy in success_df['strategy_name'].unique():
                strategy_success = success_df[success_df['strategy_name'] == strategy]
                
                fig.add_trace(
                    go.Bar(x=strategy_success['problem_name'], 
                          y=strategy_success['success_rate'],
                          name=f'{strategy} (Success)'),
                    row=1, col=2
                )
        
        # Memory Usage (bottom-left)
        for strategy in successful_df['strategy_name'].unique():
            strategy_data = successful_df[successful_df['strategy_name'] == strategy]
            memory_summary = strategy_data.groupby('problem_size')['peak_memory_mb'].mean()
            
            fig.add_trace(
                go.Scatter(x=memory_summary.index, y=memory_summary.values,
                          mode='lines+markers', name=f'{strategy} (Memory)',
                          line=dict(width=3)),
                row=2, col=1
            )
        
        # Solution Quality (bottom-right)
        for strategy in successful_df['strategy_name'].unique():
            strategy_data = successful_df[successful_df['strategy_name'] == strategy]
            quality_summary = strategy_data.groupby('problem_size')['solution_cost'].mean()
            
            fig.add_trace(
                go.Scatter(x=quality_summary.index, y=quality_summary.values,
                          mode='lines+markers', name=f'{strategy} (Quality)',
                          line=dict(width=3)),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title_text="Combinatorial Optimization Performance Dashboard",
            showlegend=True,
            height=800
        )
        
        fig.update_xaxes(title_text="Problem Size", row=1, col=1)
        fig.update_xaxes(title_text="Problem", row=1, col=2)
        fig.update_xaxes(title_text="Problem Size", row=2, col=1)
        fig.update_xaxes(title_text="Problem Size", row=2, col=2)
        
        fig.update_yaxes(title_text="Time (s)", row=1, col=1)
        fig.update_yaxes(title_text="Success Rate", row=1, col=2)
        fig.update_yaxes(title_text="Memory (MB)", row=2, col=1)
        fig.update_yaxes(title_text="Cost", row=2, col=2)
        
        return fig
    
    def generate_report(self, output_dir: str = "report"):
        """Generate comprehensive visual report"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"Generating visual report in {output_dir}/")
        
        problems = set(r.problem_name for r in self.results)
        
        # Performance comparison for each problem
        for problem in problems:
            print(f"  Creating performance plot for {problem}")
            fig = self.plot_performance_comparison(
                problem, save_path=f"{output_dir}/{problem}_performance.png"
            )
            if fig:
                plt.close(fig)
        
        # Scalability heatmap
        print("  Creating scalability heatmap")
        fig = self.plot_scalability_heatmap(
            save_path=f"{output_dir}/scalability_heatmap.png"
        )
        if fig:
            plt.close(fig)
        
        # Success rates
        print("  Creating success rates plot")
        fig = self.plot_success_rates(
            save_path=f"{output_dir}/success_rates.png"
        )
        if fig:
            plt.close(fig)
        
        # Pareto frontiers for each problem
        for problem in problems:
            print(f"  Creating Pareto frontier for {problem}")
            fig = self.plot_pareto_frontier(
                problem, save_path=f"{output_dir}/{problem}_pareto.png"
            )
            if fig:
                plt.close(fig)
        
        # Interactive dashboard
        print("  Creating interactive dashboard")
        dashboard = self.create_interactive_dashboard()
        dashboard.write_html(f"{output_dir}/interactive_dashboard.html")
        
        print(f"Report generated in {output_dir}/")
        print(f"Open {output_dir}/interactive_dashboard.html for interactive analysis")
