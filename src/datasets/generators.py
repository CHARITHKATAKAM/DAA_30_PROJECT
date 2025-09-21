"""
Dataset generators for different problem types
"""
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Any, Optional
import random
import json
from pathlib import Path

from ..problems.tsp import TSP
from ..problems.knapsack import Knapsack
from ..problems.graph_matching import GraphMatching


class DatasetGenerator:
    """Generates various types of datasets for benchmarking"""
    
    @staticmethod
    def generate_tsp_datasets(sizes: List[int], 
                             num_instances: int = 5,
                             output_dir: str = "data/tsp") -> Dict[str, List[str]]:
        """Generate TSP datasets with different characteristics"""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        datasets = {
            'random_uniform': [],
            'clustered': [],
            'circular': [],
            'grid': []
        }
        
        for size in sizes:
            for instance in range(num_instances):
                # Random uniform distribution
                coords = np.random.uniform(0, 100, (size, 2))
                filename = f"{output_dir}/random_uniform_{size}_{instance}.txt"
                DatasetGenerator._save_tsp_coordinates(coords, filename)
                datasets['random_uniform'].append(filename)
                
                # Clustered distribution
                coords = DatasetGenerator._generate_clustered_tsp(size)
                filename = f"{output_dir}/clustered_{size}_{instance}.txt"
                DatasetGenerator._save_tsp_coordinates(coords, filename)
                datasets['clustered'].append(filename)
                
                # Circular distribution
                coords = DatasetGenerator._generate_circular_tsp(size)
                filename = f"{output_dir}/circular_{size}_{instance}.txt"
                DatasetGenerator._save_tsp_coordinates(coords, filename)
                datasets['circular'].append(filename)
                
                # Grid distribution
                if size <= 100:  # Grid only for smaller instances
                    coords = DatasetGenerator._generate_grid_tsp(size)
                    filename = f"{output_dir}/grid_{size}_{instance}.txt"
                    DatasetGenerator._save_tsp_coordinates(coords, filename)
                    datasets['grid'].append(filename)
        
        return datasets
    
    @staticmethod
    def generate_knapsack_datasets(sizes: List[int],
                                  num_instances: int = 5,
                                  output_dir: str = "data/knapsack") -> Dict[str, List[str]]:
        """Generate knapsack datasets with different characteristics"""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        datasets = {
            'uncorrelated': [],
            'weakly_correlated': [],
            'strongly_correlated': [],
            'inverse_correlated': []
        }
        
        for size in sizes:
            for instance in range(num_instances):
                # Uncorrelated: random weights and values
                weights = np.random.randint(1, 100, size)
                values = np.random.randint(1, 100, size)
                capacity = int(0.5 * np.sum(weights))
                
                filename = f"{output_dir}/uncorrelated_{size}_{instance}.txt"
                DatasetGenerator._save_knapsack_data(weights, values, capacity, filename)
                datasets['uncorrelated'].append(filename)
                
                # Weakly correlated: values loosely related to weights
                weights = np.random.randint(1, 100, size)
                values = weights + np.random.randint(-10, 11, size)
                values = np.maximum(values, 1)  # Ensure positive values
                capacity = int(0.5 * np.sum(weights))
                
                filename = f"{output_dir}/weakly_correlated_{size}_{instance}.txt"
                DatasetGenerator._save_knapsack_data(weights, values, capacity, filename)
                datasets['weakly_correlated'].append(filename)
                
                # Strongly correlated: values strongly related to weights
                weights = np.random.randint(1, 100, size)
                values = weights + 10
                capacity = int(0.5 * np.sum(weights))
                
                filename = f"{output_dir}/strongly_correlated_{size}_{instance}.txt"
                DatasetGenerator._save_knapsack_data(weights, values, capacity, filename)
                datasets['strongly_correlated'].append(filename)
                
                # Inverse correlated: high weight = low value
                weights = np.random.randint(1, 100, size)
                values = 101 - weights
                capacity = int(0.5 * np.sum(weights))
                
                filename = f"{output_dir}/inverse_correlated_{size}_{instance}.txt"
                DatasetGenerator._save_knapsack_data(weights, values, capacity, filename)
                datasets['inverse_correlated'].append(filename)
        
        return datasets
    
    @staticmethod
    def generate_graph_matching_datasets(sizes: List[int],
                                       num_instances: int = 5,
                                       output_dir: str = "data/graph_matching") -> Dict[str, List[str]]:
        """Generate graph matching datasets"""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        datasets = {
            'random': [],
            'scale_free': [],
            'small_world': [],
            'complete': []
        }
        
        for size in sizes:
            for instance in range(num_instances):
                # Random graph
                p = min(0.3, 10.0 / size)  # Adjust density for larger graphs
                G = nx.erdos_renyi_graph(size, p, seed=instance)
                for u, v in G.edges():
                    G[u][v]['weight'] = np.random.uniform(1, 10)
                
                filename = f"{output_dir}/random_{size}_{instance}.txt"
                DatasetGenerator._save_graph_data(G, filename)
                datasets['random'].append(filename)
                
                # Scale-free graph
                if size >= 3:
                    G = nx.barabasi_albert_graph(size, min(3, size//2), seed=instance)
                    for u, v in G.edges():
                        G[u][v]['weight'] = np.random.uniform(1, 10)
                    
                    filename = f"{output_dir}/scale_free_{size}_{instance}.txt"
                    DatasetGenerator._save_graph_data(G, filename)
                    datasets['scale_free'].append(filename)
                
                # Small world graph
                if size >= 4:
                    k = min(4, size//2)
                    p = 0.3
                    G = nx.watts_strogatz_graph(size, k, p, seed=instance)
                    for u, v in G.edges():
                        G[u][v]['weight'] = np.random.uniform(1, 10)
                    
                    filename = f"{output_dir}/small_world_{size}_{instance}.txt"
                    DatasetGenerator._save_graph_data(G, filename)
                    datasets['small_world'].append(filename)
                
                # Complete graph (for smaller instances only)
                if size <= 20:
                    G = nx.complete_graph(size)
                    for u, v in G.edges():
                        G[u][v]['weight'] = np.random.uniform(1, 10)
                    
                    filename = f"{output_dir}/complete_{size}_{instance}.txt"
                    DatasetGenerator._save_graph_data(G, filename)
                    datasets['complete'].append(filename)
        
        return datasets
    
    @staticmethod
    def _generate_clustered_tsp(size: int, num_clusters: int = None) -> np.ndarray:
        """Generate TSP instance with clustered cities"""
        if num_clusters is None:
            num_clusters = max(2, size // 10)
        
        # Generate cluster centers
        cluster_centers = np.random.uniform(0, 100, (num_clusters, 2))
        
        # Assign cities to clusters
        cities = []
        cities_per_cluster = size // num_clusters
        remainder = size % num_clusters
        
        for i in range(num_clusters):
            cluster_size = cities_per_cluster + (1 if i < remainder else 0)
            center = cluster_centers[i]
            
            # Generate cities around cluster center
            for _ in range(cluster_size):
                # Random offset within cluster radius
                angle = np.random.uniform(0, 2 * np.pi)
                radius = np.random.exponential(5)  # Exponential for realistic clustering
                
                x = center[0] + radius * np.cos(angle)
                y = center[1] + radius * np.sin(angle)
                
                # Keep within bounds
                x = np.clip(x, 0, 100)
                y = np.clip(y, 0, 100)
                
                cities.append([x, y])
        
        return np.array(cities)
    
    @staticmethod
    def _generate_circular_tsp(size: int) -> np.ndarray:
        """Generate TSP instance with cities on a circle"""
        angles = np.linspace(0, 2 * np.pi, size, endpoint=False)
        # Add some randomness
        angles += np.random.normal(0, 0.1, size)
        
        radius = 30 + np.random.normal(0, 5, size)  # Variable radius
        
        x = 50 + radius * np.cos(angles)  # Center at (50, 50)
        y = 50 + radius * np.sin(angles)
        
        return np.array(list(zip(x, y)))
    
    @staticmethod
    def _generate_grid_tsp(size: int) -> np.ndarray:
        """Generate TSP instance on a grid"""
        grid_size = int(np.ceil(np.sqrt(size)))
        cities = []
        
        for i in range(size):
            row = i // grid_size
            col = i % grid_size
            
            # Add noise to grid positions
            x = col * (100 / grid_size) + np.random.normal(0, 2)
            y = row * (100 / grid_size) + np.random.normal(0, 2)
            
            cities.append([x, y])
        
        return np.array(cities)
    
    @staticmethod
    def _save_tsp_coordinates(coords: np.ndarray, filename: str):
        """Save TSP coordinates to file"""
        with open(filename, 'w') as f:
            for x, y in coords:
                f.write(f"{x:.6f} {y:.6f}\n")
    
    @staticmethod
    def _save_knapsack_data(weights: np.ndarray, values: np.ndarray, 
                           capacity: int, filename: str):
        """Save knapsack data to file"""
        with open(filename, 'w') as f:
            f.write(f"{capacity}\n")
            for w, v in zip(weights, values):
                f.write(f"{w} {v}\n")
    
    @staticmethod
    def _save_graph_data(graph: nx.Graph, filename: str):
        """Save graph data to file"""
        with open(filename, 'w') as f:
            for u, v, data in graph.edges(data=True):
                weight = data.get('weight', 1.0)
                f.write(f"{u} {v} {weight:.6f}\n")
    
    @staticmethod
    def generate_benchmark_suite(output_dir: str = "data") -> Dict[str, Dict]:
        """Generate complete benchmark suite"""
        print("Generating comprehensive benchmark suite...")
        
        # Define problem sizes
        small_sizes = [5, 10, 15, 20]
        medium_sizes = [25, 30, 40, 50]
        large_sizes = [75, 100, 150, 200]
        
        suite = {}
        
        # TSP datasets
        print("  Generating TSP datasets...")
        tsp_sizes = small_sizes + medium_sizes + large_sizes[:2]  # Up to 150
        suite['tsp'] = DatasetGenerator.generate_tsp_datasets(
            tsp_sizes, num_instances=3, output_dir=f"{output_dir}/tsp"
        )
        
        # Knapsack datasets
        print("  Generating Knapsack datasets...")
        knapsack_sizes = small_sizes + medium_sizes + large_sizes
        suite['knapsack'] = DatasetGenerator.generate_knapsack_datasets(
            knapsack_sizes, num_instances=3, output_dir=f"{output_dir}/knapsack"
        )
        
        # Graph matching datasets
        print("  Generating Graph Matching datasets...")
        graph_sizes = small_sizes + medium_sizes[:2]  # Up to 30 for matching
        suite['graph_matching'] = DatasetGenerator.generate_graph_matching_datasets(
            graph_sizes, num_instances=3, output_dir=f"{output_dir}/graph_matching"
        )
        
        # Save suite metadata
        metadata_file = f"{output_dir}/benchmark_suite_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(suite, f, indent=2)
        
        print(f"Benchmark suite generated in {output_dir}/")
        print(f"Metadata saved to {metadata_file}")
        
        return suite
