"""
Real-world data loaders for optimization problems
"""
from typing import List, Dict, Any, Optional
import os
import json
from pathlib import Path

from ..problems.tsp import TSP
from ..problems.knapsack import Knapsack
from ..problems.graph_matching import GraphMatching


class RealWorldLoader:
    """Loads real-world datasets for optimization problems"""
    
    @staticmethod
    def load_tsp_from_tsp_lib(filepath: str) -> TSP:
        """Load TSP instance from TSPLIB format"""
        tsp = TSP()
        coordinates = []
        
        with open(filepath, 'r') as f:
            reading_coords = False
            for line in f:
                line = line.strip()
                
                if line == "NODE_COORD_SECTION":
                    reading_coords = True
                    continue
                elif line == "EOF":
                    break
                elif reading_coords and line:
                    parts = line.split()
                    if len(parts) >= 3:
                        x, y = float(parts[1]), float(parts[2])
                        coordinates.append([x, y])
        
        tsp.load_data({'coordinates': coordinates})
        return tsp
    
    @staticmethod
    def load_knapsack_from_file(filepath: str) -> Knapsack:
        """Load knapsack instance from file"""
        return Knapsack.from_file(filepath)
    
    @staticmethod
    def load_graph_from_edgelist(filepath: str) -> GraphMatching:
        """Load graph matching instance from edge list file"""
        return GraphMatching.from_file(filepath)
    
    @staticmethod
    def get_sample_datasets() -> Dict[str, List[str]]:
        """Get list of available sample datasets"""
        datasets = {
            'tsp': [],
            'knapsack': [],
            'graph_matching': []
        }
        
        # Check for sample data files
        data_dir = Path("data")
        if data_dir.exists():
            for file_path in data_dir.rglob("*.txt"):
                if "tsp" in str(file_path):
                    datasets['tsp'].append(str(file_path))
                elif "knapsack" in str(file_path):
                    datasets['knapsack'].append(str(file_path))
                elif "graph" in str(file_path):
                    datasets['graph_matching'].append(str(file_path))
        
        return datasets
    
    @staticmethod
    def create_sample_data():
        """Create sample data files for testing"""
        from .generators import DatasetGenerator
        
        # Create sample TSP data
        tsp_data = DatasetGenerator.generate_tsp_datasets([5, 10], 1, "data/samples/tsp")
        
        # Create sample knapsack data
        knapsack_data = DatasetGenerator.generate_knapsack_datasets([5, 10], 1, "data/samples/knapsack")
        
        # Create sample graph data
        graph_data = DatasetGenerator.generate_graph_matching_datasets([4, 6], 1, "data/samples/graph")
        
        return {
            'tsp': tsp_data,
            'knapsack': knapsack_data,
            'graph_matching': graph_data
        }
