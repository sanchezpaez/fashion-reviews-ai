"""
Tests for the visualization module.
"""

import pytest
import sys
import os
import numpy as np
import pandas as pd
from unittest.mock import patch, Mock
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fashion_reviews_analyzer.visualization.plots import PlotGenerator

class TestPlotGenerator:
    """Test cases for PlotGenerator class."""
    
    def test_init(self):
        """Test PlotGenerator initialization."""
        generator = PlotGenerator()
        assert generator.plots_created == []
    
    def test_create_tsne_visualization_success(self, sample_reviews_data):
        """Test successful t-SNE visualization creation."""
        generator = PlotGenerator()
        
        # Create sample embeddings (50 dims to avoid t-SNE issues in tests)
        embeddings_array = np.random.rand(3, 50)
        
        with patch('matplotlib.pyplot.savefig'), \
             patch('matplotlib.pyplot.close'), \
             patch('matplotlib.pyplot.show'):
            
            embeddings_2d = generator.create_tsne_visualization(
                embeddings_array, 
                sample_reviews_data, 
                save_plots=False
            )
            
            assert embeddings_2d.shape == (3, 2)
            assert isinstance(embeddings_2d, np.ndarray)
    
    def test_create_tsne_insufficient_features(self, sample_reviews_data):
        """Test t-SNE with insufficient features raises error."""
        generator = PlotGenerator()
        
        # Only 1 feature - should fail
        embeddings_array = np.random.rand(3, 1)
        
        with pytest.raises(ValueError, match="Cannot run t-SNE"):
            generator.create_tsne_visualization(embeddings_array, sample_reviews_data)
    
    def test_proportional_sample_by_rating(self, sample_reviews_data):
        """Test proportional sampling by rating."""
        generator = PlotGenerator()
        
        # Create more diverse rating data
        test_df = pd.DataFrame({
            'Rating': [1, 2, 3, 4, 4, 5, 5, 5, 5, 5],
            'Title': [f'Review {i}' for i in range(10)]
        })
        
        selected_indices = generator._get_proportional_sample_by_rating(test_df, max_samples=5)
        
        assert len(selected_indices) <= 5
        assert all(isinstance(idx, int) for idx in selected_indices)
        assert all(0 <= idx < len(test_df) for idx in selected_indices)
    
    def test_proportional_sample_small_dataset(self):
        """Test proportional sampling with dataset smaller than max_samples."""
        generator = PlotGenerator()
        
        small_df = pd.DataFrame({
            'Rating': [4, 5],
            'Title': ['Review 1', 'Review 2']
        })
        
        selected_indices = generator._get_proportional_sample_by_rating(small_df, max_samples=5)
        
        assert len(selected_indices) == 2  # Should return all indices
        assert selected_indices == [0, 1]
    
    def test_create_statistics_plot(self):
        """Test statistics plot creation."""
        generator = PlotGenerator()
        
        stats = {
            'total_items': 100,
            'average_rating': 4.2,
            'recommended_percentage': 85.0,
            'average_age': 32.5,
            'department_distribution': {
                'Tops': 50,
                'Dresses': 30,
                'Bottoms': 20
            },
            'collection_name': 'test_collection'
        }
        
        with patch('matplotlib.pyplot.savefig'), \
             patch('matplotlib.pyplot.close'), \
             patch('matplotlib.pyplot.show'):
            
            generator.create_statistics_plot(stats)
            
            # Should create a plot file
            assert len(generator.plots_created) == 1
            assert 'system_statistics.png' in generator.plots_created[0]
    
    def test_get_created_plots(self):
        """Test getting list of created plots."""
        generator = PlotGenerator()
        generator.plots_created = ['plot1.png', 'plot2.png']
        
        plots = generator.get_created_plots()
        
        assert plots == ['plot1.png', 'plot2.png']
        assert plots is not generator.plots_created  # Should be a copy
    
    @patch('sklearn.manifold.TSNE')
    def test_tsne_fallback_to_pca(self, mock_tsne, sample_reviews_data):
        """Test fallback to PCA when t-SNE fails."""
        generator = PlotGenerator()
        
        # Mock t-SNE to raise an error
        mock_tsne.return_value.fit_transform.side_effect = Exception("t-SNE failed")
        
        embeddings_array = np.random.rand(3, 50)
        
        with patch('matplotlib.pyplot.savefig'), \
             patch('matplotlib.pyplot.close'), \
             patch('sklearn.decomposition.PCA') as mock_pca:
            
            mock_pca.return_value.fit_transform.return_value = np.random.rand(3, 2)
            
            embeddings_2d = generator.create_tsne_visualization(
                embeddings_array,
                sample_reviews_data,
                save_plots=False
            )
            
            assert embeddings_2d.shape == (3, 2)
            mock_pca.assert_called_once()  # PCA should be used as fallback