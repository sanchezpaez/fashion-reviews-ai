"""
Integration tests for the complete system workflow.
"""

import pytest
import sys
import os
import tempfile
from unittest.mock import patch, Mock

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fashion_reviews_analyzer.data.loader import DataLoader
from fashion_reviews_analyzer.embeddings.generator import EmbeddingGenerator
from fashion_reviews_analyzer.database.chromadb_client import ChromaDBClient
from fashion_reviews_analyzer.visualization.plots import PlotGenerator

class TestSystemIntegration:
    """Integration tests for the complete system."""
    
    def test_full_pipeline_mock(self, temp_csv_file, temp_chromadb_path, sample_embeddings):
        """Test the complete pipeline with mocked components."""
        
        # 1. Load data
        from fashion_reviews_analyzer.config.settings import Config
        original_path = Config.CSV_FILE_PATH
        Config.CSV_FILE_PATH = temp_csv_file
        
        try:
            loader = DataLoader()
            df = loader.load_reviews()
            texts = loader.preprocess_texts(limit=3)
            
            assert len(texts) == 3
            
            # 2. Generate embeddings (mocked)
            with patch.dict(os.environ, {'OPENAI_API_TOKEN': 'test-token'}), \
                 patch('fashion_reviews_analyzer.embeddings.generator.OpenAI') as mock_openai:
                
                # Mock OpenAI response
                mock_response = Mock()
                mock_response.model_dump.return_value = {
                    'data': [{'embedding': emb} for emb in sample_embeddings]
                }
                mock_openai.return_value.embeddings.create.return_value = mock_response
                
                generator = EmbeddingGenerator()
                embeddings = generator.generate_embeddings(texts)
                
                assert len(embeddings) == 3
                assert all(len(emb) == 1536 for emb in embeddings)
            
            # 3. Store in ChromaDB
            with patch('fashion_reviews_analyzer.database.chromadb_client.Config.CHROMADB_PATH', temp_chromadb_path):
                db_client = ChromaDBClient()
                collection = db_client.setup_collection(date_suffix=False)
                
                # Get metadata using the actual method (after preprocessing)
                metadatas = loader.get_review_metadata()
                
                success = db_client.populate_collection(embeddings, texts, metadatas)
                assert success
                
                # Test query
                query_result = db_client.query_similar(embeddings[0], n_results=2)
                assert 'documents' in query_result
                assert len(query_result['documents'][0]) <= 2
                
                # Test stats
                stats = db_client.get_collection_stats()
                assert stats['total_items'] == 3
                assert 'average_rating' in stats
            
            # 4. Create visualizations
            import numpy as np
            import matplotlib
            matplotlib.use('Agg')  # Non-interactive backend
            
            embeddings_array = np.array(embeddings)
            plot_generator = PlotGenerator()
            
            with patch('matplotlib.pyplot.savefig'), \
                 patch('matplotlib.pyplot.close'):
                
                # Get the DataFrame subset that was actually used
                _, df_subset = loader.get_reviews_subset(count=3)
                
                embeddings_2d = plot_generator.create_tsne_visualization(
                    embeddings_array,
                    df_subset,
                    save_plots=False
                )
                
                assert embeddings_2d.shape == (3, 2)
        
        finally:
            Config.CSV_FILE_PATH = original_path
    
    def test_data_validation_pipeline(self):
        """Test data validation throughout the pipeline."""
        # Test that DataLoader requires data to be loaded before processing
        loader = DataLoader()
        
        with pytest.raises(ValueError, match="Reviews not loaded"):
            loader.preprocess_texts()
    
    def test_embedding_validation_pipeline(self, temp_chromadb_path):
        """Test embedding validation in the pipeline."""
        with patch.dict(os.environ, {'OPENAI_API_TOKEN': 'test-token'}):
            generator = EmbeddingGenerator()
            
            # Test with invalid embeddings (wrong dimensions)
            invalid_embeddings = [[0.1] * 100, [0.2] * 100]  # Wrong dimension
            validated = generator.validate_embeddings(invalid_embeddings)
            
            assert len(validated) == 0  # All should be filtered out
    
    def test_error_handling_pipeline(self, temp_csv_file):
        """Test error handling throughout the pipeline."""
        # Test file loading error
        from fashion_reviews_analyzer.config.settings import Config
        original_path = Config.CSV_FILE_PATH
        Config.CSV_FILE_PATH = 'non_existent_file.csv'
        
        try:
            loader = DataLoader()
            with pytest.raises(FileNotFoundError):
                loader.load_reviews()
        finally:
            Config.CSV_FILE_PATH = original_path
        
        # Test ChromaDB without initialization
        db_client = ChromaDBClient()
        
        with pytest.raises(ValueError, match="Collection not initialized"):
            db_client.query_similar([0.1, 0.2, 0.3])
    
    def test_configuration_validation(self):
        """Test that configuration is properly validated."""
        from fashion_reviews_analyzer.config.settings import Config
        
        # Test that required config values exist (using actual names)
        assert hasattr(Config, 'OPENAI_MODEL')  # not EMBEDDING_MODEL
        assert hasattr(Config, 'BATCH_SIZE')
        assert hasattr(Config, 'EMBEDDING_DIMENSION')  # not EXPECTED_EMBEDDING_DIM
        assert hasattr(Config, 'CHROMADB_PATH')
        
        # Test reasonable values
        assert Config.BATCH_SIZE > 0
        assert Config.EMBEDDING_DIMENSION > 0