"""
Tests for the ChromaDB client module.
"""

import pytest
import sys
import os
import tempfile
from unittest.mock import Mock, patch

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fashion_reviews_analyzer.database.chromadb_client import ChromaDBClient

class TestChromaDBClient:
    """Test cases for ChromaDBClient class."""
    
    def test_init(self, temp_chromadb_path):
        """Test ChromaDBClient initialization."""
        with patch('fashion_reviews_analyzer.database.chromadb_client.Config.CHROMADB_PATH', temp_chromadb_path):
            client = ChromaDBClient()
            assert client.client is not None
            assert client.collection is None
    
    def test_setup_collection_new(self, temp_chromadb_path):
        """Test setting up a new collection."""
        with patch('fashion_reviews_analyzer.database.chromadb_client.Config.CHROMADB_PATH', temp_chromadb_path):
            client = ChromaDBClient()
            collection = client.setup_collection(date_suffix=False)
            
            assert collection is not None
            assert client.collection_name is not None
    
    def test_populate_collection_success(self, temp_chromadb_path, sample_embeddings):
        """Test successful collection population."""
        with patch('fashion_reviews_analyzer.database.chromadb_client.Config.CHROMADB_PATH', temp_chromadb_path):
            client = ChromaDBClient()
            client.setup_collection(date_suffix=False)
            
            documents = ["doc1", "doc2", "doc3"]
            metadatas = [
                {"rating": 5, "department": "Dresses"},
                {"rating": 4, "department": "Tops"},
                {"rating": 5, "department": "Bottoms"}
            ]
            
            result = client.populate_collection(sample_embeddings, documents, metadatas)
            assert result is True
    
    def test_populate_collection_no_setup(self, sample_embeddings):
        """Test populate collection without setup raises error."""
        client = ChromaDBClient()
        
        with pytest.raises(ValueError, match="Collection not initialized"):
            client.populate_collection(sample_embeddings, ["doc1"], [{"rating": 5}])
    
    def test_query_similar(self, temp_chromadb_path, sample_embeddings):
        """Test similarity query."""
        with patch('fashion_reviews_analyzer.database.chromadb_client.Config.CHROMADB_PATH', temp_chromadb_path):
            client = ChromaDBClient()
            client.setup_collection(date_suffix=False)
            
            # Populate with test data
            documents = ["doc1", "doc2", "doc3"]
            metadatas = [
                {"rating": 5, "department": "Dresses"},
                {"rating": 4, "department": "Tops"},
                {"rating": 5, "department": "Bottoms"}
            ]
            client.populate_collection(sample_embeddings, documents, metadatas)
            
            # Query
            query_embedding = [0.15, 0.25, 0.35] * 512
            results = client.query_similar(query_embedding, n_results=2)
            
            assert 'documents' in results
            assert 'metadatas' in results
            assert 'distances' in results
            assert len(results['documents'][0]) <= 2
    
    def test_get_collection_stats(self, temp_chromadb_path, sample_embeddings):
        """Test collection statistics."""
        with patch('fashion_reviews_analyzer.database.chromadb_client.Config.CHROMADB_PATH', temp_chromadb_path):
            client = ChromaDBClient()
            client.setup_collection(date_suffix=False)
            
            # Populate with test data
            documents = ["doc1", "doc2", "doc3"]
            metadatas = [
                {"rating": 5, "department": "Dresses", "age": 25, "recommended": True},
                {"rating": 4, "department": "Tops", "age": 30, "recommended": True},
                {"rating": 5, "department": "Bottoms", "age": 35, "recommended": False}
            ]
            client.populate_collection(sample_embeddings, documents, metadatas)
            
            stats = client.get_collection_stats()
            
            assert stats['total_items'] == 3
            assert stats['average_rating'] == pytest.approx(4.67, rel=1e-2)
            assert stats['recommended_percentage'] == pytest.approx(66.67, rel=1e-2)
            assert 'department_distribution' in stats
    
    def test_query_no_setup(self):
        """Test query without setup raises error."""
        client = ChromaDBClient()
        
        with pytest.raises(ValueError, match="Collection not initialized"):
            client.query_similar([0.1, 0.2, 0.3])
    
    def test_stats_no_setup(self):
        """Test stats without setup raises error."""
        client = ChromaDBClient()
        
        with pytest.raises(ValueError, match="Collection not initialized"):
            client.get_collection_stats()