"""
Test configuration and fixtures.
"""

import pytest
import os
import tempfile
import pandas as pd
from typing import Generator

@pytest.fixture
def sample_reviews_data():
    """Sample reviews data for testing."""
    return pd.DataFrame({
        'Review ID': [1, 2, 3],
        'Clothing ID': [101, 102, 103],
        'Age': [25, 30, 35],
        'Title': ['Great dress', 'Comfortable top', 'Nice fit'],
        'Review Text': [
            'This dress is amazing for work. Very comfortable and stylish.',
            'Love this top! So soft and comfortable for everyday wear.',
            'Perfect fit and great quality. Highly recommend this item.'
        ],
        'Rating': [5, 4, 5],
        'Recommended IND': [1, 1, 1],
        'Positive Feedback Count': [10, 5, 8],
        'Division Name': ['General', 'General', 'General'],
        'Department Name': ['Dresses', 'Tops', 'Bottoms'],
        'Class Name': ['Dresses', 'Blouses', 'Pants']
    })

@pytest.fixture
def temp_csv_file(sample_reviews_data):
    """Create a temporary CSV file with sample data."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        sample_reviews_data.to_csv(f.name, index=False)
        yield f.name
    os.unlink(f.name)

@pytest.fixture
def sample_embeddings():
    """Sample embeddings for testing."""
    return [
        [0.1, 0.2, 0.3] * 512,  # 1536 dimensions
        [0.2, 0.3, 0.4] * 512,
        [0.3, 0.4, 0.5] * 512
    ]

@pytest.fixture
def mock_openai_response():
    """Mock OpenAI API response."""
    class MockResponse:
        def __init__(self):
            self.data = [
                type('obj', (object,), {'embedding': [0.1, 0.2, 0.3] * 512})(),
                type('obj', (object,), {'embedding': [0.2, 0.3, 0.4] * 512})(),
                type('obj', (object,), {'embedding': [0.3, 0.4, 0.5] * 512})()
            ]
        
        def model_dump(self):
            return {
                'data': [{'embedding': item.embedding} for item in self.data]
            }
    
    return MockResponse()

@pytest.fixture
def temp_chromadb_path():
    """Temporary ChromaDB path for testing."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    # Cleanup handled by tempfile