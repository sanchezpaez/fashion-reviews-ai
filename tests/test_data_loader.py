"""
Tests for the data loader module.
"""

import pytest
import pandas as pd
import sys
import os
import tempfile

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fashion_reviews_analyzer.data.loader import DataLoader

class TestDataLoader:
    """Test cases for DataLoader class."""
    
    def test_init(self):
        """Test DataLoader initialization."""
        loader = DataLoader()
        assert loader.reviews_df is None
    
    def test_load_reviews_with_real_file(self, temp_csv_file):
        """Test loading reviews from CSV file."""
        # Patch the CSV_FILE_PATH to use our temp file
        from fashion_reviews_analyzer.config.settings import Config
        original_path = Config.CSV_FILE_PATH
        Config.CSV_FILE_PATH = temp_csv_file
        
        try:
            loader = DataLoader()
            df = loader.load_reviews()
            
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 3
            assert 'Review Text' in df.columns
            assert 'Rating' in df.columns
        finally:
            Config.CSV_FILE_PATH = original_path
    
    def test_load_reviews_file_not_found(self):
        """Test loading with non-existent file."""
        from fashion_reviews_analyzer.config.settings import Config
        original_path = Config.CSV_FILE_PATH
        Config.CSV_FILE_PATH = 'non_existent_file.csv'
        
        try:
            loader = DataLoader()
            with pytest.raises(FileNotFoundError):
                loader.load_reviews()
        finally:
            Config.CSV_FILE_PATH = original_path
    
    def test_preprocess_texts(self, temp_csv_file):
        """Test text preprocessing."""
        from fashion_reviews_analyzer.config.settings import Config
        original_path = Config.CSV_FILE_PATH
        Config.CSV_FILE_PATH = temp_csv_file
        
        try:
            loader = DataLoader()
            loader.load_reviews()
            texts = loader.preprocess_texts(limit=2)
            
            assert len(texts) == 2
            assert all(isinstance(text, str) for text in texts)
        finally:
            Config.CSV_FILE_PATH = original_path
    
    def test_preprocess_texts_no_data(self):
        """Test preprocessing without loaded data."""
        loader = DataLoader()
        
        with pytest.raises(ValueError, match="Reviews not loaded"):
            loader.preprocess_texts()
    
    def test_get_review_metadata(self, temp_csv_file):
        """Test metadata extraction."""
        from fashion_reviews_analyzer.config.settings import Config
        original_path = Config.CSV_FILE_PATH
        Config.CSV_FILE_PATH = temp_csv_file
        
        try:
            loader = DataLoader()
            loader.load_reviews()
            # Need to call preprocess_texts first to populate review_texts
            loader.preprocess_texts()
            metadata = loader.get_review_metadata()
            
            assert len(metadata) == 3
            assert all(isinstance(meta, dict) for meta in metadata)
            assert 'rating' in metadata[0]
            assert 'department' in metadata[0]
        finally:
            Config.CSV_FILE_PATH = original_path
    
    def test_get_reviews_subset(self, temp_csv_file):
        """Test getting subset of reviews."""
        from fashion_reviews_analyzer.config.settings import Config
        original_path = Config.CSV_FILE_PATH
        Config.CSV_FILE_PATH = temp_csv_file
        
        try:
            loader = DataLoader()
            loader.load_reviews()
            # Need to call preprocess_texts first to populate review_texts
            loader.preprocess_texts()
            texts, df_subset = loader.get_reviews_subset(count=2)
            
            assert len(texts) == 2
            assert len(df_subset) == 2
            assert isinstance(df_subset, pd.DataFrame)
        finally:
            Config.CSV_FILE_PATH = original_path