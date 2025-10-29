"""
Simple test runner script.
Run tests without needing pytest installation in some environments.
"""

import sys
import os
import unittest

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def run_basic_tests():
    """Run basic functionality tests without pytest."""
    
    print("=" * 60)
    print("BASIC FUNCTIONALITY TESTS")
    print("=" * 60)
    
    # Test 1: Data Loader
    print("\n1. Testing Data Loader...")
    try:
        from fashion_reviews_analyzer.data.loader import DataLoader
        import pandas as pd
        
        loader = DataLoader()
        
        # Test validation method exists
        sample_df = pd.DataFrame({
            'Review Text': ['Great product', 'Good quality'],
            'Rating': [5, 4],
            'Title': ['Excellent', 'Good'],
            'Department Name': ['Tops', 'Dresses'],
            'Age': [25, 30],
            'Recommended IND': [1, 1]
        })
        
        # Test that DataLoader can be instantiated
        assert hasattr(loader, 'load_csv')
        assert hasattr(loader, 'preprocess_texts')
        
        print("   ✅ Data Loader: PASSED")
        
    except Exception as e:
        print(f"   ❌ Data Loader: FAILED - {e}")
    
    # Test 2: Configuration
    print("\n2. Testing Configuration...")
    try:
        from fashion_reviews_analyzer.config.settings import Config
        
        assert hasattr(Config, 'EMBEDDING_MODEL')
        assert hasattr(Config, 'BATCH_SIZE')
        assert Config.BATCH_SIZE > 0
        
        print("   ✅ Configuration: PASSED")
        
    except Exception as e:
        print(f"   ❌ Configuration: FAILED - {e}")
    
    # Test 3: Embedding Generator (without API call)
    print("\n3. Testing Embedding Generator (structure)...")
    try:
        # Test without actual API token
        import os
        original_token = os.environ.get('OPENAI_API_TOKEN')
        os.environ['OPENAI_API_TOKEN'] = 'test-token'
        
        from fashion_reviews_analyzer.embeddings.generator import EmbeddingGenerator
        
        generator = EmbeddingGenerator()
        
        # Test validation function
        valid_embeddings = [[0.1] * 1536, [0.2] * 1536]
        invalid_embeddings = [[0.1] * 100, [0.2] * 1536]
        
        validated = generator.validate_embeddings(invalid_embeddings)
        assert len(validated) == 1  # Only the valid one
        
        # Test array conversion
        import numpy as np
        array = generator.embeddings_to_array(valid_embeddings)
        assert isinstance(array, np.ndarray)
        assert array.shape == (2, 1536)
        
        # Restore original token
        if original_token:
            os.environ['OPENAI_API_TOKEN'] = original_token
        else:
            del os.environ['OPENAI_API_TOKEN']
        
        print("   ✅ Embedding Generator: PASSED")
        
    except Exception as e:
        print(f"   ❌ Embedding Generator: FAILED - {e}")
    
    # Test 4: Plot Generator (structure)
    print("\n4. Testing Plot Generator (structure)...")
    try:
        from fashion_reviews_analyzer.visualization.plots import PlotGenerator
        import pandas as pd
        
        generator = PlotGenerator()
        assert generator.plots_created == []
        
        # Test proportional sampling
        test_df = pd.DataFrame({
            'Rating': [1, 2, 3, 4, 5, 5, 5],
            'Title': [f'Review {i}' for i in range(7)]
        })
        
        selected = generator._get_proportional_sample_by_rating(test_df, max_samples=3)
        assert len(selected) <= 3
        assert all(isinstance(idx, int) for idx in selected)
        
        print("   ✅ Plot Generator: PASSED")
        
    except Exception as e:
        print(f"   ❌ Plot Generator: FAILED - {e}")
    
    print("\n" + "=" * 60)
    print("BASIC TESTS COMPLETED")
    print("=" * 60)
    print("\nTo run full tests with mocking, install pytest:")
    print("pip install pytest")
    print("pytest tests/")

if __name__ == "__main__":
    run_basic_tests()