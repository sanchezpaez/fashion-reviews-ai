"""
Data loading and processing module.
Handles CSV file loading and data preprocessing.
"""

import pandas as pd
from typing import List, Tuple
from ..config.settings import Config

class DataLoader:
    """Handles loading and preprocessing of fashion review data."""
    
    def __init__(self):
        self.reviews_df = None
        self.review_texts = None
    
    def load_reviews(self) -> pd.DataFrame:
        """Load reviews from CSV file."""
        try:
            self.reviews_df = pd.read_csv(Config.CSV_FILE_PATH)
            print("Dataset loaded successfully!")
            print(f"Number of reviews: {len(self.reviews_df)}")
            print(self.reviews_df.head())
            return self.reviews_df
        except Exception as e:
            raise FileNotFoundError(f"Error loading CSV file: {e}")
    
    def preprocess_texts(self, limit: int = None) -> List[str]:
        """
        Extract and preprocess review texts.
        
        Args:
            limit: Maximum number of reviews to process (default from config)
        
        Returns:
            List of cleaned review texts
        """
        if self.reviews_df is None:
            raise ValueError("Reviews not loaded. Call load_reviews() first.")
        
        # Extract review texts, handling missing values
        raw_texts = self.reviews_df['Review Text'].fillna('').tolist()
        
        # Filter out empty texts
        clean_texts = [text.strip() for text in raw_texts if text.strip()]
        
        # Apply limit
        limit = limit or Config.MAX_REVIEWS_LIMIT
        self.review_texts = clean_texts[:limit]
        
        print(f"Processing {len(self.review_texts)} reviews...")
        return self.review_texts
    
    def get_review_metadata(self, indices: List[int] = None) -> List[dict]:
        """
        Extract metadata for reviews.
        
        Args:
            indices: Specific review indices to extract metadata for
        
        Returns:
            List of metadata dictionaries
        """
        if self.reviews_df is None:
            raise ValueError("Reviews not loaded. Call load_reviews() first.")
        
        if indices is None:
            indices = range(len(self.review_texts or []))
        
        metadata = []
        for i in indices:
            if i < len(self.reviews_df):
                review_data = self.reviews_df.iloc[i]
                meta = {
                    "rating": float(review_data.get('Rating', 0)),
                    "clothing_id": int(review_data.get('Clothing ID', 0)),
                    "age": int(review_data.get('Age', 0)) if pd.notna(review_data.get('Age', 0)) else 0,
                    "title": str(review_data.get('Title', '')),
                    "recommended": bool(review_data.get('Recommended IND', False)),
                    "department": str(review_data.get('Department Name', '')),
                    "class_name": str(review_data.get('Class Name', '')),
                    "positive_feedback": int(review_data.get('Positive Feedback Count', 0))
                }
                metadata.append(meta)
        
        return metadata
    
    def get_reviews_subset(self, count: int = None) -> Tuple[List[str], pd.DataFrame]:
        """
        Get a subset of reviews and corresponding DataFrame.
        
        Args:
            count: Number of reviews to return
        
        Returns:
            Tuple of (review_texts, dataframe_subset)
        """
        if not self.review_texts:
            raise ValueError("Review texts not processed. Call preprocess_texts() first.")
        
        count = count or len(self.review_texts)
        subset_texts = self.review_texts[:count]
        subset_df = self.reviews_df.head(count)
        
        return subset_texts, subset_df