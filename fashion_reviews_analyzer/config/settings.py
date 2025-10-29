"""
Configuration module for fashion reviews analyzer.
Contains environment variables, constants, and settings.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    """Configuration class containing all app settings."""
    
    # OpenAI Configuration
    OPENAI_API_TOKEN = os.environ.get("OPENAI_API_TOKEN")
    OPENAI_MODEL = "text-embedding-3-small"
    EMBEDDING_DIMENSION = 1536
    
    # Data Configuration
    CSV_FILE_PATH = "womens_clothes_reviews.csv"
    BATCH_SIZE = 50
    MAX_REVIEWS_LIMIT = 100  # For testing purposes
    
    # ChromaDB Configuration
    CHROMADB_PATH = "./chroma_db"
    COLLECTION_PREFIX = "fashion_reviews"
    
    # Visualization Configuration
    PLOT_DPI = 300
    PLOT_FORMAT = "png"
    VISUALIZATION_FILE = "reviews_embeddings_visualization.png"
    CLEAN_VISUALIZATION_FILE = "reviews_embeddings_clean.png"
    
    # t-SNE Configuration
    TSNE_COMPONENTS = 2
    TSNE_PERPLEXITY = 5
    TSNE_RANDOM_STATE = 42
    
    # Topic Keywords for Categorization
    TOPIC_KEYWORDS = {
        'quality': ['quality', 'durable', 'well-made', 'construction', 'material'],
        'fit': ['fit', 'size', 'fitting', 'tight', 'loose', 'perfect fit'],
        'style': ['style', 'fashionable', 'trendy', 'design', 'look'],
        'comfort': ['comfortable', 'comfort', 'soft', 'cozy', 'easy to wear']
    }
    
    @classmethod
    def validate_config(cls):
        """Validate required configuration values."""
        if not cls.OPENAI_API_TOKEN or cls.OPENAI_API_TOKEN == "tu_token_aqui_reemplaza_este_texto":
            raise EnvironmentError(
                "OPENAI_API_TOKEN not configured. "
                "Please edit the .env file and add your OpenAI API token."
            )
        
        if not os.path.exists(cls.CSV_FILE_PATH):
            raise FileNotFoundError(f"CSV file not found: {cls.CSV_FILE_PATH}")
        
        return True

# Validate configuration on import
Config.validate_config()