# Copilot Instructions - Clothing Embeddings Project

## Project Overview
This is a clothing review embeddings project that processes women's clothing e-commerce reviews to create text embeddings for similarity search and visualization. The core workflow involves loading review data, generating OpenAI embeddings, and performing similarity analysis.

## Architecture & Key Components

### Data Pipeline
- **Input**: `womens_clothes_reviews.csv` - E-commerce reviews with columns: Review ID, Clothing ID, Age, Title, Review Text, Rating, Recommended IND, Positive Feedback Count, Division Name, Department Name, Class Name
- **Processing**: `embed_clothes_reviews.py` - Single script handling the complete pipeline
- **Output**: 2D t-SNE visualizations and similarity search results

### Core Dependencies (inferred from code)
```python
import chromadb          # Vector database (imported but unused)
import pysqlite3         # Database connector (imported but unused)
import pandas as pd      # Data manipulation
from openai import OpenAI # Text embeddings
import numpy as np       # Numerical operations
import matplotlib.pyplot as plt # Visualization
from sklearn.manifold import TSNE # Dimensionality reduction
from scipy.spatial import distance # Similarity calculations
```

## Critical Environment Setup
- **Required**: `OPENAI_API_TOKEN` environment variable must be set
- **Model**: Uses OpenAI's `text-embedding-3-small` model (1536 dimensions)
- **Error Handling**: Script includes helpful error messages for missing API token

## Key Patterns & Conventions

### Data Processing Pattern
```python
# Always check embedding dimensions before processing
expected_dim = 1536
filtered_embeddings = [np.array(row) for row in reviews['Embedding'] if len(row) == expected_dim]
```

### Embedding Generation
- Batch process all review texts at once for efficiency
- Store embeddings directly in DataFrame column
- Handle API responses using `.model_dump()` pattern

### Visualization Approach
- Use t-SNE with `perplexity=5` for small datasets
- Annotate scatter plots with review titles
- Handle mismatched array lengths between titles and embeddings

### Similarity Search Implementation
```python
# Cosine distance is the primary similarity metric
def find_n_closest(query_embedding, embeddings, n):
    distances = []
    for index, embedding in embeddings:
        dist = distance.cosine(query_embedding, embedding)
        distances.append({"distance": dist, "index": index})
    return sorted(distances, key=lambda x: x['distance'])[:n]
```

## Known Issues & Fixes
- **Bug**: `find_n_closest` function expects tuples but receives arrays - needs iteration fix
- **Data Alignment**: Script handles mismatched lengths between titles and embeddings
- **Unused Imports**: ChromaDB and pysqlite3 are imported but not used

## Development Workflow
1. Set `OPENAI_API_TOKEN` environment variable
2. Ensure CSV file is in root directory as `womens_clothing_e-commerce_reviews.csv`
3. Run the complete script - no modular execution needed
4. Output includes console logs and matplotlib visualization

## File Structure
```
clothing_embeddings/
├── embed_clothes_reviews.py    # Main processing script
├── womens_clothes_reviews.csv  # Input data
└── .github/
    └── copilot-instructions.md # This file
```

## AI Assistant Guidelines
- When working with embeddings, always validate dimensions match expected size (1536)
- Use cosine distance for similarity calculations
- Handle OpenAI API responses with proper error checking
- Be aware of potential array length mismatches in visualization code
- No package management files exist - dependencies must be installed manually
- The codebase appears to be experimental/exploratory rather than production-ready