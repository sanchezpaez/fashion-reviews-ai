import chromadb
import sys
import pandas as pd
from openai import OpenAI
import os
from dotenv import load_dotenv
from sklearn.manifold import TSNE
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import distance
from datetime import datetime

# Load environment variables from .env file
load_dotenv()

# Load the dataset
reviews = pd.read_csv("womens_clothes_reviews.csv")

# Display the first few entries
print("Dataset loaded successfully!")
print(f"Number of reviews: {len(reviews)}")
print(reviews.head())

# Use get() to provide a helpful error if the variable is missing
OPENAI_API_TOKEN = os.environ.get("OPENAI_API_TOKEN")
if not OPENAI_API_TOKEN or OPENAI_API_TOKEN == "tu_token_aqui_reemplaza_este_texto":
    raise EnvironmentError(
        "OPENAI_API_TOKEN not configured. "
        "Please edit the .env file and add your OpenAI API token."
    )

client = OpenAI(api_key=OPENAI_API_TOKEN)

# Create and store the embeddings
print("Creating embeddings...")

# Extract review texts, handling missing values and filtering empty ones
review_texts = reviews['Review Text'].fillna('').tolist()
# Filter out empty texts and limit to first 100 reviews for testing
review_texts = [text for text in review_texts if text.strip()][:100]
print(f"Processing {len(review_texts)} reviews...")

try:
    # Process in smaller batches to avoid API limits
    batch_size = 50
    all_embeddings = []
    
    for i in range(0, len(review_texts), batch_size):
        batch = review_texts[i:i+batch_size]
        print(f"Processing batch {i//batch_size + 1}/{(len(review_texts)-1)//batch_size + 1}...")
        
        response = client.embeddings.create(model="text-embedding-3-small", input=batch)
        response_dict = dict(response.model_dump())
        
        batch_embeddings = [data['embedding'] for data in response_dict['data']]
        all_embeddings.extend(batch_embeddings)
    
    # Store embeddings in a list as requested
    embeddings = all_embeddings
    
    print(f"Successfully created {len(embeddings)} embeddings")
    print(f"Embedding dimension: {len(embeddings[0])}")

except Exception as e:
    print(f"An error occurred: {e}")
    raise

# Update review_texts to match the processed embeddings
review_texts = review_texts[:len(embeddings)]

# Ensure all embeddings have the same shape (1536 for text-embedding-3-small)
expected_dim = 1536

# Validate embeddings
if all(len(embedding) == expected_dim for embedding in embeddings):
    print("All embeddings have correct dimensions")
    embeddings_array = np.array(embeddings)
else:
    print("Warning: Some embeddings have incorrect dimensions")
    embeddings = [emb for emb in embeddings if len(emb) == expected_dim]
    embeddings_array = np.array(embeddings)

# Dimensionality reduction & visualization
print("Applying dimensionality reduction...")

# Check if we have enough data for t-SNE
if embeddings_array.shape[1] < 2:
    raise ValueError(
        f"Cannot run t-SNE with n_components=2 on data with only {embeddings_array.shape[1]} feature(s). "
        "Please provide embeddings with at least 2 features (columns)."
    )

# Apply t-SNE for dimensionality reduction to 2D
tsne = TSNE(n_components=2, perplexity=min(5, len(embeddings_array) - 1), random_state=42)
embeddings_2d = tsne.fit_transform(embeddings_array)

print(f"Reduced embeddings to 2D: {embeddings_2d.shape}")

# Plot 2D visualization
plt.figure(figsize=(14, 10))

# Create a scatter plot with colors based on rating if available
colors = []
sizes = []
for i in range(len(embeddings_2d)):
    if i < len(reviews):
        rating = reviews.iloc[i]['Rating']
        colors.append(rating)
        sizes.append(30 + rating * 10)  # Size based on rating
    else:
        colors.append(3)  # Default rating
        sizes.append(50)

scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                     c=colors, s=sizes, alpha=0.6, cmap='viridis')

# Add colorbar
plt.colorbar(scatter, label='Rating (1-5)')

# Add annotations with review titles (limit to avoid overcrowding)
titles = reviews['Title'].fillna('').tolist()
n_points = min(len(titles), embeddings_2d.shape[0], 15)  # Limit to 15 annotations

for i in range(n_points):
    if titles[i]:  # Only annotate non-empty titles
        plt.annotate(titles[i][:25], (embeddings_2d[i, 0], embeddings_2d[i, 1]), 
                    fontsize=7, alpha=0.8, 
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))

plt.title("2D Visualization of Clothing Reviews Embeddings\n(Color = Rating, Size = Rating-based)", 
          fontsize=14, fontweight='bold')
plt.xlabel("t-SNE Component 1", fontsize=12)
plt.ylabel("t-SNE Component 2", fontsize=12)
plt.grid(True, alpha=0.3)

# Save the plot as an image
plot_filename = "reviews_embeddings_visualization.png"
plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
print(f"📊 Plot saved as: {plot_filename}")

# Also save a simplified version without annotations
plt.figure(figsize=(12, 8))
scatter2 = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                      c=colors, s=60, alpha=0.7, cmap='plasma')
plt.colorbar(scatter2, label='Rating (1-5)')
plt.title("Clothing Reviews Embeddings - Clean View", fontsize=14, fontweight='bold')
plt.xlabel("t-SNE Component 1", fontsize=12)
plt.ylabel("t-SNE Component 2", fontsize=12)
plt.grid(True, alpha=0.3)

plot_filename_clean = "reviews_embeddings_clean.png"
plt.savefig(plot_filename_clean, dpi=300, bbox_inches='tight')
print(f"📊 Clean plot saved as: {plot_filename_clean}")

plt.close('all')  # Close all figures to free memory



# Feedback categorization
print("Categorizing reviews by topics...")

def categorize_reviews_by_topic(embeddings, review_texts, topic_keywords):
    """
    Categorize reviews by finding those most similar to topic keywords
    """
    # Create embeddings for topic keywords
    topic_embeddings = {}
    for topic, keywords in topic_keywords.items():
        try:
            response = client.embeddings.create(model="text-embedding-3-small", input=keywords)
            response_dict = dict(response.model_dump())
            topic_embeddings[topic] = [data['embedding'] for data in response_dict['data']]
        except Exception as e:
            print(f"Error creating embeddings for {topic}: {e}")
            continue
    
    # Find reviews most similar to each topic
    categorized_reviews = {}
    
    for topic, topic_embs in topic_embeddings.items():
        topic_similarities = []
        
        # Calculate average topic embedding
        avg_topic_emb = np.mean(topic_embs, axis=0)
        
        # Calculate similarity to each review
        for i, review_emb in enumerate(embeddings):
            similarity = 1 - distance.cosine(avg_topic_emb, review_emb)
            topic_similarities.append((i, similarity, review_texts[i]))
        
        # Get top 3 most similar reviews for this topic
        topic_similarities.sort(key=lambda x: x[1], reverse=True)
        categorized_reviews[topic] = topic_similarities[:3]
    
    return categorized_reviews

# Define topic keywords
topic_keywords = {
    'quality': ['quality', 'durable', 'well-made', 'construction', 'material'],
    'fit': ['fit', 'size', 'fitting', 'tight', 'loose', 'perfect fit'],
    'style': ['style', 'fashionable', 'trendy', 'design', 'look'],
    'comfort': ['comfortable', 'comfort', 'soft', 'cozy', 'easy to wear']
}

# Categorize reviews
review_categories = categorize_reviews_by_topic(embeddings, review_texts, topic_keywords)

# Display results
for topic, reviews_list in review_categories.items():
    print(f"\n=== {topic.upper()} ===")
    for i, (idx, similarity, text) in enumerate(reviews_list, 1):
        print(f"{i}. (Similarity: {similarity:.3f}) {text[:100]}...")

def create_embeddings(texts):
    """Helper function to create embeddings for given texts"""
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    response_dict = dict(response.model_dump())
    return [data['embedding'] for data in response_dict['data']]

# Similarity search function
def find_n_closest(query_embedding, embeddings, review_texts, n=3):
    """
    Find the n most similar reviews to a given query embedding
    
    Args:
        query_embedding: The embedding vector of the query
        embeddings: List of embedding vectors to search through
        review_texts: List of corresponding review texts
        n: Number of closest reviews to return
    
    Returns:
        List of dictionaries with distance, index, and review text
    """
    distances = []
    for index, embedding in enumerate(embeddings):
        dist = distance.cosine(query_embedding, embedding)
        distances.append({
            "distance": dist, 
            "index": index,
            "review_text": review_texts[index]
        })
    return sorted(distances, key=lambda x: x['distance'])[:n]

# Test similarity search with a search term
print("\n=== Similarity Search Test ===")
search_text = "Cheap"
search_embedding = create_embeddings([search_text])[0]
print(f"Searching for reviews similar to: '{search_text}'")

# Find similar reviews
similar_reviews = find_n_closest(search_embedding, embeddings, review_texts, n=3)

print("\nTop 3 similar reviews:")
for i, review_info in enumerate(similar_reviews, 1):
    print(f"{i}. (Distance: {review_info['distance']:.3f}) {review_info['review_text'][:100]}...")

# Apply similarity search to the first review
print("\n=== Finding Similar Reviews to First Review ===")
first_review_text = review_texts[0]
print(f"First review: '{first_review_text[:100]}...'")

# Get embedding for the first review (it's already in our embeddings list)
first_review_embedding = embeddings[0]

# Find the 3 most similar reviews (excluding the first review itself)
most_similar_reviews = find_n_closest(first_review_embedding, embeddings[1:], review_texts[1:], n=3)

print("\nMost similar reviews to the first review:")
for i, review_info in enumerate(most_similar_reviews, 1):
    print(f"{i}. (Distance: {review_info['distance']:.3f}) {review_info['review_text'][:100]}...")

print("\n=== Analysis Complete ===")
print(f"Total reviews processed: {len(embeddings)}")
print(f"Embedding dimensions: {len(embeddings[0])}")
print(f"2D visualization shape: {embeddings_2d.shape}")
print(f"Topics analyzed: {list(review_categories.keys())}")
print(f"Most similar reviews stored in variable 'most_similar_reviews'")

# === ChromaDB Recommendation System ===
print("\n=== Initializing ChromaDB Recommendation System ===")

def setup_chromadb_collection():
    """Initialize ChromaDB and create a collection for clothing reviews"""
    # Initialize ChromaDB client
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    
    # Create or get collection
    collection_name = f"clothing_reviews_{datetime.now().strftime('%Y%m%d')}"
    
    try:
        # Try to get existing collection
        collection = chroma_client.get_collection(name=collection_name)
        print(f"📚 Using existing collection: {collection_name}")
    except:
        # Create new collection if it doesn't exist
        collection = chroma_client.create_collection(
            name=collection_name,
            metadata={"description": "Clothing reviews embeddings for recommendations"}
        )
        print(f"📚 Created new collection: {collection_name}")
    
    return collection, chroma_client

def populate_chromadb(collection, embeddings, review_texts, reviews_df):
    """Populate ChromaDB with review embeddings and metadata"""
    
    # Prepare documents and metadata
    documents = []
    metadatas = []
    ids = []
    
    for i, (embedding, text) in enumerate(zip(embeddings, review_texts)):
        # Create unique ID
        review_id = f"review_{i}"
        ids.append(review_id)
        
        # Store review text
        documents.append(text)
        
        # Create metadata from DataFrame
        review_data = reviews_df.iloc[i] if i < len(reviews_df) else {}
        metadata = {
            "rating": float(review_data.get('Rating', 0)),
            "clothing_id": int(review_data.get('Clothing ID', 0)),
            "age": int(review_data.get('Age', 0)) if pd.notna(review_data.get('Age', 0)) else 0,
            "title": str(review_data.get('Title', '')),
            "recommended": bool(review_data.get('Recommended IND', False)),
            "department": str(review_data.get('Department Name', '')),
            "class_name": str(review_data.get('Class Name', '')),
            "positive_feedback": int(review_data.get('Positive Feedback Count', 0))
        }
        metadatas.append(metadata)
    
    # Add to collection
    try:
        collection.add(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        print(f"✅ Added {len(embeddings)} reviews to ChromaDB")
    except Exception as e:
        print(f"ℹ️  Collection already populated or error: {e}")

def smart_recommendations(collection, query_text, n_results=5, filters=None):
    """
    Get smart recommendations based on query text and optional filters
    
    Args:
        collection: ChromaDB collection
        query_text: Text to search for similar items
        n_results: Number of recommendations to return
        filters: Optional metadata filters (e.g., {"rating": {"$gte": 4}})
    """
    
    # Create embedding for query
    query_embedding = create_embeddings([query_text])[0]
    
    # Search in ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=filters
    )
    
    return results

# Initialize ChromaDB system
collection, chroma_client = setup_chromadb_collection()

# Populate with current data
populate_chromadb(collection, embeddings, review_texts, reviews.head(len(embeddings)))

print("\n=== Smart Recommendation Examples ===")

# Example 1: High-rated comfortable items
print("\n1. 🌟 High-rated comfortable items:")
comfortable_results = smart_recommendations(
    collection,
    "comfortable soft cozy",
    n_results=3,
    filters={"rating": {"$gte": 4}}
)

for i, (doc, metadata, distance) in enumerate(zip(
    comfortable_results['documents'][0],
    comfortable_results['metadatas'][0],
    comfortable_results['distances'][0]
), 1):
    print(f"   {i}. Rating: {metadata['rating']} | Distance: {distance:.3f}")
    print(f"      {doc[:80]}...")

# Example 2: Stylish dresses
print("\n2. 👗 Stylish dresses:")
dress_results = smart_recommendations(
    collection,
    "beautiful stylish dress elegant",
    n_results=3,
    filters={"department": {"$eq": "Dresses"}}
)

for i, (doc, metadata, distance) in enumerate(zip(
    dress_results['documents'][0],
    dress_results['metadatas'][0],
    dress_results['distances'][0]
), 1):
    print(f"   {i}. Rating: {metadata['rating']} | Department: {metadata['department']}")
    print(f"      {doc[:80]}...")

# Example 3: Recommended items by age group
print("\n3. 👥 Items recommended by people aged 30-40:")
age_results = smart_recommendations(
    collection,
    "great quality love",
    n_results=3,
    filters={
        "$and": [
            {"age": {"$gte": 30}},
            {"age": {"$lte": 40}},
            {"recommended": {"$eq": True}}
        ]
    }
)

for i, (doc, metadata, distance) in enumerate(zip(
    age_results['documents'][0],
    age_results['metadatas'][0],
    age_results['distances'][0]
), 1):
    print(f"   {i}. Age: {metadata['age']} | Rating: {metadata['rating']} | Recommended: {metadata['recommended']}")
    print(f"      {doc[:80]}...")

def get_user_recommendations(user_preferences):
    """
    Get personalized recommendations based on user preferences
    
    Args:
        user_preferences: dict with keys like 'style', 'department', 'min_rating', etc.
    """
    
    query_text = f"{user_preferences.get('style', '')} {user_preferences.get('keywords', '')}"
    
    # Build filters - ChromaDB requires proper structure
    filters = {}
    filter_conditions = []
    
    if user_preferences.get('min_rating'):
        filter_conditions.append({"rating": {"$gte": user_preferences['min_rating']}})
    if user_preferences.get('department'):
        filter_conditions.append({"department": {"$eq": user_preferences['department']}})
    if user_preferences.get('recommended_only'):
        filter_conditions.append({"recommended": {"$eq": True}})
    
    # Handle age range
    if user_preferences.get('age_range'):
        age_min, age_max = user_preferences['age_range']
        filter_conditions.append({"age": {"$gte": age_min}})
        filter_conditions.append({"age": {"$lte": age_max}})
    
    # Combine filters properly
    if len(filter_conditions) > 1:
        filters = {"$and": filter_conditions}
    elif len(filter_conditions) == 1:
        filters = filter_conditions[0]
    else:
        filters = None
    
    return smart_recommendations(collection, query_text, 
                               n_results=user_preferences.get('count', 5), 
                               filters=filters)

# Example usage of personalized recommendations
print("\n4. 🎯 Personalized Recommendation Example:")
user_prefs = {
    'style': 'comfortable casual',
    'keywords': 'soft material',
    'min_rating': 4,
    'department': 'Tops',
    'recommended_only': True,
    'count': 3
}

personal_results = get_user_recommendations(user_prefs)
print(f"   Based on preferences: {user_prefs}")

for i, (doc, metadata, distance) in enumerate(zip(
    personal_results['documents'][0],
    personal_results['metadatas'][0],
    personal_results['distances'][0]
), 1):
    print(f"   {i}. {metadata['department']} | Rating: {metadata['rating']} | Distance: {distance:.3f}")
    print(f"      {doc[:80]}...")

print(f"\n🎉 ChromaDB Recommendation System Ready!")
print(f"💾 Database location: ./chroma_db")
print(f"📊 Collection: {collection.name}")
print(f"🔍 Use get_user_recommendations(preferences) for personalized results")

# ========================================
# 🎭 DEMO SECTION - Practical Examples
# ========================================

def print_demo_header(title, emoji="🎯"):
    """Print a formatted demo section header"""
    print(f"\n{'='*60}")
    print(f"{emoji} {title}")
    print(f"{'='*60}")

def print_results(results, title="Results", show_metadata=True):
    """Print recommendation results in a formatted way"""
    print(f"\n📋 {title}:")
    print("-" * 50)
    
    for i, (doc, metadata, distance) in enumerate(zip(
        results['documents'][0],
        results['metadatas'][0], 
        results['distances'][0]
    ), 1):
        if show_metadata:
            print(f"{i}. 🏷️  Rating: ⭐{metadata['rating']} | Department: {metadata['department']}")
            print(f"   👤 Age: {metadata['age']} | Recommended: {'✅' if metadata['recommended'] else '❌'}")
            print(f"   🎯 Similarity: {1-distance:.3f} | Distance: {distance:.3f}")
        else:
            print(f"{i}. Similarity: {1-distance:.3f}")
        
        print(f"   💬 \"{doc[:100]}{'...' if len(doc) > 100 else ''}\"")
        print()

print_demo_header("INTERACTIVE RECOMMENDATION SYSTEM DEMO", "🎭")

# Demo 1: Comfort Shopping Scenario
print_demo_header("Scenario 1: Customer Looking for Comfortable Work Clothing", "👔")
print("📝 Context: A 30-year-old professional looking for comfortable office wear")
print("🔍 Query: 'comfortable professional work clothing'")

work_comfort_results = smart_recommendations(
    collection,
    "comfortable professional work clothing soft breathable",
    n_results=3,
    filters={"rating": {"$gte": 4}}
)
print_results(work_comfort_results, "Work Comfort Recommendations")

# Demo 2: Special Occasion Gift Scenario  
print_demo_header("Scenario 2: Elegant Gift for Special Occasion", "🎁")
print("📝 Context: Looking for an elegant, well-rated dress as a gift")
print("🔍 Query: 'beautiful elegant dress special occasion'")

elegant_dress_results = smart_recommendations(
    collection,
    "beautiful elegant dress special occasion stunning",
    n_results=3,
    filters={
        "$and": [
            {"department": {"$eq": "Dresses"}},
            {"rating": {"$gte": 4}},
            {"recommended": {"$eq": True}}
        ]
    }
)
print_results(elegant_dress_results, "Elegant Dress Recommendations")

# Demo 3: Age Group Shopping Scenario
print_demo_header("Scenario 3: Trends by Age Group (20-35 years)", "👥")
print("📝 Context: Analyzing what young adult women prefer")
print("🔍 Filters: Age 20-35, high rating, recommended")

young_adult_results = smart_recommendations(
    collection,
    "stylish trendy modern fashion",
    n_results=4,
    filters={
        "$and": [
            {"age": {"$gte": 20}},
            {"age": {"$lte": 35}},
            {"rating": {"$gte": 4}},
            {"recommended": {"$eq": True}}
        ]
    }
)
print_results(young_adult_results, "Young Adult Trends")

# Demo 4: Problem Product Analysis
print_demo_header("Scenario 4: Analysis of Problematic Products", "⚠️")
print("📝 Context: Identifying products with quality or size issues")
print("🔍 Query: 'small tight size issues quality problems'")

problem_results = smart_recommendations(
    collection,
    "small tight size issues quality problems runs small",
    n_results=3,
    filters={"rating": {"$lte": 3}}
)
print_results(problem_results, "Products with Reported Issues")

# Demo 5: Ultra-Personalized Recommendations
print_demo_header("Scenario 5: Ultra-Personalized Recommendations", "🎯")

# Simulate different user profiles
user_profiles = [
    {
        "name": "Maria, 28 years - Active professional",
        "preferences": {
            'style': 'comfortable professional versatile',
            'keywords': 'work office comfortable',
            'min_rating': 4,
            'department': 'Tops',
            'recommended_only': True,
            'count': 2
        }
    },
    {
        "name": "Ana, 35 years - Busy mother",
        "preferences": {
            'style': 'comfortable casual practical',
            'keywords': 'easy care comfortable',
            'min_rating': 4,
            'recommended_only': True,
            'count': 2
        }
    },
    {
        "name": "Sofia, 25 years - Fashion student",
        "preferences": {
            'style': 'trendy stylish modern',
            'keywords': 'cute fashionable style',
            'min_rating': 3,
            'count': 2
        }
    }
]

for profile in user_profiles:
    print(f"\n👤 Profile: {profile['name']}")
    print(f"🎯 Preferences: {profile['preferences']['style']} + {profile['preferences']['keywords']}")
    
    personalized_results = get_user_recommendations(profile['preferences'])
    
    print(f"📋 Personalized recommendations:")
    print("-" * 30)
    
    for i, (doc, metadata, distance) in enumerate(zip(
        personalized_results['documents'][0],
        personalized_results['metadatas'][0],
        personalized_results['distances'][0]
    ), 1):
        print(f"{i}. ⭐{metadata['rating']} | {metadata['department']} | Match: {1-distance:.3f}")
        print(f"   \"{doc[:70]}{'...' if len(doc) > 70 else ''}\"")

# Demo 6: Search Comparison
print_demo_header("Scenario 6: Comparison of Different Query Types", "🔄")

queries_comparison = [
    ("PRICE Search", "cheap affordable budget inexpensive"),
    ("QUALITY Search", "quality well-made durable excellent"),
    ("STYLE Search", "stylish fashionable trendy cute beautiful"),
    ("COMFORT Search", "comfortable soft cozy breathable")
]

for query_name, query_text in queries_comparison:
    print(f"\n🔍 {query_name}")
    print(f"   Query: '{query_text}'")
    
    comparison_results = smart_recommendations(
        collection,
        query_text,
        n_results=2
    )
    
    for i, (doc, metadata, distance) in enumerate(zip(
        comparison_results['documents'][0],
        comparison_results['metadatas'][0],
        comparison_results['distances'][0]
    ), 1):
        print(f"   {i}. ⭐{metadata['rating']} | Match: {1-distance:.3f}")
        print(f"      \"{doc[:60]}{'...' if len(doc) > 60 else ''}\"")

# Demo 7: System Statistics
print_demo_header("Recommendation System Statistics", "📊")

# Get collection statistics
collection_stats = collection.get()
total_items = len(collection_stats['documents'])

# Calculate metadata statistics
ratings = [meta['rating'] for meta in collection_stats['metadatas']]
departments = [meta['department'] for meta in collection_stats['metadatas']]
ages = [meta['age'] for meta in collection_stats['metadatas'] if meta['age'] > 0]
recommended_count = sum(1 for meta in collection_stats['metadatas'] if meta['recommended'])

print(f"📈 General Statistics:")
print(f"   • Total reviews: {total_items}")
print(f"   • Average rating: {sum(ratings)/len(ratings):.2f}/5.0")
print(f"   • Recommended products: {recommended_count}/{total_items} ({recommended_count/total_items*100:.1f}%)")
print(f"   • Average age: {sum(ages)/len(ages):.1f} years")

# Count departments
dept_counts = {}
for dept in departments:
    dept_counts[dept] = dept_counts.get(dept, 0) + 1

print(f"\n📋 Distribution by Department:")
for dept, count in sorted(dept_counts.items(), key=lambda x: x[1], reverse=True):
    if dept:  # Only show non-empty departments
        percentage = (count/total_items)*100
        print(f"   • {dept}: {count} items ({percentage:.1f}%)")

print_demo_header("Demo Complete! System Ready for Interactive Use", "🎉")
print("💡 Next step: Implement user input for personalized queries")
print("🚀 System is optimized and ready for real-time queries")
        