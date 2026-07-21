import os
import pickle
import faiss
import feedparser
import pandas as pd
from sentence_transformers import SentenceTransformer

# The Gold Standard IFCN Feed List
TRUSTED_FEEDS = [
    "https://www.snopes.com/feed/",
    "https://www.politifact.com/rss/all/",
    "https://fullfact.org/feed/all/"
]

FAISS_DB_PATH = "assets/snopes_faiss.index"
METADATA_DB_PATH = "assets/snopes_metadata.pkl"

def fetch_latest_fact_checks(existing_titles):
    """Grabs the newest articles from all trusted RSS feeds."""
    fresh_records = []
    fresh_texts = []

    for feed_url in TRUSTED_FEEDS:
        print(f"Scraping trusted source: {feed_url}...")
        try:
            feed = feedparser.parse(feed_url)
            
            for entry in feed.entries:
                title = entry.title
                link = entry.link
                
                if title.lower() in existing_titles:
                    continue

                summary_text = entry.summary.lower() if hasattr(entry, 'summary') else ""
                
                # Broadened keyword catching
                if any(word in summary_text for word in ["false", "fake", "hoax", "scam", "altered", "manipulated"]):
                    verdict = "false"
                elif any(word in summary_text for word in ["true", "real", "verified", "authentic"]):
                    verdict = "true"
                else:
                    verdict = "unproven" 
                    
                fresh_records.append({"Title": title, "Rating": verdict, "URL": link})
                fresh_texts.append(title)
                existing_titles.add(title.lower())
                
        except Exception as e:
            print(f"Skipping {feed_url} due to network error: {e}")

    return fresh_records, fresh_texts

def update_database():
    """Main function to handle loading, updating, and saving the data."""
    print("Starting the database update process...")

    # Make sure our files actually exist before we try to open them
    if not os.path.exists(FAISS_DB_PATH) or not os.path.exists(METADATA_DB_PATH):
        print("Error: Couldn't find the database files in the assets folder.")
        return

    print("Waking up the text encoder...")
    text_encoder = SentenceTransformer('all-MiniLM-L6-v2')

    print("Loading current records...")
    vector_index = faiss.read_index(FAISS_DB_PATH)
    with open(METADATA_DB_PATH, 'rb') as f:
        metadata_table = pickle.load(f)

    # Build a fast lookup set of titles we already know about
    known_titles = set(metadata_table['Title'].str.lower().tolist())
    
    # Go get the new stuff
    new_records, new_texts = fetch_latest_fact_checks(known_titles)
    
    added_count = len(new_records)
    if added_count == 0:
        print("Everything is up to date. No new claims found today.")
        return

    print(f"Processing {added_count} new claims...")
    
    # Convert the new text into math vectors using batching for speed
    new_vectors = text_encoder.encode(new_texts, batch_size=32, convert_to_numpy=True)
    faiss.normalize_L2(new_vectors)
    
    # Update the vector search index
    vector_index.add(new_vectors)
    
    # Update the text table
    updates_df = pd.DataFrame(new_records)
    updated_table = pd.concat([metadata_table, updates_df], ignore_index=True)
    
    print("Saving everything back to disk...")
    faiss.write_index(vector_index, FAISS_DB_PATH)
    with open(METADATA_DB_PATH, 'wb') as f:
        pickle.dump(updated_table, f)
        
    print(f"All done! Added {added_count} new fact-checks to the system.")

if __name__ == "__main__":
    update_database()