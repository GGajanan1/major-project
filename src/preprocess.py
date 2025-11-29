import pandas as pd
import re
import os
from tqdm import tqdm
from utils import load_config # From src/utils.py

def remove_urls(text):
    """Removes http/https and www URLs from text."""
    # Regex to find URLs
    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    return url_pattern.sub(r'', text)

def remove_common_punctuation(text):
    """
    Removes common English punctuation.
    We are careful not to remove language-specific characters.
    This regex removes: !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
    """
    punct_pattern = re.compile(r'[!"#$%&\'()*+,-./:;<=>?@\[\\\]^_`{|}~]')
    return punct_pattern.sub(r' ', text) # Replace with space to avoid merging words

def remove_extra_whitespace(text):
    """Removes extra spaces, tabs, and newlines."""
    space_pattern = re.compile(r'\s+')
    return space_pattern.sub(r' ', text).strip()

def preprocess_text(text):
    """
    Applies all preprocessing steps in a pipeline.
    """
    if not isinstance(text, str):
        return "" # Handle potential non-string data (e.g., empty or NaN)
    
    text = remove_urls(text)
    text = remove_common_punctuation(text)
    text = remove_extra_whitespace(text)
    
    return text

def main():
    """
    Main function to load, preprocess, and save the data.
    """
    config = load_config()
    if config is None:
        return

    df_path = config['paths']['dataframe_path']
    
    # Check if the file exists
    if not os.path.exists(df_path):
        print(f"Error: Data file not found at {df_path}")
        print("Please run src/data_loader.py first.")
        return

    print(f"Loading data from {df_path}...")
    df = pd.read_csv(df_path)

    # Show a sample before cleaning
    print("\n--- Sample Before Cleaning ---")
    print(df.sample(min(5, len(df)))['text'])

    # Initialize tqdm for pandas
    tqdm.pandas(desc="Cleaning text data")
    
    # Apply the preprocessing function to the 'text' column
    # .progress_apply shows a progress bar
    df['text'] = df['text'].progress_apply(preprocess_text)
    
    # Drop any rows that became empty after cleaning
    original_count = len(df)
    df.dropna(subset=['text'], inplace=True)
    df = df[df['text'].str.len() > 0] # Drop zero-length strings
    new_count = len(df)
    
    if original_count > new_count:
        print(f"\nDropped {original_count - new_count} empty rows after cleaning.")

    # Show a sample after cleaning
    print("\n--- Sample After Cleaning ---")
    print(df.sample(min(5, len(df)))['text'])
    
    # Save the cleaned DataFrame back to the same file
    print(f"\nSaving cleaned data back to {df_path}...")
    df.to_csv(df_path, index=False, encoding='utf-8')
    
    print("Preprocessing complete.")

if __name__ == "__main__":
    main()