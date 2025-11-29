import os
import pandas as pd
from tqdm import tqdm
from utils import load_config # Importing our new function

def load_data_from_folders(config):
    """
    Reads all .txt files from the directory structure specified in the config
    and compiles them into a single pandas DataFrame.
    
    Returns:
        pd.DataFrame: A DataFrame with columns ['text', 'language', 'label']
    """
    if config is None:
        print("Configuration not loaded. Exiting.")
        return None

    data_dir = config['paths']['data_dir']
    languages = config['dataset']['languages']
    labels_map = config['dataset']['labels']
    
    data_list = [] # To store all our loaded data

    print("Starting data loading process...")
    # Use tqdm for a nice progress bar
    for lang in tqdm(languages, desc="Processing languages"):
        # 1. Process FAKE news
        fake_label = labels_map['fake']
        fake_dir = os.path.join(data_dir, lang, f"{lang}-fake")
        
        if not os.path.exists(fake_dir):
            print(f"Warning: Directory not found: {fake_dir}")
            continue
            
        for filename in os.listdir(fake_dir):
            if filename.endswith(".txt"):
                # print(f"Loading file: {filename} from {fake_dir}")
                filepath = os.path.join(fake_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        text = f.read()
                    data_list.append({
                        'text': text,
                        'language': lang,
                        'label': fake_label
                    })
                except Exception as e:
                    print(f"Error reading {filepath}: {e}")

        # 2. Process REAL news
        real_label = labels_map['real']
        real_dir = os.path.join(data_dir, lang, f"{lang}-real")
        
        if not os.path.exists(real_dir):
            print(f"Warning: Directory not found: {real_dir}")
            continue

        for filename in os.listdir(real_dir):
            if filename.endswith(".txt"):
                filepath = os.path.join(real_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        text = f.read()
                    data_list.append({
                        'text': text,
                        'language': lang,
                        'label': real_label
                    })
                except Exception as e:
                    print(f"Error reading {filepath}: {e}")

    if not data_list:
        print("No data was loaded. Please check 'data_dir' in config.yaml.")
        return None

    # Convert the list of dictionaries to a DataFrame
    df = pd.DataFrame(data_list)
    print(f"\nSuccessfully loaded {len(df)} documents.")
    print("\nDataFrame Head:")
    print(df.head())
    print("\nData Distribution:")
    print(df['label'].value_counts())
    
    return df

def main():
    config = load_config()
    if config:
        df = load_data_from_folders(config)
        
        if df is not None:
            # Create the output directory if it doesn't exist
            output_dir = os.path.dirname(config['paths']['dataframe_path'])
            os.makedirs(output_dir, exist_ok=True)
            
            # Save the combined data to the path from our config
            save_path = config['paths']['dataframe_path']
            df.to_csv(save_path, index=False, encoding='utf-8')
            print(f"\nCombined data saved to: {save_path}")

if __name__ == "__main__":
    main()