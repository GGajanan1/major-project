import sys
import os

# Add the 'src' directory to the Python path
# This allows us to import our modules
src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.append(src_path)

# Now we can import our scripts as modules
try:
    import data_loader
    import preprocess
    import embedder
    import graph_builder
    import train
    import evaluate
except ImportError as e:
    print(f"Error: Could not import a required module from 'src/'.")
    print(f"Details: {e}")
    print("Please ensure __init__.py exists in 'src/' and all .py files are present.")
    sys.exit(1)

def main():
    """
    Runs the full fake news detection pipeline.
    """
    print("="*60)
    print("🚀 STARTING: 1/6 - DATA LOADING")
    print("="*60)
    data_loader.main()
    print("\n✅ COMPLETED: 1/6 - DATA LOADING\n")

    print("="*60)
    print("🚀 STARTING: 2/6 - TEXT PREPROCESSING")
    print("="*60)
    preprocess.main()
    print("\n✅ COMPLETED: 2/6 - TEXT PREPROCESSING\n")

    print("="*60)
    print("🚀 STARTING: 3/6 - EMBEDDING GENERATION")
    print("="*60)
    embedder.main()
    print("\n✅ COMPLETED: 3/6 - EMBEDDING GENERATION\n")

    print("="*60)
    print("🚀 STARTING: 4/6 - GRAPH CONSTRUCTION")
    print("="*60)
    graph_builder.main()
    print("\n✅ COMPLETED: 4/6 - GRAPH CONSTRUCTION\n")

    print("="*60)
    print("🚀 STARTING: 5/6 - MODEL TRAINING")
    print("="*60)
    train.main()
    print("\nCOMPLETED: 5/6 - MODEL TRAINING\n")

    print("="*60)
    print("🚀 STARTING: 6/6 - FINAL EVALUATION")
    print("="*60)
    evaluate.main()
    print("\n✅ COMPLETED: 6/6 - FINAL EVALUATION\n")
    
    print("="*60)
    print("PIPELINE FINISHED SUCCESSFULLY!")
    print("="*60)

if __name__ == "__main__":
    main()