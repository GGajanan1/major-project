#!/usr/bin/env python3
"""
Simple test script to check if the prediction works.
"""

import sys
import os

# Add the 'src' directory to the Python path
src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.append(src_path)

try:
    from infer import predict_news

    # Test with some sample text
    test_text = "This is a test news article about technology and AI."

    print("Testing prediction...")
    result = predict_news(test_text)

    print("Prediction successful!")
    print(f"Result: {result}")

except Exception as e:
    print(f"Error during prediction: {e}")
    import traceback
    traceback.print_exc()
