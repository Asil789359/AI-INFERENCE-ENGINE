#!/usr/bin/env python3
"""
Example usage of the Edge AI Inference Engine
"""

import numpy as np
from python.inference_engine import InferenceEngine

def main():
    # Example with TFLite model (assuming you have a model file)
    # engine = InferenceEngine(model_path='model.tflite', model_type='tflite')

    # Example with ONNX model
    # engine = InferenceEngine(model_path='model.onnx', model_type='onnx')

    # For demonstration, create a mock engine without loading a model
    engine = InferenceEngine()  # This will raise an error, but shows usage

    # Create dummy input data
    input_data = np.random.rand(1, 224, 224, 3).astype(np.float32)

    # Run inference (would work with a real model)
    # output = engine.infer(input_data)
    # print(f"Output shape: {output.shape}")

    # Run benchmark (would work with a real model)
    # results = engine.benchmark(input_data, num_runs=10)
    # print(f"Benchmark results: {results}")

    print("Edge AI Inference Engine example completed.")

if __name__ == "__main__":
    main()
