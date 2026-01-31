# Edge AI Inference Engine

A lightweight, transparent inference runtime for edge devices that simulates execution under strict memory and CPU budgets.

## Features

- **Model Loading**: Support for TensorFlow Lite (.tflite) and ONNX (.onnx) models
- **Quantization Engine**: Compare FP32 and INT8 execution modes
- **Memory-Aware Execution**: Configurable RAM constraints and memory tracking
- **Batching & Scheduling**: Single-sample, micro-batch, and adaptive batching modes
- **Latency Benchmarking**: Deterministic benchmarking with detailed breakdowns

## Architecture

- **Python**: Orchestration, benchmark harness, visualization
- **C++**: Core runtime, memory allocator, thread scheduler

## Tech Stack

- Python 3.10+
- C++17
- TensorFlow Lite Runtime
- ONNX Runtime
- NumPy
- Matplotlib

## Building

### Prerequisites

- CMake 3.16+
- C++17 compatible compiler
- Python 3.10+

### Build Instructions

```bash
# Python dependencies
pip install -r requirements.txt

# C++ build
mkdir build
cd build
cmake ..
make
```

## Usage

```python
from edge_ai_inference import InferenceEngine

engine = InferenceEngine()
engine.load_model('model.tflite')
result = engine.infer(input_data)
```

## Contributing

This project demonstrates AI systems engineering and embedded constraints mastery.

## License

MIT License
