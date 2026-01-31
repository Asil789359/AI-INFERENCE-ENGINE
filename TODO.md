# Edge AI Inference Engine - TODO List

## Project Setup
- [x] Create project directories (src/, python/, tests/, docs/)
- [x] Create requirements.txt with dependencies
- [x] Create CMakeLists.txt for C++ build
- [x] Create README.md with project overview
- [x] Create python/__init__.py
- [x] Create python/inference_engine.py (basic class)
- [x] Create src/main.cpp (basic main function)
- [x] Create src/inference_engine.hpp (basic header)
- [x] Create .gitignore

## Core Features Implementation

### Model Loading
- [x] Implement TFLite model loading in Python
- [x] Implement ONNX model loading in Python
- [x] Add model validation (input shapes, data types, operator compatibility)
- [x] Extract model metadata (parameter count, operator graph, memory footprint)
- [ ] Implement C++ model loading for TFLite and ONNX

### Quantization Engine
- [x] Add FP32 execution mode (parameter added)
- [ ] Add INT8 post-training quantization mode
- [ ] Implement accuracy delta comparison (mocked)
- [ ] Measure latency differences between modes
- [ ] Toggle quantization without reloading model

### Memory-Aware Execution
- [x] Add configurable RAM constraints (e.g., 64MB, 128MB) (parameter added)
- [ ] Implement tensor arena size configuration
- [ ] Add static vs dynamic tensor allocation
- [ ] Implement operator-level memory tracking
- [ ] Add OOM simulation and graceful failure
- [ ] Display peak memory usage and tensor lifetime timeline

### Batching & Scheduling
- [ ] Implement single-sample (real-time) mode
- [ ] Implement micro-batch (edge-optimized) mode
- [ ] Add adaptive batching based on latency SLA
- [ ] Implement single-thread mode
- [ ] Implement fixed thread pool
- [ ] Add simulated CPU core pinning

### Latency Benchmarking
- [x] Measure cold start latency (basic timing added)
- [x] Measure warm inference latency (basic timing added)
- [x] Calculate P50/P95/P99 percentiles (benchmark method added)
- [ ] Break down latency (model load, preprocessing, inference, postprocessing)
- [ ] Implement deterministic benchmarking (disable JIT, cache warmups)

## Testing
- [ ] Create unit tests for Python components
- [ ] Create unit tests for C++ components
- [ ] Add integration tests
- [ ] Create benchmark scripts

## Documentation
- [ ] Update README with usage examples
- [ ] Add API documentation
- [ ] Create developer guide
- [ ] Add performance tuning guide

## Future Extensions (Optional)
- [ ] ARM NEON simulation
- [ ] Energy consumption estimation
- [ ] Operator fusion analysis
- [ ] Hardware profile presets (Raspberry Pi, Jetson Nano, ESP-class)
