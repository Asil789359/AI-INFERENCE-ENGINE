import numpy as np
import tflite_runtime.interpreter as tflite
import onnxruntime as ort
import time

class InferenceEngine:
    def __init__(self, model_path=None, model_type='tflite', quantization='fp32', max_memory_mb=128):
        self.model_path = model_path
        self.model_type = model_type
        self.quantization = quantization
        self.max_memory_mb = max_memory_mb
        self.interpreter = None
        self.session = None
        self.memory_usage = 0
        self.load_model()

    def load_model(self):
        if not self.model_path:
            raise ValueError("Model path is required")
        if self.model_type == 'tflite':
            self.interpreter = tflite.Interpreter(model_path=self.model_path)
            self.interpreter.allocate_tensors()
            self._validate_tflite_model()
            self._extract_tflite_metadata()
        elif self.model_type == 'onnx':
            self.session = ort.InferenceSession(self.model_path)
            self._validate_onnx_model()
            self._extract_onnx_metadata()
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def _validate_tflite_model(self):
        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()
        # Basic validation
        if not input_details or not output_details:
            raise ValueError("Invalid TFLite model: no inputs or outputs")
        # Check data types
        for detail in input_details + output_details:
            if detail['dtype'] not in [np.float32, np.int32, np.uint8]:
                raise ValueError(f"Unsupported data type: {detail['dtype']}")

    def _validate_onnx_model(self):
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if not inputs or not outputs:
            raise ValueError("Invalid ONNX model: no inputs or outputs")

    def _extract_tflite_metadata(self):
        self.metadata = {
            'input_shapes': [detail['shape'] for detail in self.interpreter.get_input_details()],
            'output_shapes': [detail['shape'] for detail in self.interpreter.get_output_details()],
            'input_types': [detail['dtype'] for detail in self.interpreter.get_input_details()],
            'output_types': [detail['dtype'] for detail in self.interpreter.get_output_details()],
            'operators': [],  # Placeholder
            'parameter_count': 0,  # Placeholder
            'memory_footprint': 0  # Placeholder
        }

    def _extract_onnx_metadata(self):
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        self.metadata = {
            'input_shapes': [inp.shape for inp in inputs],
            'output_shapes': [out.shape for out in outputs],
            'input_types': [inp.type for inp in inputs],
            'output_types': [out.type for out in outputs],
            'operators': [],  # Placeholder
            'parameter_count': 0,  # Placeholder
            'memory_footprint': 0  # Placeholder
        }

    def infer(self, input_data):
        start_time = time.time()
        if self.model_type == 'tflite':
            input_details = self.interpreter.get_input_details()
            output_details = self.interpreter.get_output_details()
            self.interpreter.set_tensor(input_details[0]['index'], input_data)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(output_details[0]['index'])
            return output_data
        elif self.model_type == 'onnx':
            outputs = self.session.run(None, {self.session.get_inputs()[0].name: input_data})
            return outputs[0]

    def benchmark(self, input_data, num_runs=100):
        latencies = []
        for _ in range(num_runs):
            start = time.time()
            self.infer(input_data)
            end = time.time()
            latencies.append(end - start)
        latencies.sort()
        return {
            'p50': latencies[int(0.5 * num_runs)],
            'p95': latencies[int(0.95 * num_runs)],
            'p99': latencies[int(0.99 * num_runs)],
            'mean': np.mean(latencies),
            'std': np.std(latencies)
        }

    def get_memory_usage(self):
        # Placeholder for memory tracking
        return self.memory_usage
