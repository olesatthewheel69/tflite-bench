## Results

`results_all.csv` contains the full results for all 105 TensorFlow Lite configurations
(4 network types × 7 parameter budgets × quantization variants; integer quantization is not
available for LSTM) on four processors — 420 rows in total.

| Column | Meaning |
|---|---|
| `network` | CNN, LSTM, MHA or MLP-Mixer |
| `budget` | parameter budget the network width was chosen for |
| `width` | network width *w* |
| `params` | actual number of parameters |
| `variant` | `f32` (no quantization), `fp16` (float16 weights), `dynrange` (dynamic-range quantization), `int8` (full integer quantization) |
| `processor` | processor the inference time was measured on |
| `accuracy_percent` | mean test accuracy over five training runs, % |
| `file_size_kB` | size of the `.tflite` file, kB |
| `median_inference_ms` | median inference time of one recording, ms (LiteRT 2.2.0, one thread, one recording per call, median of 400 calls after 30 warm-up calls) |

Accuracy and file size do not depend on the processor and are repeated for each processor.
