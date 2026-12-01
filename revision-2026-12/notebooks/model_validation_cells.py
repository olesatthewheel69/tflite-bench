# %% [клітинка 1] Підготовка: ті самі ознаки, перетворення й оцінювання, що в sec-mkr-3
SEED = 42
MODES = ["f32", "dynrange", "fp16", "int8"]
selected_features = np.load(find("selected.npy"))
grid = pd.read_csv(find("grid.csv"))
n_channels = selected_features.shape[2]
globals().pop("features", None)


def convert(model, mode, calibration):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if mode != "f32":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if mode == "fp16":
        converter.target_spec.supported_types = [tf.float16]
    if mode == "int8":
        converter.representative_dataset = lambda: (
            [calibration[i:i + 1]] for i in range(len(calibration)))
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    return converter.convert()


def evaluate(blob, x, y):
    interpreter = tf.lite.Interpreter(model_content=blob, num_threads=1)
    interpreter.allocate_tensors()
    details = interpreter.get_input_details()[0]
    output = interpreter.get_output_details()[0]
    scale, zero = details["quantization"]
    correct = 0
    for i in range(len(x)):
        sample = x[i:i + 1]
        if details["dtype"] == np.int8:
            sample = np.clip(np.round(sample / scale + zero), -128, 127)
            sample = sample.astype(np.int8)
        interpreter.set_tensor(details["index"], sample)
        interpreter.invoke()
        if interpreter.get_tensor(output["index"]).argmax() == y[i]:
            correct += 1
    return correct / len(x)


def build_lstm_fixed(width):
    # use_cudnn=False: на GPU Keras інакше підставляє ядро cuDNN,
    # яке TensorFlow Lite не вміє перетворювати (CudnnRNNV3)
    inputs = Input(batch_shape=(1, threshold, n_channels))
    x = layers.LSTM(width, return_sequences=True, use_cudnn=False)(inputs)
    x = layers.Dropout(0.3)(x)
    x = layers.LayerNormalization()(x)
    x = layers.LSTM(width, use_cudnn=False)(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(5, activation="softmax")(x)
    return Model(inputs, outputs)


print(selected_features.shape, len(grid), "конфігурацій")
print(find(f"{grid['name'].iloc[0]}_0.keras"))


# %% [клітинка 2] Валідаційна точність кожної копії й варіанта (≈ 1,3 год, CPU)
# Тестову точність беремо зі старого quantized.csv (вихід sec-mkr-3);
# у повторенні 0 її рахуємо ще раз лише для звірки, що моделі ті самі.
old = pd.read_csv(find("quantized.csv"))
rows = []
for repeat in range(REPEATS):
    train, valid, test = make_split(repeat)
    mean = selected_features[train][~padding[train]].mean(axis=0)
    std = selected_features[train][~padding[train]].std(axis=0) + 1e-8
    scaled = ((selected_features - mean) / std).astype("float32")
    scaled[padding] = 0.0
    generator = np.random.default_rng(SEED)
    calibration = scaled[generator.choice(train, 300, replace=False)]
    for i in range(len(grid)):
        row = grid.iloc[i]
        model = tf.keras.models.load_model(
            find(f"{row['name']}_{repeat}.keras"))
        if row["family"] == "LSTM":
            fixed = build_lstm_fixed(int(row["width"]))
            fixed.set_weights(model.get_weights())
            model = fixed
        for mode in MODES:
            if row["family"] == "LSTM" and mode == "int8":
                continue
            blob = convert(model, mode, calibration)
            record = {"name": row["name"], "repeat": repeat, "mode": mode,
                      "val_accuracy": evaluate(blob, scaled[valid],
                                               labels[valid])}
            if repeat == 0:
                record["check_accuracy"] = evaluate(blob, scaled[test],
                                                    labels[test])
            rows.append(record)
        tf.keras.backend.clear_session()
        print(repeat, row["name"], "готово")
    del scaled
    pd.DataFrame(rows).to_csv("quantized_val.csv", index=False)


# %% [клітинка 3] Підсумок і парне порівняння для приросту 1,4 в. п. (секунди)
from scipy import stats

quantized = pd.read_csv("quantized_val.csv").merge(
    old, on=["name", "repeat", "mode"])
first = quantized[quantized["repeat"] == 0]
print("звірка з sec-mkr-3, найбільша розбіжність тестової точності:",
      (first["check_accuracy"] - first["accuracy"]).abs().max())
summary = quantized.groupby(["name", "family", "budget", "mode"]).agg(
    val_accuracy=("val_accuracy", "mean"),
    val_deviation=("val_accuracy", "std"),
    accuracy=("accuracy", "mean"),
    deviation=("accuracy", "std"),
    kilobytes=("bytes", "first")).reset_index()
summary["kilobytes"] = summary["kilobytes"] / 1024
summary.to_csv("quantized_val_summary.csv", index=False)

pair = quantized.pivot_table(index="repeat", columns=["name", "mode"],
                             values="accuracy")
diff = (pair[("CNN-l", "dynrange")] - pair[("CNN-m", "f32")]) * 100
train, valid, test = make_split(0)
k = len(diff)
corrected = (1 / k + len(test) / len(train)) * diff.var(ddof=1)
t_value = diff.mean() / np.sqrt(corrected)
p_value = 2 * stats.t.sf(abs(t_value), k - 1)
half = stats.t.ppf(0.975, k - 1) * np.sqrt(corrected)
print("різниці за повтореннями, в. п.:", diff.round(2).tolist())
print(f"середня {diff.mean():.2f} в. п., 95 % ДІ "
      f"[{diff.mean() - half:.2f}; {diff.mean() + half:.2f}], "
      f"p = {p_value:.3f} (парний t-тест з поправкою Надо — Бенжіо)")
