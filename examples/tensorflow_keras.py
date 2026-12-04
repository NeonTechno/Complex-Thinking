"""TensorFlow/Keras baselines on two moons.

Run: python examples/tensorflow_keras.py
Requires: pip install 'complex-thinking[tensorflow]'
"""

from complex_thinking.classical_ml.tensorflow_models import (
    build_cnn_classifier,
    build_dense_classifier,
    evaluate_keras_model,
    fit_keras_model,
    keras_parameter_count,
)
from complex_thinking.data import get_dataset


def main() -> None:
    x_train, y_train, x_test, y_test = get_dataset("two_moons", seed=0, n_samples=800)
    x_train_np = x_train.numpy().astype("float32")
    x_test_np = x_test.numpy().astype("float32")
    y_train_np = y_train.numpy()
    y_test_np = y_test.numpy()

    dense = build_dense_classifier(in_features=x_train_np.shape[1])
    fit_keras_model(dense, x_train_np, y_train_np, epochs=40, seed=0)
    print("dense:", evaluate_keras_model(dense, x_test_np, y_test_np))

    cnn = build_cnn_classifier(length=x_train_np.shape[1])
    fit_keras_model(cnn, x_train_np.reshape(-1, x_train_np.shape[1], 1), y_train_np, epochs=40, seed=0)
    print("cnn:", evaluate_keras_model(cnn, x_test_np.reshape(-1, x_test_np.shape[1], 1), y_test_np))
    print("cnn parameters:", keras_parameter_count(cnn))


if __name__ == "__main__":
    main()
