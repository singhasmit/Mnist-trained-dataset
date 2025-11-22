
import tensorflow as tf
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense, Flatten, Input
from keras.utils import to_categorical


print("📥 Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = mnist.load_data()


x_train = x_train / 255.0
x_test = x_test / 255.0


y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)


model = Sequential([
    Input(shape=(28, 28)),          # Input layer (28x28 images)
    Flatten(),                      # Flatten to 1D vector
    Dense(128, activation="relu"),  # Hidden layer with 128 neurons
    Dense(10, activation="softmax") # Output layer (10 classes)
])


model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


print("\n🚀 Training started...")
model.fit(x_train, y_train, epochs=10, batch_size=100, verbose=1)


print("\n🧮 Evaluating on test data...")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n✅ Test Accuracy: {test_acc:.4f}")
print(f"📉 Test Loss: {test_loss:.4f}")


model.save("mnist_model.h5")
print("\n💾 Model saved as 'mnist_model.h5'")

print("\n🎯 Training complete. You can now load 'mnist_model.h5' for predictions or deployment.")


