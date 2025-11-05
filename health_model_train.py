import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow import keras
import joblib
import mlflow
import mlflow.keras

# Disable TensorFlow warning about oneDNN
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# ========== 1️⃣ Load dataset ==========
data = pd.read_csv("health_data.csv")

# ========== 2️⃣ Encode categorical columns ==========
le = LabelEncoder()
for col in ['sleep', 'smoking', 'alcohol', 'bad_habits', 'exercise']:
    data[col] = le.fit_transform(data[col])
data['risk'] = data['risk'].map({'low': 0, 'high': 1})

# ========== 3️⃣ Split data ==========
X = data[['sleep', 'smoking', 'alcohol', 'bad_habits', 'exercise']]
y = data['risk']

# ========== 4️⃣ Scale the data ==========
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, "scaler.pkl")

# ========== 5️⃣ Train-test split ==========
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ========== 6️⃣ Build Neural Network ==========
model = keras.Sequential([
    keras.layers.Dense(16, activation='relu', input_shape=(X_train.shape[1],)),
    keras.layers.Dense(8, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])

# ========== 7️⃣ Compile model ==========
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# ========== 8️⃣ Configure MLflow ==========
# ✅ Force MLflow to save everything inside the project folder
tracking_dir = os.path.abspath("mlruns")
os.makedirs(tracking_dir, exist_ok=True)

mlflow.set_tracking_uri("file:///C:/Users/arjun/Documents/HEALTH_RISK_PREDICTION_NN/mlruns")
mlflow.set_experiment("Health_Risk_Prediction_NN")

# ========== 9️⃣ Train and log ==========
with mlflow.start_run(run_name="Neural_Network_Model") as run:
    history = model.fit(X_train, y_train, epochs=30, validation_split=0.2, verbose=1)

    # Evaluate model
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n🧠 Neural Network Accuracy: {acc:.4f}")

    # Log parameters and metrics
    mlflow.log_param("epochs", 30)
    mlflow.log_param("optimizer", "adam")
    mlflow.log_param("layers", [16, 8, 1])
    mlflow.log_metric("accuracy", acc)

    # ✅ Explicitly set artifact path
    mlflow.keras.log_model(model, artifact_path="nn_model")

# ========== 🔟 Save model locally ==========
model.save("nn_model.h5")
print("✅ Model and scaler saved successfully in local directory!")
