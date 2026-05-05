import os
import matplotlib.pyplot as plt

from src.data_loader import load_data
from src.autoencoder import build_autoencoder
from src.feature_extractor import extract_features
from src.classifier import train_svm, baseline_linear_svm, model2_decision_tree, model3_knn, model4_cnn

# ===============================
# 1️⃣ Load Dataset
# ===============================
print("Loading Dataset...")
X_train, y_train = load_data("dataset/training", augment=True)
X_test, y_test = load_data("dataset/testing", augment=False)

# ===============================
# 2️⃣ Build Autoencoder
# ===============================
autoencoder = build_autoencoder()

model_path = "models/advanced_autoencoder.keras"

if not os.path.exists(model_path):
    print("Training Autoencoder...")
    
    history = autoencoder.fit(
        X_train, X_train,
        epochs=25,
        batch_size=16,
        validation_data=(X_test, X_test)
    )
    
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    autoencoder.save(model_path)

    # Plot Training Curve (ONLY when training)
    plt.figure()
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.legend()
    plt.title("Autoencoder Training Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.show()

else:
    print("Loading Saved Model...")
    from tensorflow.keras.models import load_model
    autoencoder = load_model(model_path)

# ===============================
# 3️⃣ Feature Extraction
# ===============================
print("\nExtracting Features...")
features_train = extract_features(autoencoder, X_train)
features_test = extract_features(autoencoder, X_test)

# ===============================
# 4️⃣ Model Comparison
# ===============================
results = {}

print("\nRunning Baseline Model (Linear SVM)...")
results['Linear SVM'] = baseline_linear_svm(features_train, features_test, y_train, y_test)

print("\nRunning Model 2 (Decision Tree)...")
results['Decision Tree'] = model2_decision_tree(features_train, features_test, y_train, y_test)

print("\nRunning Model 3 (KNN)...")
results['KNN'] = model3_knn(features_train, features_test, y_train, y_test)

# CNN uses raw image data, not autoencoder features
print("\nRunning Model 4 (CNN)...")
results['CNN'] = model4_cnn(X_train, X_test, y_train, y_test)

print("\nRunning Advanced Model (RBF SVM with PCA)...")
results['RBF SVM (with PCA)'] = train_svm(features_train, features_test, y_train, y_test)

# ===============================
# 5️⃣ Print Accuracy Results
# ===============================
print("\n===============================")
print("Accuracy Comparison Results:")
for model_name, acc in results.items():
    print(f"  {model_name:25s}: {acc:.4f}")
print("===============================\n")

# ===============================
# 6️⃣ Accuracy Comparison Chart
# ===============================
sorted_results = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))
models = list(sorted_results.keys())
accuracies = list(sorted_results.values())

colors = ['#1f77b4' if m == 'RBF SVM (with PCA)' else '#c7c7c7' for m in models]

fig, ax = plt.subplots(figsize=(11, 7))
bars = ax.bar(models, accuracies, color=colors, width=0.6, edgecolor='black', linewidth=0.5)

for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, yval + 0.015, f"{yval:.4f}",
            ha='center', va='bottom', fontsize=13, fontweight='bold', color='#333333')

ax.set_xlabel('Models', fontsize=14, labelpad=15, fontweight='bold', color='#333333')
ax.set_ylabel('Accuracy', fontsize=14, labelpad=15, fontweight='bold', color='#333333')
ax.set_title('Model Accuracy Comparison', fontsize=18, fontweight='bold', pad=20, color='#111111')

plt.xticks(fontsize=12, color='#333333', rotation=0)
plt.yticks(fontsize=12, color='#333333')
ax.set_ylim(0, 1.1)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#333333')
ax.spines['bottom'].set_color('#333333')
ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
print("Chart saved as 'model_comparison.png'")
plt.show()