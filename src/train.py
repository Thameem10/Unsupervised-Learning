import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.decomposition import PCA

from utils import load_data

# ---------------------------------------
# Load Processed Data
# ---------------------------------------

df = load_data("Ship_Performance_Processed_Dataset.csv")
X = df.values  # No target column — unsupervised

print("Dataset Shape:", df.shape)
print("Features:", df.columns.tolist())

# ---------------------------------------
# Step 1: Find Optimal K (Elbow Method)
# Fast: using MiniBatchKMeans for speed
# ---------------------------------------

print("\nFinding optimal K using Elbow Method...")

inertia_list     = []
silhouette_list  = []
k_range          = range(2, 11)

elbow_start = time.time()

for k in k_range:
    kmeans = MiniBatchKMeans(
        n_clusters=k,
        random_state=42,
        batch_size=1024,     # fast mini-batch processing
        n_init=3,            # reduced from default 10
        max_iter=100
    )
    kmeans.fit(X)
    inertia_list.append(kmeans.inertia_)
    sil = silhouette_score(X, kmeans.labels_, sample_size=500, random_state=42)  # sampled for speed
    silhouette_list.append(sil)
    print(f"  K={k} | Inertia: {kmeans.inertia_:.2f} | Silhouette: {sil:.4f}")

elbow_time = time.time() - elbow_start
print(f"\nElbow Search Time: {elbow_time:.2f} seconds")

# ---------------------------------------
# Step 2: Pick Best K (highest silhouette)
# ---------------------------------------

best_k = k_range[np.argmax(silhouette_list)]
print(f"\nBest K Selected: {best_k} (Silhouette: {max(silhouette_list):.4f})")

# ---------------------------------------
# Step 3: Train Final Model
# ---------------------------------------

print(f"\nTraining Final MiniBatchKMeans with K={best_k}...")
train_start = time.time()

final_model = MiniBatchKMeans(
    n_clusters=best_k,
    random_state=42,
    batch_size=1024,
    n_init=5,
    max_iter=300
)
final_model.fit(X)

train_time = time.time() - train_start
print(f"Training Time: {train_time:.2f} seconds")

labels = final_model.labels_

# ---------------------------------------
# Step 4: Evaluation Metrics
# ---------------------------------------

print("\n" + "="*50)
print("        EVALUATION METRICS")
print("="*50)

silhouette  = silhouette_score(X, labels, sample_size=1000, random_state=42)
db_score    = davies_bouldin_score(X, labels)
ch_score    = calinski_harabasz_score(X, labels)
inertia     = final_model.inertia_

print(f"Silhouette Score       : {silhouette:.4f}   (Higher is better | Range: -1 to 1)")
print(f"Davies-Bouldin Score   : {db_score:.4f}   (Lower is better  | 0 = perfect)")
print(f"Calinski-Harabasz Score: {ch_score:.4f}   (Higher is better)")
print(f"Inertia (WCSS)         : {inertia:.4f}   (Lower is better)")

# ---------------------------------------
# Step 5: Underfit / Overfit Diagnosis
# ---------------------------------------

print("\n" + "="*50)
print("        MODEL HEALTH DIAGNOSIS")
print("="*50)

if silhouette >= 0.5:
    print("✔  Silhouette ≥ 0.5 → Strong, well-separated clusters.")
elif silhouette >= 0.25:
    print("⚠  Silhouette 0.25–0.5 → Moderate clusters, may be underfitting.")
else:
    print("✘  Silhouette < 0.25 → Weak clusters → Underfitting detected.")

if db_score <= 1.0:
    print("✔  Davies-Bouldin ≤ 1.0 → Clusters are compact and well-separated.")
elif db_score <= 2.0:
    print("⚠  Davies-Bouldin 1.0–2.0 → Moderate separation, check K value.")
else:
    print("✘  Davies-Bouldin > 2.0 → Poor separation → Underfitting detected.")

if ch_score >= 1000:
    print("✔  Calinski-Harabasz ≥ 1000 → Dense, well-defined clusters.")
elif ch_score >= 200:
    print("⚠  Calinski-Harabasz 200–1000 → Acceptable but improvable.")
else:
    print("✘  Calinski-Harabasz < 200 → Poorly defined clusters → Underfitting.")

print("\nNote: Unsupervised models don't 'overfit' like supervised models.")
print("      Overfitting equivalent = Too many clusters (K too high), each")
print("      cluster has very few points with no real-world meaning.")

if best_k >= 8:
    print("⚠  K is high — consider reducing K to avoid over-segmentation.")
else:
    print("✔  K is in healthy range.")

# ---------------------------------------
# Step 6: Cluster Summary
# ---------------------------------------

print("\n" + "="*50)
print("        CLUSTER SUMMARY")
print("="*50)

df_result = df.copy()
df_result["Cluster"] = labels

cluster_summary = df_result.groupby("Cluster").agg(["mean", "count"]).round(3)
print(f"\nCluster Sizes:\n{df_result['Cluster'].value_counts().sort_index()}")
print(f"\nCluster Means (first 5 features):\n{df_result.groupby('Cluster')[df.columns[:5].tolist()].mean().round(3)}")

# ---------------------------------------
# Step 7: Elbow Plot + Silhouette Plot
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
PLOT_DIR = BASE_DIR / "data" / "processed"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Elbow Curve
axes[0].plot(list(k_range), inertia_list, marker="o", color="steelblue", linewidth=2)
axes[0].axvline(x=best_k, color="red", linestyle="--", label=f"Best K={best_k}")
axes[0].set_title("Elbow Method (Inertia vs K)")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("Inertia (WCSS)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Silhouette Curve
axes[1].plot(list(k_range), silhouette_list, marker="s", color="darkorange", linewidth=2)
axes[1].axvline(x=best_k, color="red", linestyle="--", label=f"Best K={best_k}")
axes[1].set_title("Silhouette Score vs K")
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(PLOT_DIR / "elbow_silhouette.png", dpi=150)
plt.close()
print("\n✔ Elbow + Silhouette plot saved.")

# ---------------------------------------
# Step 8: PCA Cluster Visualization
# ---------------------------------------

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)

plt.figure(figsize=(9, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="tab10", alpha=0.6, s=15)
plt.colorbar(scatter, label="Cluster")
plt.title(f"Cluster Visualization (PCA 2D) | K={best_k}")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.tight_layout()
plt.savefig(PLOT_DIR / "cluster_pca.png", dpi=150)
plt.close()
print("✔ PCA cluster visualization saved.")

# ---------------------------------------
# Step 9: Save Model + Labeled Data
# ---------------------------------------

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(final_model, MODEL_DIR / "ship_clustering_model.pkl")
df_result.to_csv(PLOT_DIR / "Ship_Performance_Clustered.csv", index=False)

total_time = elbow_time + train_time
print(f"\n✔ Model saved to: models/ship_clustering_model.pkl")
print(f"✔ Clustered data saved to: data/processed/Ship_Performance_Clustered.csv")
print(f"\nTotal Time (Elbow Search + Training): {total_time:.2f} seconds")
print("\nDone!")