# ============================================================
#   CUSTOMER SEGMENTATION USING K-MEANS CLUSTERING
#   Author  : KalaiyarasanJ178
#   Dataset : Mall Customers Dataset
# ============================================================

# ─── STEP 5 : Import Libraries ───────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import joblib
import os

print("✅ Libraries imported successfully.")

# ─── STEP 6 : Load Dataset ───────────────────────────────────
# Place your customers.csv inside the data/ folder
DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'customers.csv')

df = pd.read_csv(DATA_PATH)
print(f"\n✅ Dataset loaded — {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())

# ─── STEP 7 : Understand Dataset ─────────────────────────────
print("\n──── Dataset Info ────")
print(df.info())

print("\n──── Statistical Summary ────")
print(df.describe())

print("\n──── Null Values ────")
print(df.isnull().sum())

# ─── STEP 8 : Basic Visualisation ────────────────────────────

# Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df['Age'], bins=20, color='steelblue', edgecolor='white')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), 'visuals', 'age_distribution.png'))
plt.show()
print("✅ Age distribution plot saved.")

# Income vs Spending Score
plt.figure(figsize=(8, 5))
sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    data=df,
    color='tomato',
    edgecolor='white',
    s=80
)
plt.title('Income vs Spending Score')
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), 'visuals', 'income_vs_spending.png'))
plt.show()
print("✅ Income vs Spending Score plot saved.")

# ─── STEP 9 : Select Features ────────────────────────────────
# Using 2 most meaningful features for clean 2D cluster visualisation
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Optional 3-feature version (uncomment if needed):
# X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

print(f"\n✅ Features selected: {list(X.columns)}")

# ─── STEP 10 : Feature Scaling ───────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("✅ Feature scaling done using StandardScaler.")

# ─── STEP 11 : Elbow Method — Find Optimal Clusters ─────────
wcss = []
for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        init='k-means++',
        random_state=42,
        n_init=10
    )
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o', color='darkorange', linewidth=2)
plt.title('Elbow Method — Optimal Clusters')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS (Inertia)')
plt.xticks(range(1, 11))
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), 'visuals', 'elbow_method.png'))
plt.show()
print("✅ Elbow method plot saved. Observe the 'elbow point' to choose n_clusters.")

# ─── STEP 12 : Train KMeans Model ────────────────────────────
# Elbow method usually suggests 5 for Mall Customers dataset
N_CLUSTERS = 5

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    init='k-means++',
    random_state=42,
    n_init=10
)
y_kmeans = kmeans.fit_predict(X_scaled)
print(f"\n✅ KMeans model trained with {N_CLUSTERS} clusters.")

# ─── STEP 13 : Add Cluster Labels ────────────────────────────
df['Cluster'] = y_kmeans
print("\n✅ Cluster labels added to dataframe.")
print(df.head())

# ─── STEP 14 : Visualise Clusters ────────────────────────────
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x=df['Annual Income (k$)'],
    y=df['Spending Score (1-100)'],
    hue=df['Cluster'],
    palette='Set1',
    s=100,
    edgecolor='white'
)

# Plot cluster centroids
centers = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(
    centers[:, 0], centers[:, 1],
    s=200, c='black', marker='X', label='Centroids', zorder=5
)

plt.title('Customer Segments — KMeans Clustering')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend(title='Cluster')
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), 'visuals', 'clusters.png'))
plt.show()
print("✅ Cluster visualisation saved.")

# ─── STEP 15 : Interpret Clusters ────────────────────────────
# NOTE: Label meanings depend on your actual cluster output.
# Below is a typical interpretation for Mall Customers dataset.
cluster_labels = {
    0: "High Income, High Spending  (💎 Premium Customers)",
    1: "Low Income,  Low Spending   (💤 Conservative)",
    2: "Low Income,  High Spending  (🛒 Impulsive Buyers)",
    3: "High Income, Low Spending   (💼 Careful Spenders)",
    4: "Average Income & Spending   (😐 Typical Customers)"
}

print("\n──── Cluster Interpretation ────")
for k, v in cluster_labels.items():
    print(f"  Cluster {k} → {v}")

# ─── STEP 16 : Cluster Analysis Table ────────────────────────
cluster_summary = df.groupby('Cluster').mean(numeric_only=True).round(2)
print("\n──── Cluster Summary (Mean Values) ────")
print(cluster_summary)

# ─── STEP 17 : Evaluate Model ────────────────────────────────
score = silhouette_score(X_scaled, y_kmeans)
print(f"\n──── Model Evaluation ────")
print(f"  Silhouette Score : {score:.4f}")
if score >= 0.7:
    print("  Rating           : ⭐ Excellent (≥ 0.7)")
elif score >= 0.5:
    print("  Rating           : ✅ Good (0.5 – 0.7)")
else:
    print("  Rating           : ⚠️  Fair (< 0.5) — consider tuning clusters")

# ─── STEP 18 : Save Model ────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

joblib.dump(kmeans, os.path.join(MODELS_DIR, 'kmeans_model.pkl'))
joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))

print(f"\n✅ Model saved  → models/kmeans_model.pkl")
print(f"✅ Scaler saved → models/scaler.pkl")
print("\n🎉 Customer Segmentation pipeline complete!")

# -----------------------------------
# FINAL BUSINESS INSIGHTS
# -----------------------------------

print("""
FINAL BUSINESS INSIGHTS

Cluster 0:
Premium high-spending customers.

Cluster 1:
High income but careful spenders.

Cluster 2:
Average customers with balanced spending.

Cluster 3:
Discount-driven customers.

Cluster 4:
Low-value customer segment.
""")