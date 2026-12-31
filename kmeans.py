import os
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

df=pd.read_csv("Mall_Customers.csv")
print("\nFirst Five Rows:")
print(df.head())
print("\nDataset Information:")
print(df.info())
print("\nDataset Shape:")
print(df.shape)
print("\nStatistical Summary:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())
df = df.dropna()
print("\nMissing values after cleaning:")
print(df.isnull().sum())

plt.figure(figsize=(7,5))
sns.histplot(
    data=df,
    x='Annual Income (k$)',
    kde=True
)
plt.title("Annual Income Distribution")
plt.show()

plt.figure(figsize=(7,5))
sns.histplot(
    data=df,
    x='Spending Score (1-100)',
    kde=True
)


X=df[
    ['Annual Income (k$)','Spending Score (1-100)']
    ]
print("Selected Features:")
print(X.head())
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)


wcss=[]
for k in range(1,11):
    model=KMeans(
        n_clusters=k,
        init='k-means++',
        n_init=10,
        random_state=42
    )
    model.fit(X_scaled)
    wcss.append(model.inertia_)

plt.figure(figsize=(8,5))
plt.plot(
    range(1,11),
    wcss,
    marker='o'
)
plt.xlabel("Number of Clusters (k)")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.xticks(range(1,11))
plt.grid()
plt.show()


kmeans=KMeans(
    n_clusters=5,
    init='k-means++',
    n_init=10,
    max_iter=300,
    random_state=42
)
kmeans.fit(X_scaled)
df['Cluster']=kmeans.labels_
print("Customer Cluster")
print(df.head(10))
score=silhouette_score(
    X_scaled,
    kmeans.labels_
)
print("Silhouette Score:", round(score, 4))


centroids=scaler.inverse_transform(
    kmeans.cluster_centers_
)
print("Cluster Centroids")
print(centroids)


plt.figure(figsize=(10,6))
sns.scatterplot(
    data=df,
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='viridis',
    s=100
)


plt.scatter(
    centroids[:,0],
    centroids[:,1],
    color='red',
    marker='X',
    s=250,
    label='Centroids'
)
plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


cluster_analysis=df.groupby('Cluster')[
    ['Annual Income (k$)','Spending Score (1-100)']
    ].mean()
print("Cluster Analysis")
print(cluster_analysis)
print("Customer in Each Cluster:")
print(df['Cluster'].value_counts().sort_index())


income=float(input("\nEnter Annual Inncome (k$):"))
spending=float(input("\nEnter Spending Score (1-100):"))
new_customer=pd.DataFrame({
    'Annual Income (k$)':[income],
    'Spending Score (1-100)':[spending]
})
new_customer_scaled=scaler.transform(new_customer)
predicted_cluster=kmeans.predict(new_customer_scaled)
print("Predicted Customer Cluster:",predicted_cluster[0])
