
# Customer Segmentation Using K-Means Clustering

## Project Overview

This project focuses on grouping customers into different segments based on their annual income and spending behaviour.

A **K-Means Clustering** machine learning algorithm is used to identify groups of customers with similar characteristics without using predefined labels.

The project helps understand customer behaviour and allows businesses to develop targeted marketing strategies for different customer groups.

## Dataset

**Dataset:** Mall Customers Dataset

- **Source:** [Kaggle - Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
- **File Name:** `Mall_Customers.csv`

### Dataset Features

| Feature | Description |
|---|---|
| CustomerID | Unique customer identification number |
| Gender | Gender of the customer |
| Age | Age of the customer |
| Annual Income (k$) | Annual income of the customer |
| Spending Score (1-100) | Spending behaviour score assigned to the customer |

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-Learn

## Machine Learning Algorithm

**K-Means Clustering**

K-Means is an unsupervised machine learning algorithm that divides data points into a specified number of clusters based on their similarity.

In this project, customers are grouped using two features:

- Annual Income (k$)
- Spending Score (1-100)

## Project Workflow

1. Import required libraries.
2. Load the customer dataset.
3. Perform exploratory data analysis (EDA).
4. Check and handle missing values.
5. Select important features.
6. Apply feature scaling using StandardScaler.
7. Determine the optimal number of clusters using the Elbow Method.
8. Implement the K-Means Clustering algorithm.
9. Assign cluster labels to customers.
10. Calculate the Silhouette Score.
11. Visualize customer clusters and centroids.
12. Analyze customer segments.
13. Predict the cluster of a new customer.
14. Save the clustered dataset.

## Mathematical Concepts Used

### 1. Euclidean Distance

Used to calculate the distance between data points and cluster centroids.

### 2. Centroid Calculation

The centroid represents the mean position of all data points belonging to a cluster.

### 3. Within-Cluster Sum of Squares (WCSS)

Measures the sum of squared distances between data points and their respective cluster centroids.

### 4. Elbow Method

Used to determine the optimal number of clusters by observing changes in WCSS.

### 5. Silhouette Score

Used to evaluate how well-separated and appropriately grouped the clusters are.

## Project Structure

```text
KMeans-Customer-Segmentation/
│
├── Mall_Customers.csv
├── kmeans_clustering.py
├── requirements.txt
├── README.md
│
└── output/
    ├── income_distribution.png
    ├── spending_distribution.png
    ├── elbow_method.png
    ├── customer_clusters.png
    └── customer_segments.csv
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/KMeans-Customer-Segmentation.git
```

### 2. Navigate to the Project Directory

```bash
cd KMeans-Customer-Segmentation
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Project

```bash
python kmeans_clustering.py
```

## Results and Visualization

The project generates the following outputs:

- **Income Distribution:** Displays the distribution of annual income among customers.
- **Spending Distribution:** Displays the distribution of customer spending scores.
- **Elbow Method Graph:** Helps identify the optimal number of clusters.
- **Customer Clusters:** Visualizes customer groups using different colors and displays their centroids.
- **Customer Segments CSV:** Stores customer records along with their assigned cluster labels.

## Applications

- Customer segmentation
- Targeted marketing strategies
- Customer behaviour analysis
- Market research
- Business decision-making
- Identifying potential customers

## Advantages of K-Means Clustering

- Simple and easy to implement.
- Efficient for grouping large datasets.
- Does not require predefined labels.
- Helps identify patterns in customer behaviour.
- Produces easy-to-understand visualizations.

## Limitations

- Requires the number of clusters (K) to be specified.
- Sensitive to outliers.
- Initial centroid selection can affect results.
- Works best with compact and well-separated clusters.

## Conclusion

This project demonstrates how K-Means Clustering can be used to perform customer segmentation based on annual income and spending behaviour.

By grouping customers with similar characteristics, businesses can better understand their customers and make informed marketing decisions.

The project also provides practical experience with unsupervised machine learning, data preprocessing, feature scaling, cluster evaluation and data visualization.

---

**Developed using Python and Scikit-Learn.**
