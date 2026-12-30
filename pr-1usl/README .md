# Unsupervised Learning — PR 1
## Mall Customer Segmentation Using Clustering Algorithms

## 1. Project Overview

Customer segmentation helps retail businesses understand different types of customers and plan suitable marketing strategies for each group.

This project applies **unsupervised machine learning** to the Mall Customer Segmentation dataset. Three clustering algorithms are used:

- **K-Means Clustering**
- **Agglomerative Hierarchical Clustering**
- **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)**

Customers are grouped mainly according to their **Annual Income** and **Spending Score**. The project explores the data, prepares the features, applies the clustering algorithms, compares their results and discusses possible business insights for mall management.

## 2. Dataset Information

The project uses the **Mall Customer Segmentation Dataset**.

- **Dataset:** Mall Customer Segmentation Data
- **Source:** Kaggle
- **Dataset link:** [Mall Customer Segmentation Dataset](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
- **CSV filename:** `Mall_Customers.csv`
- **Number of records:** 200
- **Original columns:** 5
- **Domain:** Retail / Customer Analytics

### Dataset Features

| Column | Description |
|---|---|
| `CustomerID` | Unique customer identification number |
| `Gender` | Customer gender |
| `Age` | Customer age in years |
| `Annual Income (k$)` | Estimated annual income in thousands of dollars |
| `Spending Score (1-100)` | Mall-assigned score representing customer spending behaviour |

`CustomerID` is removed before clustering because it is an identifier rather than a measure of customer behaviour. The income and spending columns are renamed to `Annual_Income` and `Spending_Score`. Gender is converted into numerical labels for the exploratory analysis.

**Important:** Download `Mall_Customers.csv` from Kaggle and place it in the same directory as `UL_PR1.ipynb`.

## 3. Project Workflow

The notebook follows these main stages:

1. Load the customer dataset using Pandas.
2. Inspect the first records, data types, descriptive statistics, missing values and duplicate rows.
3. Rename selected columns and remove the customer identifier.
4. Encode the gender column.
5. Explore the data using histograms, a pairplot and a correlation heatmap.
6. Standardise the numerical features using `StandardScaler`.
7. Select annual income and spending score for the two-dimensional clustering analysis.
8. Apply K-Means, Agglomerative Hierarchical Clustering and DBSCAN.
9. Compare the clustering outputs using visualisations and evaluation metrics.
10. Interpret customer profiles and discuss possible marketing actions.

## 4. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is used to understand the customer data before applying clustering.

The notebook includes:

- **Histograms with KDE:** Show the distributions of age, annual income and spending score.
- **Pairplot:** Displays pairwise relationships between customer features and helps reveal possible groupings.
- **Correlation heatmap:** Shows the strength and direction of linear relationships between numerical features.

Annual income and spending score are selected for the main clustering analysis because they represent two useful dimensions of customer behaviour.

## 5. Data Preprocessing and Feature Scaling

The following preprocessing steps are performed:

- Rename `Annual Income (k$)` to `Annual_Income`.
- Rename `Spending Score (1-100)` to `Spending_Score`.
- Remove `CustomerID`.
- Encode `Gender` using `LabelEncoder`.
- Standardise `Age`, `Annual_Income` and `Spending_Score` using `StandardScaler`.
- Select `Annual_Income` and `Spending_Score` as the two features used by the clustering algorithms.

### Why is scaling important?

K-Means and DBSCAN use distance calculations. If numerical features have different ranges, a feature with larger values may have more influence on the distance. `StandardScaler` transforms the selected numerical columns to a comparable scale, helping prevent this issue.

## 6. Clustering Algorithms

### 6.1 K-Means Clustering

K-Means divides the dataset into a specified number of clusters. Each observation is assigned to the nearest centroid, and the centroids are updated until the clustering stabilises.

The notebook:

- Uses the **Elbow Method** to examine cluster counts from 1 to 10.
- Calculates inertia for each cluster count.
- Calculates **Silhouette Scores** for cluster counts from 2 to 10.
- Fits a K-Means model using `kmeans_k = 5` as the initial selected value.
- Visualises the customer groups and cluster centres.
- Creates a cluster profile using average age, annual income and spending score.

**Elbow Method:** Helps estimate a suitable number of clusters by identifying where the reduction in inertia begins to slow down.

**Silhouette Score:** Measures how well observations fit within their own clusters compared with other clusters. A higher score generally indicates better-defined clusters.

### 6.2 Agglomerative Hierarchical Clustering

Agglomerative Hierarchical Clustering is a bottom-up method. It starts with each observation as an individual cluster and repeatedly merges groups.

The notebook uses **Ward linkage**, which selects merges that minimise the increase in within-cluster variance.

The notebook:

- Calculates the Ward linkage matrix.
- Displays a dendrogram to examine the hierarchical structure.
- Fits an Agglomerative Clustering model with `hier_k = 5`.
- Visualises the resulting customer groups.
- Compares the hierarchical clustering output with K-Means.

A dendrogram shows how observations and groups are merged at different distances. It can help in deciding where to cut the hierarchy to form clusters.

### 6.3 DBSCAN Clustering

DBSCAN stands for **Density-Based Spatial Clustering of Applications with Noise**. It identifies clusters by finding areas with a high concentration of data points.

Unlike K-Means, DBSCAN does not require the number of clusters to be specified in advance. It can also identify observations that do not belong to dense groups and label them as noise (`-1`).

Two important parameters are:

- **`eps`:** The maximum neighbourhood distance between points.
- **`min_samples`:** The minimum number of nearby points required to form a dense region.

The notebook:

- Creates a 4-nearest-neighbour distance plot to help estimate `eps`.
- Tests multiple `eps` values (`0.2`, `0.3`, `0.4`, `0.5`, `0.6`).
- Tests multiple `min_samples` values (`3`, `4`, `5`, `6`).
- Builds a parameter-search results table with cluster count, noise-point count and Silhouette Score.
- Selects a usable parameter combination from the tested results, with fallback values if no valid combination is found.
- Visualises DBSCAN clusters and noise points.

## 7. Comparing the Clustering Algorithms

| Algorithm | Main Approach | Key Characteristic |
|---|---|---|
| K-Means | Centroid-based | Requires the number of clusters in advance |
| Agglomerative Hierarchical | Hierarchy-based | Builds a hierarchy by merging groups |
| DBSCAN | Density-based | Can identify noise and irregularly shaped clusters |

The notebook compares the algorithms using scatter plots and the following evaluation measures:

1. **Silhouette Score:** A higher score generally indicates better cluster cohesion and separation.
2. **Davies-Bouldin Index:** A lower score generally indicates better separation between clusters.
3. **Calinski-Harabasz Index:** A higher score generally indicates better-defined clusters.

For DBSCAN, noise points (`-1`) are excluded from the evaluation metrics. The scores should be considered together with the plots and number of clusters; one metric alone does not determine the best algorithm.

## 8. Customer Segments and Business Insights

The K-Means cluster profile is used to examine the customer groups. Based on the average annual income and spending score, the groups can be described as:

- **High Income, High Spenders:** Premium memberships, exclusive offers and loyalty rewards may be suitable.
- **High Income, Low Spenders:** Personalised recommendations and premium product promotions may encourage engagement.
- **Low Income, High Spenders:** Value bundles and reward points may support repeat visits.
- **Low Income, Low Spenders:** Affordable deals and seasonal discounts may be suitable.

These are general segment descriptions. Check the actual cluster profile table produced by the notebook before interpreting the groups.

### Recommended Algorithm

K-Means is a practical starting choice when customer groups need to be relatively easy to explain and use for marketing. Hierarchical clustering is useful for exploring relationships between groups, while DBSCAN is useful when identifying dense regions and noise points is important. The final choice should be based on the notebook's actual results and the business purpose.

## 9. Technologies and Libraries Used

The project is developed using Python and Jupyter Notebook.

| Technology / Library | Purpose |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Writing and running the project |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical plots and visualisation |
| Scikit-learn | Feature scaling, clustering and evaluation metrics |
| SciPy | Hierarchical clustering and dendrogram |

## 10. How to Run the Project

### Step 1: Get the project files

Download or clone the repository containing `UL_PR1.ipynb` and this README file.

### Step 2: Download the dataset

Download `Mall_Customers.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python).

### Step 3: Place the CSV file

Keep `Mall_Customers.csv` in the same folder as `UL_PR1.ipynb`.

### Step 4: Install the required libraries

Run this command in a terminal or command prompt:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy jupyter
```

### Step 5: Start Jupyter Notebook

```bash
jupyter notebook
```

### Step 6: Open the notebook

Open `UL_PR1.ipynb` in Jupyter Notebook.

### Step 7: Run all cells

Select **Kernel → Restart & Run All** to execute the notebook cells in order.

Review the generated charts, tables, cluster assignments and evaluation scores after execution.

## 11. Project Structure

The main project folder should contain at least the following files:

```text
Unsupervised-Learning-PR1/
│
├── UL_PR1.ipynb
├── Mall_Customers.csv
└── README.md
```

## 12. Conclusion

This project demonstrates how three unsupervised learning algorithms — K-Means, Agglomerative Hierarchical Clustering and DBSCAN — can be applied to mall customer segmentation.

Through data preprocessing, exploratory analysis, feature scaling, clustering and model comparison, customers are grouped according to annual income and spending behaviour. The resulting profiles can provide useful information for marketing decisions, customer engagement and promotional planning.

The project also demonstrates the differences between centroid-based, hierarchical and density-based clustering approaches.

---

**Project:** Unsupervised Learning — Practical Report 1  
**Dataset:** Mall Customer Segmentation Dataset (Kaggle)  
**Institute:** Red & White Skill Education
