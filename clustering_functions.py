import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.cluster.hierarchy import linkage, dendrogram
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans, MeanShift, DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, adjusted_rand_score
from minisom import MiniSom


###############################################################
################## A-priori segmentation ##################
###############################################################
def rfm_analysis(df, recency_col, frequency_col, monetary_col, n_segments=5):
    """
    Perform RFM (Recency, Frequency, Monetary) analysis by dividing customers into quintiles.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing customer transaction data
    recency_col : str
        Column name for recency values
    frequency_col : str
        Column name for frequency values
    monetary_col : str
        Column name for monetary values
    n_segments : int, optional
        Number of segments to create. Default is 5 (quintiles leading to 5x5x5=125 cells).
    
    Returns
    -------
    pd.DataFrame
        Original dataframe with added RFM scores and segment labels
    """
    df = df.copy()
    
    # df['R_score'] = pd.qcut(df[recency_col], q=n_segments, labels=range(n_segments, 0, -1), duplicates='drop')
    # For recency, manually create score categories because nearly no customers have recency > 1 (lower is better: recent = good)
    df['R_score'] = pd.cut(
        df[recency_col], 
        bins=[-0.001, 0.001, 1.001, 2.001, 3.001, np.inf],
        labels=[5, 4, 3, 2, 1],
        include_lowest=True
    )
    df['F_score'] = pd.qcut(df[frequency_col], q=n_segments, labels=range(1, n_segments + 1), duplicates='drop')
    df['M_score'] = pd.qcut(df[monetary_col], q=n_segments, labels=range(1, n_segments + 1), duplicates='drop')
    
    # Create RFM segment label (e.g., "515")
    df['RFM_segment'] = (
        df['R_score'].astype(str) + 
        df['F_score'].astype(str) + 
        df['M_score'].astype(str)
    )
    
    # Create overall RFM score
    df['RFM_score'] = df['R_score'].astype(int) + df['F_score'].astype(int) + df['M_score'].astype(int)

    # Display summary statistics
    print(f"Total customers: {len(df)}")
    print(f"\nRFM Score distribution:")
    print(df['RFM_score'].value_counts().sort_index())
    print(f"\nRFM segments value counts:")
    print(df['RFM_segment'].value_counts())
    return df


def visualize_rfm(df, n_segments=5):
    # Visualizations
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. RFM Score distribution
    axes[0].hist(df['RFM_score'], bins=range(3, 3*n_segments+2), edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('RFM Score')
    axes[0].set_ylabel('Number of Customers')
    axes[0].set_title('Distribution of RFM Scores')
    axes[0].grid(alpha=0.3)

    # 3. Segment size (top 10)
    top_segments = df['RFM_segment'].value_counts().head(10)
    axes[1].barh(range(len(top_segments)), top_segments.values)
    axes[1].set_yticks(range(len(top_segments)))
    axes[1].set_yticklabels(top_segments.index)
    axes[1].set_xlabel('Number of Customers')
    axes[1].set_title('Top 10 RFM Segments')
    axes[1].invert_yaxis()

    fig, axes = plt.subplots(3, 1, figsize=(8, 18))
    # 4. Heatmap of segment counts (R vs F, averaged over M)
    pivot = df.groupby(['R_score', 'F_score']).size().reset_index(name='count')
    pivot_table = pivot.pivot(index='R_score', columns='F_score', values='count').fillna(0)
    sns.heatmap(pivot_table, annot=True, fmt='.0f', cmap='YlOrRd', ax=axes[0])
    axes[0].set_xlabel('Frequency Score')
    axes[0].set_ylabel('Recency Score')
    axes[0].set_title('Customer Count by R and F Scores')

    # 5. Heatmap of R vs M
    pivot_rm = df.groupby(['R_score', 'M_score']).size().reset_index(name='count')
    pivot_table_rm = pivot_rm.pivot(index='R_score', columns='M_score', values='count').fillna(0)
    sns.heatmap(pivot_table_rm, annot=True, fmt='.0f', cmap='YlOrRd', ax=axes[1])
    axes[1].set_xlabel('Monetary Score')
    axes[1].set_ylabel('Recency Score')
    axes[1].set_title('Customer Count by R and M Scores')

    # 6. Heatmap of F vs M
    pivot_fm = df.groupby(['F_score', 'M_score']).size().reset_index(name='count')
    pivot_table_fm = pivot_fm.pivot(index='F_score', columns='M_score', values='count').fillna(0)
    sns.heatmap(pivot_table_fm, annot=True, fmt='.0f', cmap='YlOrRd', ax=axes[2])
    axes[2].set_xlabel('Monetary Score')
    axes[2].set_ylabel('Frequency Score')
    axes[2].set_title('Customer Count by F and M Scores')

    plt.tight_layout()
    plt.show()

    # Plot 3D scatter plot of R, F, M scores
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    scatter = ax.scatter(
        df['R_score'].astype(int), 
        df['F_score'].astype(int), 
        df['M_score'].astype(int),
        c=df['RFM_score'],
        cmap='viridis',
        alpha=0.6
    )
    ax.set_xlabel('Recency Score')
    ax.set_ylabel('Frequency Score')
    ax.set_zlabel('Monetary Score')
    ax.set_title('3D RFM Score Space')
    plt.colorbar(scatter, ax=ax, label='RFM Score')
    plt.tight_layout()
    plt.show()

    ### Visualize the quality of customers who are leaving vs. staying (uses percentages to normalize)
    # 1. Define Status based on Recency (R=5: Active; R=4: Cooling Down (Recent); R=1-3: At Risk / Lapsed)
    def define_status(r_score):
        if r_score == 5:
            return 'Active (R=5)'
        elif r_score == 4:
            return 'Cooling Down (R=4)'
        else:
            return 'At Risk/Lapsed (R=1-3)'

    df['Customer_Status'] = df['R_score'].astype(int).apply(define_status)

    # 2. Prepare Data for Plotting (Normalize to Percentage)-> "Of the Lapsed people, what % were High Spenders?"
    prop_data = (
        df.groupby(['Customer_Status', 'M_score'])
        .size()
        .reset_index(name='count')
    )
    
    # Calculate percentage within each status group
    prop_data['percentage'] = prop_data.groupby('Customer_Status')['count'].transform(lambda x: 100 * x / x.sum())

    # 3. Create the Plot
    plt.figure(figsize=(14, 7))
    sns.set_style("whitegrid")
    
    # Define custom palette: Green for Active, Orange for Cooling, Red for Risk
    custom_palette = {
        'Active (R=5)': '#2ecc71',       # Green
        'Cooling Down (R=4)': '#f1c40f', # Orange/Yellow
        'At Risk/Lapsed (R=1-3)': '#e74c3c' # Red
    }

    ax = sns.barplot(
        data=prop_data,
        x='M_score',
        y='percentage',
        hue='Customer_Status',
        palette=custom_palette,
        edgecolor='black',
        alpha=0.8
    )

    # 4. Polish the Chart
    plt.title('Churn Risk Profile: Monetary Value of Active vs. Lapsed Customers', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Monetary Score (1 = Low Value, 5 = High Value)', fontsize=12)
    plt.ylabel('Percentage of Group (%)', fontsize=12)
    plt.legend(title='Customer Status', title_fontsize='11', loc='upper left')
    
    # Add labels on bars
    for container in ax.containers:
        ax.bar_label(container, fmt='%.1f%%', padding=3, fontsize=9)

    plt.tight_layout()
    plt.show()

    # 5. Add Business Insight Annotation (Calculate the critical number: % of Lapsed users who were M=5)
    risk_group = prop_data[prop_data['Customer_Status'] == 'At Risk/Lapsed (R=1-3)']
    high_val_loss = risk_group[risk_group['M_score'] == 5]['percentage'].values
    val = high_val_loss[0] if len(high_val_loss) > 0 else 0
    print(f"\nCRITICAL INSIGHT: {val:.1f}% of 'At Risk' users are Top-Tier Spenders (M=5).")
    print("The size of the bars are roughly the same everywhere (~20%)")
    print("==> The highest-value customers (M=5) are quitting at the exact same rate as the low-value customers")
    print("A good loyalty program should retain top-tier customers better than low-value flyers")
    print("==> This loyalty program is failing to 'lock in' the VIPs. They are just as likely to churn as a random commuter (based on recency feature).")
    print("=====> High-Value Churn. 22% of our possibly lost customers are Top-Tier Spenders, indicating no retention advantage for VIPs.")



def cell_based_segmentation_table(df, col1, col2, n_segments=4):
    """
    Create a 2D segmentation table by dividing customers into quartiles
    for two variables and visualizing the distribution.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    col1 : str
        First column name for segmentation
    col2 : str
        Second column name for segmentation
    n_segments : int, optional
        Number of segments (quartiles). Default is 4.
    
    Returns
    -------
    pd.DataFrame
        Crosstab showing customer counts in each cell
    """
    df = df.copy()
    
    # Create quartile bins for both columns
    df[f'{col1}_segment'] = pd.qcut(df[col1], q=n_segments, labels=range(1, n_segments + 1), duplicates='drop')
    df[f'{col2}_segment'] = pd.qcut(df[col2], q=n_segments, labels=range(1, n_segments + 1), duplicates='drop')
    
    # Create crosstab
    segment_table = pd.crosstab(df[f'{col1}_segment'], df[f'{col2}_segment'])
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(segment_table, annot=True, fmt='d', cmap='YlOrRd', cbar_kws={'label': 'Customer Count'})
    
    # Draw diagonal line from top-left to bottom-right to separate segments more clearly
    plt.plot([0, n_segments], [0, n_segments], 'r-', linewidth=2)
    
    plt.xlabel(f'{col2} Segment')
    plt.ylabel(f'{col1} Segment')
    plt.title(f'Customer Segmentation: {col1} vs {col2}')
    plt.tight_layout()
    plt.show()
    
    return segment_table


def characterize_final_clusters(df, features, label_column='labels'):
    """Plots a heatmap to investigate the mean of the clusters to understand customer groups and suggest marketing strategies for the company"""

    # Visualize the cluster means with the population mean in the same heatmap (pop mean for baseline in interpretation)
    pop_mean = df[features].mean()
    means_per_label = df.groupby(label_column)[features].mean()
    df_pop = pd.concat([means_per_label.T, pd.Series(pop_mean, index=means_per_label.columns, name='Population Mean')], axis=1)

    label_counts = df[label_column].value_counts().sort_index()
    all_segments = sorted(df[label_column].unique())
    
    sns.set(style="whitegrid")
    fig, axes = plt.subplots(1,3, figsize=(20,8), width_ratios=[.6,.4,.4], tight_layout=True)

    # HEATMAP
    sns.heatmap(df_pop, ax=axes[0], center=0, cmap='PiYG', annot=True, fmt='.2f', linewidths=0.5, cbar_kws={'label': 'Standardized Mean'})
    axes[0].set_xlabel("Cluster Labels")
    axes[0].set_title("Heatmap of Cluster Means")

    # PARALLEL COORDINATES PLOT
    plt.sca(axes[1])
    pd.plotting.parallel_coordinates(
        means_per_label.reset_index(),
        label_column,
        color=sns.color_palette('tab10', n_colors=len(all_segments)),
        ax=axes[1]
    )
    axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1.5)
    axes[1].set_title('Parallel Coordinates: All Segments')
    axes[1].set_ylabel('Standardized Value')
    axes[1].set_xlabel('Features')
    axes[1].tick_params(axis='x', rotation=45)
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha='right')
    axes[1].legend(title='Cluster', loc='best', title_fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    # SIZE PLOT
    colors = sns.color_palette('tab10', n_colors=len(all_segments))
    sns.barplot(x=label_counts.index, y=label_counts.values, ax=axes[2], palette=colors, hue=label_counts.index)
    axes[2].set_title("Cluster Sizes")
    axes[2].set_xlabel("Cluster Labels")

    fig.suptitle("Cluster Profiling:")

    plt.show()


def evaluate_kmeans_clusters_new(
    X,
    k_range=range(2, 11),
    init_method="k-means++",
    random_state=8,
    n_stability_runs=5,
    plot=True
):
    """
    Evaluate KMeans clustering quality using multiple metrics
    (without Calinski-Harabasz) and recommend an optimal k.

    Metrics used:
    - Silhouette Score        (higher is better)
    - Davies-Bouldin Index    (lower is better)
    - Inertia                (lower is better)
    - Stability (ARI)         (higher is better)
    """

    results = {
        "k": [],
        "inertia": [],
        "silhouette": [],
        "davies_bouldin": [],
        "stability_ari": []
    }

    for k in k_range:
        labels_runs = []

        inertias = []
        silhouettes = []
        db_scores = []

        for seed in range(n_stability_runs):
            km = KMeans(
                n_clusters=k,
                init=init_method,
                random_state=random_state + seed,
                n_init=10
            )
            labels = km.fit_predict(X)
            labels_runs.append(labels)

            inertias.append(km.inertia_)
            silhouettes.append(silhouette_score(X, labels))
            db_scores.append(davies_bouldin_score(X, labels))

        # ---- Stability (pairwise ARI) ----
        ari_scores = []
        for i in range(len(labels_runs)):
            for j in range(i + 1, len(labels_runs)):
                ari_scores.append(
                    adjusted_rand_score(labels_runs[i], labels_runs[j])
                )

        results["k"].append(k)
        results["inertia"].append(np.mean(inertias))
        results["silhouette"].append(np.mean(silhouettes))
        results["davies_bouldin"].append(np.mean(db_scores))
        results["stability_ari"].append(np.mean(ari_scores))

    # ---- Normalize metrics ----
    def normalize(arr, higher_is_better=True):
        arr = np.array(arr)
        norm = (arr - arr.min()) / (arr.max() - arr.min() + 1e-9)
        return norm if higher_is_better else 1 - norm

    # ---- Aggregate score (no CH) ----
    score = (
        0.40 * normalize(results["silhouette"], True) +
        0.30 * normalize(results["stability_ari"], True) +
        0.15 * normalize(results["davies_bouldin"], False) +
        0.15 * normalize(results["inertia"], False)
    )

    results["aggregate_score"] = score.tolist()

    recommended_k = results["k"][np.argmax(score)]

    # ---- Plot ----
    if plot:
        plot_metric_vs_k(
            results["k"],
            results["inertia"],
            "Inertia",
            recommended_k
        )

        plot_metric_vs_k(
            results["k"],
            results["silhouette"],
            "Silhouette Score",
            recommended_k
        )

        plot_metric_vs_k(
            results["k"],
            results["davies_bouldin"],
            "Davies-Bouldin Index",
            recommended_k
        )

        plot_metric_vs_k(
            results["k"],
            results["stability_ari"],
            "Stability (ARI)",
            recommended_k
        )

        plot_metric_vs_k(
            results["k"],
            results["aggregate_score"],
            "Aggregate Score",
            recommended_k
        )

    return results, recommended_k

import matplotlib.pyplot as plt

def plot_metric_vs_k(
    k_values,
    metric_values,
    metric_name,
    recommended_k=None
):
    """
    Plot a clustering metric against k and optionally highlight
    the recommended k.

    Parameters
    ----------
    k_values : list or array
        Tested k values.
    metric_values : list or array
        Corresponding metric values.
    metric_name : str
        Name of the metric (used for title and y-axis).
    recommended_k : int, optional
        k value to highlight with a vertical line.
    """

    plt.figure(figsize=(6, 4))
    plt.plot(k_values, metric_values, marker="o")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel(metric_name)
    plt.title(f"{metric_name} vs k")
    plt.grid(True, alpha=0.3)

    if recommended_k is not None:
        plt.axvline(
            x=recommended_k,
            linestyle="--",
            linewidth=2,
            label=f"Recommended k = {recommended_k}"
        )
        plt.legend()

    plt.tight_layout()
    plt.show()



###############################################################
################## Hierarchical Clustering ##################
###############################################################

### HC-specific functions to compute R2 and plot R2 curves for different linkage methods on different number of clusters
def r2_for_clustering_result(X, labels):
    """Computes R2 for clustering result"""
    overall_mean = np.mean(X, axis=0)
    sst = np.sum((X - overall_mean)**2) # Total Sum of Squares

    # Iterate over clusters to compute SSW (Sum of Squares within clusters: needs to be small)
    ssw = 0
    for cluster in np.unique(labels):
        cluster_points = X[labels == cluster]
        cluster_mean = np.mean(cluster_points, axis=0)
        ssw += np.sum((cluster_points - cluster_mean)**2) # add the sum of squares for each cluster
    r2 = 1 - (ssw / sst) # equals ssb / sst
    return r2


def _r2_curve_for_linkages(X, max_k=10):
    """
    Creates dictionary with R² values for different linkage methods
    and number of clusters (k = 2 ... max_k).
    """

    linkages = ["ward", "complete", "average", "single"]
    r2_results = {link: [] for link in linkages}

    n_samples = X.shape[0]

    # Safety check
    max_k = min(max_k, n_samples - 1)

    if max_k < 2:
        raise ValueError(
            f"Need at least k>=2 for R² curve, got max_k={max_k}."
        )

    # Iterate over linkage methods and number of clusters
    for link in linkages:
        for k in range(2, max_k + 1):

            model = AgglomerativeClustering(
                n_clusters=k,
                linkage=link,
                metric="euclidean"
            )

            labels = model.fit_predict(X)
            r2 = r2_for_clustering_result(X, labels)

            r2_results[link].append(r2)

    return r2_results


def _plot_r2_curves(r2_results, max_k=None):
    """
    Plots R² curves for different linkage methods to compare performance
    across different numbers of clusters.
    """

    plt.figure(figsize=(10, 6))

    styles = {
        "ward": ("o-", "blue"),
        "complete": ("s--", "orange"),
        "average": ("d:", "green"),
        "single": ("x-.", "red")
    }

    for link, r2_values in r2_results.items():
        # k = 2 ... max_k
        k_range = np.arange(2, 2 + len(r2_values))

        marker, color = styles.get(link, ("o-", "black"))
        plt.plot(
            k_range,
            r2_values,
            marker,
            label=link,
            color=color
        )

    plt.title(r"$R^2$ plot for hierarchical methods", fontsize=18)
    plt.xlabel("Number of clusters", fontsize=14)
    plt.ylabel("R² metric", fontsize=14)
    plt.xticks(k_range)
    plt.legend(title="HC methods")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def _plot_dendrogram(X, method, truncate_levels):
    Z = linkage(X, method=method)

    plt.figure(figsize=(10, 6))
    dendrogram(
        Z,
        truncate_mode="level" if truncate_levels else None,
        p=truncate_levels
    )
    plt.title(f"Dendrogram ({method} linkage)")
    plt.xlabel("Samples")
    plt.ylabel("Distance")
    plt.tight_layout()
    plt.show()



def plot_to_compare_linkage_methods_and_clusters(
    df,
    feature_values,
    max_k=10,
    truncate_levels=5
):
    X = df[feature_values].values
    n_samples = X.shape[0]

    max_k = min(max_k, n_samples - 1) # for final cluster join if k1 != k2

    r2_results = _r2_curve_for_linkages(X, max_k)

    _plot_r2_curves(r2_results)
    _plot_dendrogram(X, method="ward", truncate_levels=truncate_levels)

    return r2_results



def hierarchical_clustering(df, features, n_clusters, linkage='ward', metric='euclidean'):
    hclust = AgglomerativeClustering(linkage=linkage, metric=metric, n_clusters=n_clusters) # n_clusters chosen based on R2 curve analysis above
    hc_labels = hclust.fit_predict(df[features]) # Only applied to scaled metric features (fit part of fit_transform calculates distance-matrix)

    # Add labels to the df
    labels_series = pd.Series(hc_labels, 
                            name='labels', 
                            index=df.index # index to ensure that the indices match when concatenating later
                            )
    return pd.Series(
        hc_labels,
        index=df.index,
        name="bhv_cluster_hc",
    )


###############################################################
################## KMeans ##################
###############################################################

def evaluate_kmeans_clusters(
    X,
    k_range=range(2, 11),
    init_method="k-means++",
    random_state=8,
    plot=True
):
    """
    Evaluate KMeans clustering quality for a range of k values.
    
    Parameters
    ----------
    X : array-like or DataFrame
        The input data (e.g., PCA-transformed data).
        
    k_range : iterable of int, optional
        Range of k values to test. Default: range(2, 11)
        
    init_method : str, optional
        Initialization method for KMeans. Default: "k-means++"
        
    random_state : int, optional
        Random state for reproducibility. Default: 8
        
    plot : bool, optional
        Whether to produce elbow + silhouette plots. Default: True
        
    Returns
    -------
    inertias : list of float
        Inertia values for each k.
        
    silhouettes : list of float
        Silhouette scores for each k.
    """

    inertias = []
    silhouettes = []

    for k in k_range:
        km = KMeans(
            n_clusters=k,
            init=init_method,
            random_state=random_state
        )
        labels = km.fit_predict(X)

        inertias.append(km.inertia_)                            # total variance within the cluster (SSw: sum of squared distances to centroid)
        silhouettes.append(silhouette_score(X, labels))


    # Plot results
    if plot:
        plt.figure(figsize=(12, 5))

        # Elbow plot
        plt.subplot(1, 2, 1)
        plt.plot(list(k_range), inertias, marker='o')
        plt.xlabel("k")
        plt.ylabel("Inertia: SSw")
        plt.title("Inertia plot by k")

        # Silhouette plot
        plt.subplot(1, 2, 2)
        plt.plot(list(k_range), silhouettes, marker='o')
        plt.xlabel("k")
        plt.ylabel("Silhouette Score")
        plt.title("Silhouette Score by k")

        plt.tight_layout()
        plt.show()

    return inertias, silhouettes


def fit_kmeans(df, k, random_state=8):
    """
    Fit KMeans++ for a chosen k.
    
    Returns
    -------
    {
        "model": fitted KMeans model,
        "labels": cluster labels,
        "centroids": centroid matrix
    }
    """
    km = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=random_state
    )

    labels = km.fit_predict(df)

    return pd.Series(
        labels,
        index=df.index,
        name="bhv_cluster_km"
    )

###############################################################
########################### SOM  ##############################
###############################################################

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from minisom import MiniSom
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score


def train_som(
    df: pd.DataFrame,
    columns: list,
    grid_x: int = 10,
    grid_y: int = 10,
    sigma: float = 1.0,
    learning_rate: float = 0.3,
    n_iter: int = 5000,
    random_state: int = 42,
):
    """
    Data-driven SOM training with:
    - Grid size tuning (around 5*sqrt(N))
    - Sigma schedule tuning
    - QE / TE based selection

    API remains unchanged.
    """

    X = df[columns].values.astype(float)
    n_samples, n_features = X.shape
    rng = np.random.RandomState(random_state)

    # ==========================================================
    # 1) GRID CANDIDATES (around 5*sqrt(N))
    # ==========================================================
    M0 = int(5 * np.sqrt(n_samples))
    grid_factors = [0.7, 0.85, 1.0, 1.15, 1.3]

    grid_candidates = []
    for f in grid_factors:
        M = int(M0 * f)
        g = int(np.sqrt(M))
        grid_candidates.append((g, g))

    grid_candidates = list(dict.fromkeys(grid_candidates))  # unique

    # ==========================================================
    # 2) GRID SELECTION (QE only, coarse SOM)
    # ==========================================================
    grid_results = []

    for gx, gy in grid_candidates:
        som_tmp = MiniSom(
            gx, gy, n_features,
            sigma=max(gx, gy) / 2,
            learning_rate=learning_rate,
            random_seed=random_state
        )
        som_tmp.random_weights_init(X)
        som_tmp.train_random(X, int(n_iter * 0.4))

        W = som_tmp.get_weights()
        qe = np.mean([
            np.linalg.norm(x - W[som_tmp.winner(x)])
            for x in X
        ])

        grid_results.append((qe, gx, gy))

    # Best grid = lowest QE
    grid_results.sort(key=lambda x: x[0])
    _, best_gx, best_gy = grid_results[0]

    # ==========================================================
    # 3) SIGMA TUNING for best grid
    # ==========================================================
    sigma_start = max(best_gx, best_gy) / 2
    sigma_end_candidates = [1.5, 2.0, 2.5]

    best_score = np.inf
    best_state = None

    for sigma_end in sigma_end_candidates:
        som_tmp = MiniSom(
            best_gx, best_gy, n_features,
            sigma=sigma_start,
            learning_rate=learning_rate,
            random_seed=random_state
        )
        som_tmp.random_weights_init(X)

        # Phase 1 – topology
        som_tmp.train_random(X, int(n_iter * 0.7))

        # Phase 2 – refinement
        som_tmp.sigma = sigma_end
        som_tmp.learning_rate = learning_rate * 0.5
        som_tmp.train_random(X, int(n_iter * 0.3))

        W = som_tmp.get_weights()
        W_flat = W.reshape(-1, n_features)
        gy = W.shape[1]

        # QE
        qe = np.mean([
            np.linalg.norm(x - W[som_tmp.winner(x)])
            for x in X
        ])

        # TE
        te_cnt = 0
        for x in X:
            d = np.linalg.norm(W_flat - x, axis=1)
            bmu1, bmu2 = np.argsort(d)[:2]
            i1, j1 = divmod(bmu1, gy)
            i2, j2 = divmod(bmu2, gy)
            if abs(i1 - i2) + abs(j1 - j2) > 1:
                te_cnt += 1
        te = te_cnt / len(X)

        grid_score = qe + 0.7 * te

        if grid_score < best_score:
            best_score = grid_score
            best_state = (som_tmp, qe, te, sigma_end)

    # ==========================================================
    # 4) FINAL MODEL
    # ==========================================================
    som, qe_after, te_after, sigma_final = best_state

    # Store diagnostics
    som.qe_after = qe_after
    som.te_after = te_after
    som.sigma_final = sigma_final
    som.grid_x = best_gx
    som.grid_y = best_gy

    # ==========================================================
    # 5) Weights DataFrame
    # ==========================================================
    W = som.get_weights()
    weights_flat = W.reshape(-1, n_features)

    weights_df = pd.DataFrame(weights_flat, columns=columns)
    weights_df["grid_x"] = np.repeat(np.arange(best_gx), best_gy)
    weights_df["grid_y"] = np.tile(np.arange(best_gy), best_gx)
    weights_df["neuron_id"] = np.arange(len(weights_df))

    return som, weights_df



def cluster_som_neurons_with_kmeans(
    weights_df: pd.DataFrame,
    feature_columns: list,
    k: int,
    random_state: int = 42,
):
    """
    KMeans clustering on SOM neurons (scaled weights).
    """

    Z = StandardScaler().fit_transform(
        weights_df[feature_columns].values
    )

    km = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=random_state,
    )

    neuron_labels = km.fit_predict(Z)

    weights_df = weights_df.copy()
    weights_df["som_km_cluster"] = neuron_labels

    return weights_df, km


def assign_som_kmeans_clusters_to_data(
    df: pd.DataFrame,
    som: MiniSom,
    weights_df: pd.DataFrame,
    feature_columns: list,
    cluster_col: str = "som_km_cluster",
):
    """
    Assign SOM+KMeans clusters to original data via BMU mapping.
    """

    X = df[feature_columns].values.astype(float)
    n_y = som._weights.shape[1]

    bmu_ids = []
    for x in X:
        i, j = som.winner(x)
        bmu_ids.append(i * n_y + j)

    bmu_ids = pd.Series(bmu_ids, index=df.index, name="bmu_id")

    return bmu_ids.map(
        weights_df.set_index("neuron_id")[cluster_col]
    )


def som_diagnostics_and_weights(
    som,
    df: pd.DataFrame,
    columns: list,
    figsize: tuple = (6, 6),
):
    """
    Compute and visualize:
    - SOM U-Matrix
    - SOM Hit Map

    Robust against missing QE / TE attributes.
    """

    # ------------------------------------------------------------
    # Safe access to diagnostics
    # ------------------------------------------------------------
    qe_before = getattr(som, "qe_before", None)
    qe_after  = getattr(som, "qe_after", None)
    te_before = getattr(som, "te_before", None)
    te_after  = getattr(som, "te_after", None)

    # ------------------------------------------------------------
    # U-Matrix
    # ------------------------------------------------------------
    u_matrix = som.distance_map()
    grid_x, grid_y = u_matrix.shape

    title_lines = ["SOM U-Matrix"]

    if qe_before is not None and qe_after is not None:
        qe_imp = (1 - qe_after / qe_before) * 100 if qe_before > 0 else np.nan
        title_lines.append(f"QE: {qe_after:.3f} (Δ {qe_imp:.1f}%)")

    if te_before is not None and te_after is not None:
        te_imp = (1 - te_after / te_before) * 100 if te_before > 0 else np.nan
        title_lines.append(f"TE: {te_after:.3f} (Δ {te_imp:.1f}%)")

    plt.figure(figsize=figsize)
    plt.imshow(u_matrix, cmap="viridis")
    plt.colorbar(label="Average distance to neighbors")
    plt.title(" | ".join(title_lines))
    plt.xlabel("Grid Y")
    plt.ylabel("Grid X")
    plt.show()

    # ------------------------------------------------------------
    # Hit Map
    # ------------------------------------------------------------
    X = df[columns].values.astype(float)
    hit_map = np.zeros((grid_x, grid_y))

    for x in X:
        i, j = som.winner(x)
        hit_map[i, j] += 1

    plt.figure(figsize=figsize)
    plt.imshow(hit_map, cmap="Blues")
    plt.colorbar(label="Number of data points")
    plt.title("SOM Hit Map")
    plt.xlabel("Grid Y")
    plt.ylabel("Grid X")
    plt.show()

    # ------------------------------------------------------------
    # Weights DataFrame (unchanged)
    # ------------------------------------------------------------
    weights = som.get_weights()
    weights_flat = weights.reshape(-1, weights.shape[2])

    weights_df = pd.DataFrame(weights_flat, columns=columns)
    weights_df["grid_x"] = np.repeat(np.arange(grid_x), grid_y)
    weights_df["grid_y"] = np.tile(np.arange(grid_y), grid_x)

    return weights_df, u_matrix, hit_map



def evaluate_som_kmeans(
    df_inliers: pd.DataFrame,
    features: list,
    som,
    weights_df: pd.DataFrame,
    k: int,
    random_state: int = 42,
    stability_runs: int = 10,
):
    """
    Evaluate SOM + KMeans using:
    - QE / TE (from trained SOM)
    - Inertia
    - Silhouette
    - Stability (ARI)
    """

    qe = som.qe_after
    te = som.te_after

    Z = StandardScaler().fit_transform(
        weights_df[features].values
    )

    km = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=random_state,
    )
    labels = km.fit_predict(Z)

    inertia = km.inertia_
    silhouette = silhouette_score(Z, labels)

    # Stability (ARI)
    ari_scores = []
    base_labels = labels.copy()

    for seed in range(random_state, random_state + stability_runs):
        km_i = KMeans(
            n_clusters=k,
            init="k-means++",
            random_state=seed,
        )
        labels_i = km_i.fit_predict(Z)
        ari_scores.append(
            adjusted_rand_score(base_labels, labels_i)
        )

    stability = np.mean(ari_scores)

    gx, gy = som.get_weights().shape[:2]

    return pd.DataFrame(
        [{
            "qe": qe,
            "te": te,
            "inertia": inertia,
            "silhouette": silhouette,
            "stability_ari": stability,
            "k": k,
            "som_grid": f"{gx}x{gy}",
        }]
    )


    # ------------------------------------------------------------
    # U-Matrix
    # ------------------------------------------------------------
    u_matrix = som.distance_map()
    grid_x, grid_y = u_matrix.shape

    plt.figure(figsize=figsize)
    plt.imshow(u_matrix, cmap="viridis")
    plt.colorbar(label="Average distance to neighbors")
    plt.title("SOM U-Matrix")
    plt.xlabel("Grid Y")
    plt.ylabel("Grid X")
    plt.show()

    # ------------------------------------------------------------
    # Hit Map
    # ------------------------------------------------------------
    X = df[columns].values.astype(float)
    hit_map = np.zeros((grid_x, grid_y))

    for x in X:
        i, j = som.winner(x)
        hit_map[i, j] += 1

    plt.figure(figsize=figsize)
    plt.imshow(hit_map, cmap="Blues")
    plt.colorbar(label="Number of data points")
    plt.title("SOM Hit Map")
    plt.xlabel("Grid Y")
    plt.ylabel("Grid X")
    plt.show()

    # ------------------------------------------------------------
    # Weights DataFrame
    # ------------------------------------------------------------
    weights = som.get_weights()  # (grid_x, grid_y, n_features)
    weights_flat = weights.reshape(-1, weights.shape[2])

    weights_df = pd.DataFrame(weights_flat, columns=columns)
    weights_df["grid_x"] = np.repeat(np.arange(grid_x), grid_y)
    weights_df["grid_y"] = np.tile(np.arange(grid_y), grid_x)

    return weights_df, u_matrix, hit_map

########################################################
################## Density Based Clustering ############
########################################################

def fit_dbscan(
    X,
    eps,
    min_samples=20,
    metric="euclidean"
):
    """
    Fit DBSCAN clustering.

    Parameters
    ----------
    X : array-like or DataFrame
        Scaled input data.
    eps : float
        Neighborhood radius.
    min_samples : int
        Minimum samples to form a core point.
    metric : str
        Distance metric.

    Returns
    -------
    pd.Series
        Cluster labels (-1 = noise)
    """
    db = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric=metric
    )

    labels = db.fit_predict(X)

    return pd.Series(
        labels,
        index=X.index if hasattr(X, "index") else None,
        name="bhv_cluster_dbscan"
    )

def evaluate_dbscan(
    X,
    eps_values, # we used eps_values = np.linspace(0.3, 1.5, 10) and min_samples_values = [10, 30, 50] to plot your metrics and balance performance (shillhouette), nois and interpretability (Number Clusters)
    min_samples_values,
    metric="euclidean",
    plot=True
):
    results = []

    for eps in eps_values:
        for ms in min_samples_values:
            db = DBSCAN(
                eps=eps,
                min_samples=ms,
                metric=metric
            )

            labels = db.fit_predict(X)

            mask = labels != -1
            n_clusters = len(np.unique(labels[mask]))
            pct_noise = np.mean(labels == -1)

            if n_clusters > 1 and mask.sum() > n_clusters:
                sil = silhouette_score(X[mask], labels[mask])
            else:
                sil = np.nan

            results.append({
                "eps": eps,
                "min_samples": ms,
                "n_clusters": n_clusters,
                "pct_noise": pct_noise,
                "silhouette": sil
            })

    df = pd.DataFrame(results)

    if plot:
        _plot_dbscan_results(df)

    return df


def _plot_dbscan_results(df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    axes[0].scatter(df["eps"], df["n_clusters"])
    axes[0].set_title("Clusters vs eps")

    axes[1].scatter(df["eps"], df["pct_noise"])
    axes[1].set_title("Noise ratio vs eps")

    axes[2].scatter(df["eps"], df["silhouette"])
    axes[2].set_title("Silhouette (non-noise)")

    plt.tight_layout()
    plt.show()


def evaluate_mean_shift(
    X,
    bandwidths,
    plot=True
):
    """
    Evaluate Mean Shift clustering quality for a range of bandwidth values.

    Parameters
    ----------
    X : array-like
        Scaled input data.
        
    bandwidths : iterable of float
        Bandwidth values to test.
        
    plot : bool
        Whether to produce diagnostic plots.

    Returns
    -------
    results : dict
        Dictionary with bandwidth, n_clusters, silhouette scores.
    """

    n_clusters_list = []
    silhouettes = []

    for bw in bandwidths:
        ms = MeanShift(bandwidth=bw, bin_seeding=True)
        labels = ms.fit_predict(X)

        n_clusters = len(np.unique(labels))
        n_clusters_list.append(n_clusters)

        # Silhouette only makes sense if >1 cluster
        if n_clusters > 1:
            silhouettes.append(silhouette_score(X, labels))
        else:
            silhouettes.append(np.nan)

    if plot:
        plt.figure(figsize=(12, 5))

        # Number of clusters vs bandwidth
        plt.subplot(1, 2, 1)
        plt.plot(bandwidths, n_clusters_list, marker="o")
        plt.xlabel("Bandwidth")
        plt.ylabel("Number of clusters")
        plt.title("Clusters vs Bandwidth")

        # Silhouette vs bandwidth
        plt.subplot(1, 2, 2)
        plt.plot(bandwidths, silhouettes, marker="o")
        plt.xlabel("Bandwidth")
        plt.ylabel("Silhouette Score")
        plt.title("Silhouette vs Bandwidth")

        plt.tight_layout()
        plt.show()

    return {
        "bandwidth": list(bandwidths),
        "n_clusters": n_clusters_list,
        "silhouette": silhouettes
    }

def fit_mean_shift(
    df,
    bandwidth, # in evaluate_mean_shift we tried different bandwidths (0.3, 0.5, 0.7, 1.0, 1.3, 1.6]) and plottet NUmber of Clusters and Shilouette Sore to find a good balance between performace and interpretability
    bin_seeding=True,
    min_bin_freq=1
):
    """
    Fit Mean Shift clustering with a fixed bandwidth.

    Parameters
    ----------
    df : DataFrame or array-like
        Scaled input data.
        
    bandwidth : float
        Kernel bandwidth for Mean Shift.
        
    bin_seeding : bool, optional
        Use bin seeding to speed up computation. Default: True.
        
    min_bin_freq : int, optional
        Minimum number of points in a bin to be considered a seed.
        Increase to reduce tiny clusters.

    Returns
    -------
    labels : pd.Series
        Cluster labels aligned with df.index.
    """

    ms = MeanShift(
        bandwidth=bandwidth,
        bin_seeding=bin_seeding,
        min_bin_freq=min_bin_freq
    )

    labels = ms.fit_predict(df)

    return pd.Series(
        labels,
        index=df.index if hasattr(df, "index") else None,
        name="bhv_cluster_ms"
    )
########################################################
############## Evaluate Clustering #####################
########################################################

def evaluate_clustering(X, labels):
    """
    Evaluate clustering quality using R² (variance explained),
    Davies–Bouldin Index, and Silhouette Score.

    Supports:
    - single clustering (1D labels)
    - multiple runs (list / 2D array / DataFrame of labels)

    Rows with invalid labels (NaN or -1) are excluded per run.

    Parameters
    ----------
    X : array-like or DataFrame, shape (n_samples, n_features)
        Feature matrix used for clustering.

    labels : array-like, Series, list of arrays, or DataFrame
        Cluster labels (single run or multiple runs).

    Returns
    -------
    dict with mean (and std if multiple runs) clustering quality metrics.
    """

    # --- Prepare X ---
    X = pd.DataFrame(X).reset_index(drop=True)

    # --- Normalize labels input ---
    if isinstance(labels, (list, tuple)):
        labels_runs = [pd.Series(l).reset_index(drop=True) for l in labels]
    elif isinstance(labels, pd.DataFrame):
        labels_runs = [
            labels[col].reset_index(drop=True) for col in labels.columns
        ]
    else:
        labels_runs = [pd.Series(labels).reset_index(drop=True)]

    silhouettes = []
    dbis = []
    r2s = []
    n_clusters_list = []
    n_points_list = []

    # --- Evaluate each run ---
    for lbl in labels_runs:
        valid_mask = lbl.notna() & (lbl != -1)

        X_valid = X.loc[valid_mask].values
        labels_valid = lbl.loc[valid_mask].values

        if len(np.unique(labels_valid)) < 2:
            continue  # skip invalid runs

        # --- R² (variance explained) ---
        overall_mean = X_valid.mean(axis=0)
        tss = np.sum((X_valid - overall_mean) ** 2)

        wss = 0.0
        for k in np.unique(labels_valid):
            cluster_points = X_valid[labels_valid == k]
            cluster_mean = cluster_points.mean(axis=0)
            wss += np.sum((cluster_points - cluster_mean) ** 2)

        r2s.append(1 - (wss / tss))

        # --- Davies–Bouldin ---
        dbis.append(davies_bouldin_score(X_valid, labels_valid))

        # --- Silhouette ---
        silhouettes.append(silhouette_score(X_valid, labels_valid))

        n_clusters_list.append(len(np.unique(labels_valid)))
        n_points_list.append(len(labels_valid))

    if len(silhouettes) == 0:
        raise ValueError("No valid clustering runs to evaluate.")

    # --- Aggregate results ---
    result = {
        "r2_variance_explained": float(np.mean(r2s)),
        "davies_bouldin": float(np.mean(dbis)),
        "silhouette": float(np.mean(silhouettes)),
        "n_clusters": int(np.round(np.mean(n_clusters_list))),
        "n_evaluated_points": int(np.round(np.mean(n_points_list))),
    }

    # Add uncertainty if multiple runs
    if len(labels_runs) > 1:
        result.update({
            "r2_std": float(np.std(r2s)),
            "davies_bouldin_std": float(np.std(dbis)),
            "silhouette_std": float(np.std(silhouettes)),
        })

    return result

#############################################################
###################### Profiling ############################
#############################################################

def plot_stacked_feature_distribution_by_cluster(
    df,
    features,
    cluster_col="cluster",
    normalize=True,
    figsize=(8, 4),
    min_category_share=0.02
):
    """
    Stacked bar plots showing feature distributions within clusters.
    Handles boolean, binary, and categorical features safely.
    """

    clusters = sorted(df[cluster_col].unique())

    for feature in features:

        df_plot = df.copy()

        # Detect boolean / binary features
        if pd.api.types.is_bool_dtype(df_plot[feature]) or \
           set(df_plot[feature].dropna().unique()).issubset({0, 1}):

            categories = sorted(df_plot[feature].dropna().unique())

        else:
            # global category distribution (ordering & filtering)
            global_dist = df_plot[feature].value_counts(normalize=True)

            categories = global_dist[global_dist >= min_category_share].index.tolist()
            rare_categories = global_dist[global_dist < min_category_share].index.tolist()

            if rare_categories:
                df_plot[feature] = df_plot[feature].replace(rare_categories, "Other")
                categories = categories + ["Other"]

        # cluster-wise distribution
        dist = (
            df_plot
            .groupby(cluster_col)[feature]
            .value_counts(normalize=normalize)
            .rename("value")
            .reset_index()
        )

        pivot = (
            dist.pivot(
                index=cluster_col,
                columns=feature,
                values="value"
            )
            .fillna(0)
            .reindex(clusters)
            .reindex(columns=categories)
        )

        # plotting
        ax = pivot.plot(
            kind="bar",
            stacked=True,
            figsize=figsize,
            width=0.7,
            edgecolor="white"
        )

        ax.set_title(f"{feature} – distribution within clusters", fontsize=12)
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Share" if normalize else "Count")

        if normalize:
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
            ax.set_ylim(0, 1)

        ax.legend(
            title=feature,
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            frameon=False
        )

        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

        plt.tight_layout()
        plt.show()
