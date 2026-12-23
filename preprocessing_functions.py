"""
This file includes the preprocessing functions necessary to prepare the data for clustering.
"""

import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from math import ceil
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from IPython.display import display




##################################################################################
################# Used in Section 1.1  Preliminary Data Cleaning #################
##################################################################################

### This function cleans data errors that were identified in the EDA part
def clean_data_errors(df_cleaned_data_errors):
    print(f"Shape of dataset before data cleaning: {df_cleaned_data_errors.shape}")
    print("_"*100)
    print("")

    # Customers with cancellation_date before enrollment_date
    mask_cancellation_before_enrollment = (df_cleaned_data_errors['cancellation_date'].notna()) & (df_cleaned_data_errors['cancellation_date'] < df_cleaned_data_errors['enrollment_date'])
    print(f"Number of customers with cancellation_date before enrollment_date: {mask_cancellation_before_enrollment.sum()} (of {len(df_cleaned_data_errors)})")
    df_cleaned_data_errors = df_cleaned_data_errors[~mask_cancellation_before_enrollment]

    # Customers with enrollment_type 2021 Promotion even though they enrolled before 2021
    mask_enrollment_type_2021_promo_before_2021 = (df_cleaned_data_errors['enrollment_type'] == '2021 Promotion') & (df_cleaned_data_errors['enrollment_date'] < '2021-01-01')
    print(f"Number of customers with enrollment_type '2021 Promotion' but enrollment_date before 2021: {mask_enrollment_type_2021_promo_before_2021.sum()} (of {len(df_cleaned_data_errors)})")
    df_cleaned_data_errors = df_cleaned_data_errors[~mask_enrollment_type_2021_promo_before_2021]

    # Drop uninformative location_code
    df_cleaned_data_errors.drop(columns=['location_code'], inplace=True)

    # Customers with 0 flights but distance_km > 0
    mask_zero_flights_but_distance = (df_cleaned_data_errors['total_flights'] == 0) & (df_cleaned_data_errors['total_distance_km'] > 0)
    print(f"Number of customers with 0 flights but total_distance_km > 0: {mask_zero_flights_but_distance.sum()} (of {len(df_cleaned_data_errors)})")
    df_cleaned_data_errors = df_cleaned_data_errors[~mask_zero_flights_but_distance]

    # Customers with unrealistic average_distance_km_per_flight (less than 50km or more than 16.000km per flight)
    mask_unrealistic_avg_distance = (df_cleaned_data_errors['avg_distance_per_flight'] < 50) | (df_cleaned_data_errors['avg_distance_per_flight'] > 16000)
    print(f"Number of customers with unrealistic avg_distance_per_flight: {mask_unrealistic_avg_distance.sum()} (of {len(df_cleaned_data_errors)})")
    df_cleaned_data_errors = df_cleaned_data_errors[~mask_unrealistic_avg_distance]

    # Customers with points_redeemed > points_accumulated
    mask_points_redeemed_gt_accumulated = df_cleaned_data_errors['total_points_redeemed'] > df_cleaned_data_errors['total_points_acc']
    print(f"Number of customers with total_points_redeemed > total_points_accumulated: {mask_points_redeemed_gt_accumulated.sum()} (of {len(df_cleaned_data_errors)})")
    df_cleaned_data_errors = df_cleaned_data_errors[~mask_points_redeemed_gt_accumulated]

    # Customers with first_points_redeemed_date <= first_flight_date
    # (NaT values are allowed and NOT considered errors)
    mask_points_date_invalid = (
    df_cleaned_data_errors["first_points_redeemed_date"].notna() &
    #df_cleaned_data_errors["first_flight_date_untreated"].notna() &
    (
        df_cleaned_data_errors["first_points_redeemed_date"] <
        df_cleaned_data_errors["first_flight_date"]
    )
    )

    print(
    "Number of customers with "
    "first_flight_date > first_points_redeemed_date : "
    f"{mask_points_date_invalid.sum()} (of {len(df_cleaned_data_errors)})"
    )

    # Customers with income = 0
    print(f"Number of customers with income = 0 imputed with median: {(df_cleaned_data_errors['income'] == 0).sum()} (of {len(df_cleaned_data_errors)})")
    df_cleaned_data_errors['income'].loc[df_cleaned_data_errors['income'] == 0] = df_cleaned_data_errors['income'].median()

    print("_"*100)
    print("")
    print(f"Shape of dataset after data cleaning: {df_cleaned_data_errors.shape}")
    return df_cleaned_data_errors

def boxplot_by_category(df, cat, num):
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.boxplot(
                data=df,
                x=cat,
                y=num,
                ax=ax
        )
        ax.set_title(f"{num} by {cat}")
        ax.tick_params(axis="x", rotation=90)
        plt.tight_layout()
        plt.show()

def analyze_problematic_income_feature(df_cf_unique):        
    # Evidence for problematic Income feature
    display(df_cf_unique['income'].describe())
    plot_hist_and_box(df_cf_unique, ['income'])
    print(f"{(df_cf_unique['income'] == 0).sum()} ({((df_cf_unique['income'] == 0).mean()*100):.2f}%) customers have income == 0")
    
    ### Education
    print("\nIncome statistics by education level:")
    boxplot_by_category(df_cf_unique, 'education', 'income')

    display(df_cf_unique.groupby('education')['income'].describe())
    print("==> Highest education 'Bachelor' earns most money, 'High School or Below', 'Master' and 'Doctor' roughly the same (all mins > 0) while 'College' reported to earn nothing.")

    print("Distribution for customers with income == 0:\n")
    print("Education")
    print(df_cf_unique[df_cf_unique['income'] == 0]['education'].value_counts(), "\n")
    print("==> All customers with 0 income are college grads and all college grads report 0 income. This indicates a data error for college grads where income wasnt recorded properly.")

    ### Marital Status
    print("\nMarital Status")
    print(df_cf_unique['marital_status'].value_counts())
    print(df_cf_unique[df_cf_unique['income'] == 0]['marital_status'].value_counts())

    # print("_"*100)
    # print("\nFlight Behavior stats for customers with income == 0 compared to others:\n")
    # display(df_cf_unique[df_cf_unique['income'] == 0]['avg_flights_per_month_since_first_flight'].describe())
    # display(df_cf_unique[df_cf_unique['income'] != 0]['avg_flights_per_month_since_first_flight'].describe())
    # plot_hist_and_box(df_cf_unique[df_cf_unique['income'] == 0], ['avg_flights_per_month_since_first_flight'])
    # plot_hist_and_box(df_cf_unique[df_cf_unique['income'] != 0], ['avg_flights_per_month_since_first_flight'])
    # print("==> Customers with income == 0 fly as frequently on average as the others -> Strongly contradicts characteristics (no income but frequently flying)\n")

    print("_"*100)
    print("\nCompanion ratio stats for customers with income == 0 compared to others:\n")
    display(df_cf_unique[df_cf_unique['income'] == 0]['ratio_comp_per_flight'].describe())
    display(df_cf_unique[df_cf_unique['income'] != 0]['ratio_comp_per_flight'].describe())
    plot_hist_and_box(df_cf_unique[df_cf_unique['income'] == 0], ['ratio_comp_per_flight'])
    plot_hist_and_box(df_cf_unique[df_cf_unique['income'] != 0], ['ratio_comp_per_flight'])
    print("==> Customers with income == 0 have a similar companion ratio on average as the others -> No indication of i.e. children with parents buying their tickets\n")


### Function to plot a histogram and boxplot side by side for each numeric feature
def plot_hist_and_box(df, features, bins=30):
    """Plot histogram + boxplot side by side for each numeric feature with KDE (continuous only)."""
    sns.set_theme(style="white")
    
    for feat in features:

        # ---------------------------
        # Skip boolean / binary
        # ---------------------------
        if pd.api.types.is_bool_dtype(df[feat]):
            continue

        vals = df[feat].replace([np.inf, -np.inf], np.nan).dropna()
        if len(vals) == 0:
            continue

        # Skip binary disguised as numeric (0/1 flags)
        if vals.nunique() <= 2:
            continue

        fig, axes = plt.subplots(
            1, 2, figsize=(10, 4),
            gridspec_kw={'width_ratios':[3, 1]}
        )
        
        # Histogram
        axes[0].hist(
            vals,
            bins=bins,
            density=True,
            alpha=0.6,
            edgecolor="black"
        )
        sns.kdeplot(vals, ax=axes[0], lw=2)
        axes[0].set_title(f"Histogram of {feat}")
        axes[0].set_ylabel("Density")
        axes[0].set_xlabel(feat)

        # Boxplot
        sns.boxplot(y=vals, ax=axes[1])
        axes[1].set_title(f"Boxplot of {feat}")
        axes[1].set_ylabel("")
        
        plt.tight_layout()
        plt.show()



def remove_features(df):
    columns_to_remove = ["median_points_acc_per_month", "std_points_acc_per_month", "avg_points_acc_per_flight"] # 1:1 correlation with respective x_distance_km features # "total_points_acc" needed to create feature unredeemed_points
    columns_to_remove.extend(["std_dollar_redeemed_per_month", "total_dollar_redeemed"]) # 1:1 correlation with respective x_points_redeemed features.
    columns_to_remove.extend(['enrollment_date', 'first_name', 'last_name', 'customer_name']) # Irrelevant for clustering
    columns_to_remove.extend(["cancellation_date"]) # Remove redundant cancellation_date column because the information is already encoded in cancelled_since_days
    columns_to_remove.extend(['prov_or_state', 'postal_code']) # Drop these to avoid redundancy because we are using encoded "city" feature
    #columns_to_remove.extend(['lifetime_value', 'lifetime_value_per_flight']) # Problematic feature that does not correlate with anything else
    #columns_to_remove.extend(['ratio_points_redeemed']) # Problematic feature because values are distorted by people that accumulated points before the available timeframe and redeemed them now (ratio > 1)
    df = df.drop(columns=columns_to_remove)
    return df


# Separate the inactive customers to prevent the "Zero-Inflated" Trap in clustering
def separate_zeros(df_cleaned_data_errors):
    print(f"Customers with zero total_flights: {len(df_cleaned_data_errors[df_cleaned_data_errors['total_flights'] == 0])}, ")

    df_inactive = df_cleaned_data_errors[(df_cleaned_data_errors["total_flights"] == 0)].copy()
    print(f"Amount of inactive customers (zero total_flights): {len(df_inactive)}")

    df_active_customers = df_cleaned_data_errors[~df_cleaned_data_errors.index.isin(df_inactive.index)].copy()
    print(f"Amount of active customers: {len(df_active_customers)}")
    return df_inactive, df_active_customers


##################################################################################
################# Used in Section 1.2 Fix Missing values #################
##################################################################################

### Identify null values
def identify_nans_in_df(df):
    null_counts = df.isna().sum()
    nulls_sorted_values = null_counts[null_counts > 0].sort_values(ascending=False)
    print(nulls_sorted_values)


###################################################################################
################# Used in Section 1.3 Feature Engineering #################
###################################################################################
def _analyze_engineered_features(df, feature):
    print(f"Engineered feature: {feature}")
    print(df[feature].describe())
    plot_hist_and_box(df, [feature])
 
 
def feature_engineering(df_fe):
    engineered_features = []

    # Flawed features from EDA:
    # - lifetime_value_per_flight (lifetime value accumulated before timeframe)
    # - all stds and median if not considering the first flight date
 
    # total_revenue_proxy
    df_fe['total_revenue_proxy'] = df_fe['total_flights'] * df_fe['avg_distance_per_flight'] \
                        * (1 + (df_fe['total_flights_w_comp']/df_fe['total_flights'])) \
                        * (1 + (df_fe['ratio_peak_flights'] * 0.3))
    engineered_features.append('total_revenue_proxy')
    _analyze_engineered_features(df_fe, 'total_revenue_proxy')
 
    # revenue_per_flight
    df_fe['revenue_per_flight'] = df_fe['total_revenue_proxy'] / df_fe['total_flights']
    engineered_features.append('revenue_per_flight')
    _analyze_engineered_features(df_fe, 'revenue_per_flight')
 
    # months_since_first_flight
    end_date = pd.Timestamp("2021-12-01")
    df_fe["months_since_first_flight"] = (
        (end_date.year - df_fe["first_flight_date"].dt.year) * 12
        + (end_date.month - df_fe["first_flight_date"].dt.month)
    )+1
    engineered_features.append("months_since_first_flight")
    _analyze_engineered_features(df_fe, "months_since_first_flight")
 
    # unredeemed_points
    df_fe['unredeemed_points'] = df_fe['total_points_acc'] - df_fe['total_points_redeemed']
    engineered_features.append('unredeemed_points')
    _analyze_engineered_features(df_fe, 'unredeemed_points')
 
    # member_daily_value
    df_fe['member_daily_value'] = (df_fe['total_revenue_proxy'] / df_fe["months_since_first_flight"]).replace([np.inf, -np.inf], np.nan).fillna(0)
    engineered_features.append('member_daily_value')
    _analyze_engineered_features(df_fe, 'member_daily_value')
 
    # total_points_redeemed_flag
    df_fe['total_points_redeemed_flag'] = np.where(df_fe['total_points_redeemed'] > 0, 1, 0)
    engineered_features.append('total_points_redeemed_flag')
    _analyze_engineered_features(df_fe, 'total_points_redeemed_flag')
 
    # avg_flights_per_month_since_first_flight
    df_fe["avg_flights_per_month_since_first_flight"] = df_fe["total_flights"] / df_fe["months_since_first_flight"]
    engineered_features.append("avg_flights_per_month_since_first_flight")
    _analyze_engineered_features(df_fe, "avg_flights_per_month_since_first_flight")
 
    # ratio_active_months_since_first_flight
    df_fe['ratio_active_months_since_first_flight'] = df_fe['active_months'] / df_fe['months_since_first_flight']
    engineered_features.append('ratio_active_months_since_first_flight')
    _analyze_engineered_features(df_fe, 'ratio_active_months_since_first_flight')
    
    return df_fe, engineered_features
 


###################################################################################
################# Used in Section 1.4 Discretization and Encoding #################
###################################################################################

def discretize_income(income):
    if income <= 25000:
        return 0
    elif income <= 45000:
        return 1
    elif income <= 60000:
        return 2
    elif income <= 80000:
        return 3
    else:
        return 4


def get_categorical_columns(df, non_relevant_cols=[]):
    """
    Identify categorical (object/string) columns to encode,
    excluding specified irrelevant columns such as names.
    
    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe.
    non_relevant_cols : list of str or None
        Columns to exclude from encoding (names, raw dates, identifiers).
    
    Returns
    -------
    list : categorical columns ready for encoding.
    """
    
    all_cat_cols = df.select_dtypes(include=['object']).columns
    relevant_cat_cols = all_cat_cols.difference(non_relevant_cols)
    print("Categorical columns to encode:", list(relevant_cat_cols))
    
    return list(relevant_cat_cols)


def apply_location_encoding(df, location_categoricals):
    # Order by size based on Wikipedia entries for each city: <100k, 100k-300k, 300k-1M, >1M
    city_size_mapping = {
        'Edmonton': 4,      # 1,151,635	
        'Toronto': 4,       # 2,794,356
        'Dawson Creek': 1,  # 12,978
        'Vancouver': 3,     # 662,248
        'Regina': 2,        # 226,404
        'Montreal': 4,      # 1,762,949
        'Sudbury': 2,       # 166,004
        'Winnipeg': 3,      # 749,607
        'Quebec City': 3,   # 542,298
        'Peace River': 1,   # 6,462
        "St. John's": 2,    # 110,525
        'Tremblant': 1,     # 9,494
        'Ottawa': 4,        # 1,017,449
        'Trenton': 2,       # 82,908
        'Thunder Bay': 2,   # 107,909
        'West Vancouver': 1, # 44,122
        'Fredericton': 1,   # 58,220
        'London': 3,        # 383,822
        'Halifax': 3,       # 403,131
        'Moncton': 2,       # 85,198
        'Banff': 1,         # 8,305
        'Kingston': 2,      # 136,685
        'Whistler': 1,      # 11,854
        'Charlottetown': 2, # 36,094
        'Hull': 2,          # 79,462
        'Victoria': 2,      # 85,792
        'Calgary': 4,       # 1,305,550	
        'Kelowna': 2,       # 142,146
        'Whitehorse': 1     # 25,085
    }
    for col in location_categoricals:
        if col == 'city':
            print(f"Unique City values before encoding {df['city'].unique()}")
            df[col] = df[col].map(city_size_mapping)
            print(f"Unique City values after encoding {df['city'].unique()}")
        else:
            raise ValueError(f"No mapping defined for column '{col}'")

    return df


def apply_ordinal_encoding(df, ranked_categoricals):
    education_mapping = {
        'High School or Below': 0,
        'College': 1,
        'Bachelor': 2,
        'Master': 3,
        'Doctor': 4
    }

    for col in ranked_categoricals:
        if col == 'education':
            print(f"Unique Education values before encoding {df['education'].unique()}")
            df[col] = df[col].map(education_mapping)
            print(f"Unique Education values after encoding {df['education'].unique()}")
        else:
            raise ValueError(f"No mapping defined for column '{col}'")
        
    return df


def apply_one_hot_encoding(df, categorical_cols):
    """
    Apply one-hot encoding to selected categorical columns.
    
    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe.
    categorical_cols : list
        List of categorical columns to encode.
    
    Returns
    -------
    df_out : pandas.DataFrame
        DataFrame with OHE applied.
    """
    for col in categorical_cols:
        print(f"Unique values before OHE for column '{col}': {df[col].unique()}")

    df_out = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    ohe_features = []

    # Rename columns to have 'oh_' prefix for readability
    for col in categorical_cols:
        old_cols = [c for c in df_out.columns if c.startswith(f"{col}_")]
        new_cols = {old: f"oh_{old}" for old in old_cols}
        df_out = df_out.rename(columns=new_cols)
        print(f"New columns after OHE for '{col}': {list(new_cols.values())}")
        ohe_features.extend(new_cols.values())

    return df_out, ohe_features


###################################################################################
################# Used in Section 1.5 Feature Selection #################
###################################################################################

def apply_variance_thresholding(df_feature_relevancy, threshold=0.05):
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(df_feature_relevancy)

    # Show features that were filtered out (variance below threshold)
    selected_columns = df_feature_relevancy.columns[selector.get_support()]
    filtered_out = df_feature_relevancy.columns.difference(selected_columns)
    print(f"\nFiltered out {len(filtered_out)} features with variance < {threshold}:")
    print(list(filtered_out))
    df_feature_relevancy = df_feature_relevancy[selected_columns]
    return df_feature_relevancy


def identify_isolated_features(df, numeric_cols, threshold):
    # Compute Spearman correlation
    corr_matrix = df[numeric_cols].corr(method="spearman")

    # For each feature, check if it has any correlation above 0.1 (excluding self-correlation)
    threshold = 0.2
    isolated_features = []

    for col in corr_matrix.columns:
        # Get correlations for this column, excluding self-correlation
        col_corrs = corr_matrix[col].drop(col)
        
        # Check if all correlations are below threshold
        if (np.abs(col_corrs) < threshold).all():
            isolated_features.append(col)
            print(f"{col}: max correlation = {np.abs(col_corrs).max():.4f}")

    if isolated_features:
        print(f"\nFeatures with no correlation above {threshold}:")
        print(isolated_features)
    else:
        print(f"\nNo features found with all correlations below {threshold}")


def plot_corr_heatmap(df, cols, threshold=0.5, method="spearman", title="Correlation Heatmap"):
    corr_matrix = df[cols].corr(method=method)
    corr_matrix = corr_matrix.round(2)

    # Create a mask for the upper triangle
    mask_upper = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1) # To exclude the diagonal, remove , k=1

    # Only annotate correlations with an absolute value >= threshold and fill the rest with empty strings
    mask_annot = np.absolute(corr_matrix.values) >= threshold
    annot = np.where(mask_annot, corr_matrix.values, np.full(corr_matrix.shape,"")) 

    # Plot heatmap of the correlation matrix
    plt.figure(figsize=(12, 8))
    sns.heatmap(data=corr_matrix, 
                mask=mask_upper,  # Hide upper triangle
                annot=annot,
                fmt='s', # The annotation matrix now has strings, so we need to explicitly say this
                vmin=-1, vmax=1, 
                center=0, # Center the colormap at zero
                square=True, # Make each cell square-shaped
                linewidths=.5, # Add lines between cells
                cmap='PiYG' # Diverging color map
                )
    plt.title(method + " " + title)
    plt.show()


# Print correlations for the identified redundant features
def identify_redundant_features(df, cols, threshold):
    corr_matrix = df[cols].corr(method='spearman').abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    redundant_features = [col for col in upper_tri.columns if any(upper_tri[col] > threshold)]

    for feature in redundant_features:
        # Find features it's correlated with
        corr_features = upper_tri[feature][upper_tri[feature] > threshold].sort_values(ascending=False)
        if len(corr_features) > 0:
            print(f"\n- {feature} is highly correlated with:")
            for corr_feature, corr_value in corr_features.items():
                print(f"   - {corr_feature}: {corr_value:.4f}")

    return df


def drop_features(df, numeric_cols, features):
    df = df.drop(columns=features)
    numeric_cols = numeric_cols.drop(features)
    print(f"=> Dropped features: {features}")
    return df, numeric_cols


##################################################################################
################# Used in Section 1.6 Detect and Handle Outliers #################
##################################################################################

def detect_multidimensional_outliers(X,
                                     contamination=0.05,   # Expect ~5% outliers
                                     n_estimators=400,
                                     random_state=8):
    """
    Isolation Forest: tree-based anomaly detector that identifies points
    which are easy to isolate in feature space.

    Good Resorce for understanding Isolation Forest: https://www.youtube.com/watch?v=kN--TRv1UDY

    contamination → expected proportion of outliers (domain knowledge)
    """

    iso = IsolationForest(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
        bootstrap=False
    )

    labels = iso.fit_predict(X)  # 1 = normal, -1 = outlier
    return labels, iso


def remove_outliers_with_iqr(df, numeric_columns, factor=1.5):
    # Start with a mask that marks every row as "keep"
    final_mask = [True] * len(df)

    # Loop through each numeric column independently
    for column in numeric_columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - factor * iqr
        upper = q3 + factor * iqr

        # Mask for this one column (True = keep)
        col_mask = (df[column] >= lower) & (df[column] <= upper)

        # Combine with the final mask
        final_mask = [fm and cm for fm, cm in zip(final_mask, col_mask)] # same as final_mask & col_mask but final_mask & col_mask will be deprecated in future versions

    # Apply the mask ONCE at the end
    return df[final_mask]


def plot_box_comparison(df_old, df_handled, features, transformed = False):    
    sns.set_style('whitegrid')
 
    fig = plt.figure(figsize=(20, 4*ceil(len(features)/4)))
    subfigs = fig.subfigures(
        ceil(len(features)/4),
        4,
        wspace=.03, hspace=.03)
 
    for sfig, feat in zip(subfigs.flatten(), features):
        axes = sfig.subplots(2, 1, sharex=True)
        
        sns.boxplot(x=df_old[feat], ax=axes[0]) # Before outlier handling
        axes[0].set_ylabel('Original')
        axes[0].set_title(feat, fontsize='large')
        
        
        sns.boxplot(x=df_handled[feat], ax=axes[1]) # After outlier handling
        axes[1].set_ylabel('Outliers\nRemoved' if not transformed else 'Transformed')
        axes[1].set_xlabel('')
 
        # Subfigure Aesthetics
        sfig.set_facecolor("#F9F9F9")
        sfig.subplots_adjust(left=.2, right=.95, bottom=.1,)


##################################################################################
################# Used in Section 1.8 Transformation #################
##################################################################################

### This function identifies skewed columns
def identify_skewed_columns(df, numeric_columns,
                            skew_thr=1.0,      # Skewness > 1 = highly skewed (Bulmer (1979) – Principles of Statistics)
                            zero_thr=0.20,     # >20% zeros → possible zero-inflation (Minami et al. (2007) - Zero-inflated models 10–20% zeros are enough to invalidate normal assumptions.
                                               # it is a rater low threshold thats why it is combinated with the moderate skewness condition
                            kurt_thr=3.0):     # Kurtosis > 3 = heavy tails, Westfall (2014) – Kurtosis as Peakedness - Excess kurtosis > 3 indicates extreme tail behavior

    """
    Identify numeric columns that show strong skewness, zero-inflation,
    or heavy-tailed distributions. These often distort distance-based
    anomaly detection and benefit from special handling like transformation.

    Returns a sorted list of columns that should be handled before distance-based clustering.
    """

    num_df = df[numeric_columns]
    
    skew_vals = num_df.skew()        # 3rd moment (asymmetry)
    kurt_vals = num_df.kurt()        # 4th moment (tail heaviness)
    zero_frac = (num_df == 0).sum() / len(num_df)

    skewed_cols = []

    for col in numeric_columns:
        
        # Rule 1: Highly skewed values (long right tail)
        if skew_vals[col] > skew_thr:
            skewed_cols.append(col)
            print(f"Column '{col}' marked as skewed (skewness={skew_vals[col]:.2f})")

        # Rule 2: Zero inflation + moderate skew (many zeros & long tail)
        elif zero_frac[col] > zero_thr and skew_vals[col] > 0.5:
            skewed_cols.append(col)
            print(f"Column '{col}' marked as zero-inflated (zero fraction={zero_frac[col]:.2f}, skewness={skew_vals[col]:.2f})")

        # Rule 3: Heavy tails (more extreme values than normal dist)
        elif kurt_vals[col] > kurt_thr:
            skewed_cols.append(col)
            print(f"Column '{col}' marked as heavy-tailed (kurtosis={kurt_vals[col]:.2f})")

    return sorted(skewed_cols)



def apply_log1p(
    df: pd.DataFrame,
    columns: list,
    exclude_features: list = None,
    verbose: bool = False,
):
    """
    Apply log(1 + x) transformation to selected numeric columns,
    excluding features that have already been treated.

    Safeguards:
    - skips _flag and _log columns
    - skips boolean / binary features
    - skips non-numeric columns
    - supports explicit exclude list

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame.
    columns : list
        Candidate numeric columns to apply log1p to.
    exclude_features : list, optional
        Explicit list of columns to exclude from transformation.
    verbose : bool, default=True
        Whether to print applied transformations.

    Returns
    -------
    df_transformed : pandas.DataFrame
        DataFrame with log1p applied where appropriate.
    applied_columns : list
        Columns that were actually transformed.
    """

    if exclude_features is None:
        exclude_features = []

    df_transformed = df.copy()
    applied_columns = []

    for col in columns:

        # Hard exclusions
        if col not in df_transformed.columns:
            continue

        if col in exclude_features:
            continue

        if col.endswith("_flag") or col.endswith("_log"):
            continue

        # Skip non-numeric
        if not pd.api.types.is_numeric_dtype(df_transformed[col]):
            continue

        # Skip boolean / binary
        if pd.api.types.is_bool_dtype(df_transformed[col]):
            continue

        unique_vals = df_transformed[col].dropna().unique()
        if len(unique_vals) <= 2:
            continue

        # Apply log1p
        df_transformed[col] = np.log1p(df_transformed[col])
        applied_columns.append(col)

        if verbose:
            print(f"[log1p] applied to '{col}'")

    return df_transformed, applied_columns




###################################################################################
####################### Used in Section 1.9 Feature Scaling #######################
###################################################################################

def scale_numeric(df, numeric_columns, scaler=None):
    """
    Generic scaling function for numeric features using RobustScaler.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe containing numeric features.
    numeric_columns : list
        List of numeric column names to scale.
    scaler : sklearn scaler object or None, default=None
        - If None: fit a new RobustScaler and apply it.
        - If provided: apply the existing scaler (transform only),
          ensuring consistent scaling across splits.

    Returns
    -------
    X_scaled : numpy.ndarray
        Scaled numeric feature matrix.
    scaler : RobustScaler
        The fitted RobustScaler instance (for reuse elsewhere).
    """

    # Create a new scaler if none is provided
    if scaler is None:
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(df[numeric_columns])
    else:
        # Use the provided scaler (transform only)
        X_scaled = scaler.transform(df[numeric_columns])

    return X_scaled, scaler


def scale_features(df, numeric_columns, method="standard"):
    """
    Scale numeric features using a chosen method.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe containing numeric features only.
    method : str, optional
        Scaling method: "standard", "minmax", "robust".
        Default is "standard".

    Returns
    -------
    X_scaled : numpy.ndarray (Scaled (or original) numpy array). Returned because the scaled data will be used from here onwards (e.g., for PCA/clustering)
    scaler : fitted scaler object (or None if method="none"). Returned because it's needed later to scale new data or inverse-transform values
    """

    method = method.lower()

    if method == "standard":
        scaler = StandardScaler()

    elif method == "minmax":
        scaler = MinMaxScaler()

    elif method == "robust":
        scaler = RobustScaler()

    else:
        raise ValueError("Unknown scaling method. Choose: standard, minmax, robust, none.")

    X_scaled = scaler.fit_transform(df[numeric_columns]) # fit_transform() first learns the scaling parameters from the data (fit) and then applies the transformation to the same data (transform)
    df[numeric_columns] = X_scaled # Insert scaled matrix back into dataframe
    return df, scaler


###################################################################################
################ Functions for PCA used before Clustering #######################
###################################################################################
def run_full_pca(df):
    """
    Run PCA on all components to inspect explained variance.
    
    Returns
    -------
    {
        "pca": PCA object,
        "X_pca": transformed matrix,
        "explained_variance": array,
        "cumulative_variance": array
    }
    """
    pca = PCA()
    X_pca = pca.fit_transform(df)

    explained = pca.explained_variance_ratio_
    cumulative = explained.cumsum()

    return {
        "pca": pca,
        "X_pca": X_pca,
        "explained_variance": explained,
        "cumulative_variance": cumulative
    }


def choose_n_components(cumulative_variance, threshold=0.95):
    """
    Determine number of components needed to reach the given variance threshold.
    Default = 95%.
    """
    n_components = (cumulative_variance < threshold).sum() + 1
    return n_components


def run_final_pca(df, n_components):
    """
    Fit PCA with n_components and return:
    - PCA model
    - PCA-transformed dataframe
    """

    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(df)

    df_pca = pd.DataFrame(
        X_pca, 
        columns=[f"PC{i+1}" for i in range(n_components)],
        index=df.index
    )

    return pca, df_pca


def get_pca_loadings(pca, feature_names, top_n=10):
    """
    Returns PCA loadings and prints top variables for each component.
    """
    loadings = pd.DataFrame(
        pca.components_.T,
        index=feature_names,
        columns=[f"PC{i+1}" for i in range(pca.n_components_)]
    )

    for pc in loadings.columns:
        print(f"\n=== Top variables for {pc} ===")
        print(
            loadings[pc]
            .abs()
            .sort_values(ascending=False)
            .head(top_n)
        )

    return loadings


def label_pca_components(df_pca, label_map):
    """
    Rename PCA component columns (PC1, PC2, ...) using a provided label map.

    Parameters
    ----------
    df_pca : pandas.DataFrame
        DataFrame returned by PCA with columns PC1, PC2, ...
    label_map : dict
        Mapping from default PCA names ("PC1", "PC2", ...) to custom labels.

    Returns
    -------
    df_labeled : pandas.DataFrame
        PCA DataFrame with renamed columns.
    """

    # Ensure columns are named PC1, PC2, PC3, ...
    df_out = df_pca.copy()
    df_out.columns = [f"PC{i+1}" for i in range(df_out.shape[1])]

    # Print warning if not enough labels
    missing_labels = [
        col for col in df_out.columns if col not in label_map
    ]
    if missing_labels:
        print("⚠️  Warning: No labels provided for:", missing_labels)

    # Print warning if labels provided but not used
    unused_labels = [
        lbl for lbl in label_map if lbl not in df_out.columns
    ]
    if unused_labels:
        print("⚠️  Warning: These labels are unused (PCs not present):", unused_labels)

    # Rename columns using provided map
    df_out = df_out.rename(columns=label_map)

    return df_out


###################################################################################
################ Check whether the following functions are still used #######################
###################################################################################

def clean_dataset(df, labels, label_col="iso_outlier"):
    """
    Attach outlier labels to DF and filter out only the anomalies.
    """
    df_out = df.copy()
    df_out[label_col] = labels
    df_clean = df_out[df_out[label_col] == 1].copy()
    return df_clean

###################################################################################
############################### DBSCAN Outlier Removal ############################
###################################################################################

def run_dbscan_outlier_detection(
    df,
    feature_cols,
    eps,
    min_samples,                    # min_samples ≈ 2 × number_of_features (Ester et al. (1996) – DBSCAN minsamples should be significantly larger than dimensionality


):
    X = df[feature_cols].values

    dbs = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric="euclidean",
    )

    labels = dbs.fit_predict(X)

    is_outlier = labels == -1

    return is_outlier, labels


def plot_k_distance(df, features, min_samples):
    """
    Plots the k-distance curve used to estimate eps for DBSCAN.
    """

    X = df[features].values

    nn = NearestNeighbors(n_neighbors=min_samples)
    nn.fit(X)

    distances, _ = nn.kneighbors(X)
    k_distances = np.sort(distances[:, min_samples - 1])

    plt.figure(figsize=(6, 4))
    plt.plot(k_distances)
    plt.xlabel("Points (sorted)")
    plt.ylabel(f"{min_samples}-NN distance")
    plt.title("DBSCAN k-distance plot")
    plt.grid(True)
    plt.show()

    return k_distances


def cap_outliers_zscore(
    df: pd.DataFrame,
    columns: list,
    z_thresh: float = 3.0,   # ±3σ rule is known as the “empirical rule”
    exclude_features: list = None,
    verbose: bool = True,
):
    """
    Cap univariate outliers using z-score bounds (mean ± z_thresh * std).
 
    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame.
    columns : list
        Candidate numeric columns to cap.
    z_thresh : float, default=3.0
        Z-score threshold (e.g. 3 = ±3 std).
    exclude_features : list, optional
        Columns to exclude from capping.
    verbose : bool, default=True
 
    Returns
    -------
    df_capped : pandas.DataFrame
        DataFrame with capped values.
    """
 
    if exclude_features is None:
        exclude_features = []
 
    df_capped = df.copy()
    uncapped_columns = []
    skipped_cols = []
 
    for col in columns:
 
        # Safeguards
        if col not in df_capped.columns:
            print(f"Warning: Column '{col}' not found in DataFrame. Skipping.")
            skipped_cols.append(col)
            continue
 
        if col in exclude_features:
            print(f"Skipping excluded column '{col}' for z-score capping.")
            skipped_cols.append(col)
            continue
 
        if col.endswith("_flag"):
            print(f"Skipping _flag column '{col}' for z-score capping.")
            skipped_cols.append(col)
            continue
 
        if not pd.api.types.is_numeric_dtype(df_capped[col]):
            print(f"Skipping non-numeric column '{col}' for z-score capping.")
            skipped_cols.append(col)
            continue
 
        if pd.api.types.is_bool_dtype(df_capped[col]):
            print(f"Skipping boolean/binary column '{col}' for z-score capping.")
            skipped_cols.append(col)
            continue
 
        values = df_capped[col]
 
        # skip near-constant features
        if values.std() == 0:
            print(f"Skipping near-constant column '{col}' for z-score capping.")
            skipped_cols.append(col)
            continue
        
        if values.nunique() < 10:
            print(f"Skipping column '{col}' with insufficient data for z-score capping {values.nunique()}.")
            skipped_cols.append(col)
            continue
 
        # Z-score bound
        mean = values.mean()
        std = values.std()
 
        lower = mean - z_thresh * std
        upper = mean + z_thresh * std
 
        # Apply capping
        df_capped[col] = df_capped[col].clip(lower, upper)
 
        if verbose:
            print(
                f"[z-cap] {col}: "
                f"\n   mean={mean:.3f}, std={std:.3f}, "
                f"\n   bounds=({lower:.3f}, {upper:.3f}), "
                f"\n   min-max before=({values.min():.3f}, {values.max():.3f}) "
                f"\n   Customers capped above upper: {(values > upper).sum()} ({((values > upper).sum())/len(values)*100:.2f}% of total)"
                f"\n   Customers capped below lower: {(values < lower).sum()} ({((values < lower).sum())/len(values)*100:.2f}% of total)"
            )
            if ((values > upper).sum() + (values < lower).sum()) / len(values) * 100 > 3:
                print("   !!!!!!! Warning: More than 3% customers were capped.")
        if lower < values.min() and upper > values.max():
            uncapped_columns.append(col)
 
    return df_capped, uncapped_columns, skipped_cols
 

#####################################################
############ Correlation Matrix Function ############
#####################################################

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency
import warnings
warnings.filterwarnings('ignore')


def mixed_correlation_matrix(df, figsize=(25, 25), cmap='RdBu_r', annot_size=8, show_formulas=False):
    """
    Create a comprehensive correlation matrix that automatically handles:
    - Numeric vs Numeric: Pearson correlation
    - Categorical vs Numeric: Correlation Ratio (Eta)
    - Categorical vs Categorical: Cramér's V
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    figsize : tuple
        Figure size (width, height)
    cmap : str
        Colormap for heatmap
    annot_size : int
        Font size for annotations
    show_formulas : bool, default=False
        If True, displays detailed formulas and descriptions in legend
        If False, displays only method names and ranges
    
    Returns:
    --------
    dict: {
        'correlation_matrix': pd.DataFrame,
        'method_matrix': pd.DataFrame,
        'fig': matplotlib figure
    }
    """
    
    # Identify column types
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    all_cols = numeric_cols + categorical_cols
    n_cols = len(all_cols)
    
    print(f"\n{'='*80}")
    print(f"MIXED CORRELATION MATRIX")
    print(f"{'='*80}")
    print(f"Numeric columns ({len(numeric_cols)}): {numeric_cols}")
    print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")
    print(f"{'='*80}\n")
    
    # Initialize matrices
    corr_matrix = np.zeros((n_cols, n_cols))
    method_matrix = np.empty((n_cols, n_cols), dtype=object)
    
    # Calculate correlations
    for i, col1 in enumerate(all_cols):
        for j, col2 in enumerate(all_cols):
            
            if i == j:
                # Diagonal: perfect correlation with itself
                corr_matrix[i, j] = 1.0
                method_matrix[i, j] = 'Self'
            
            elif i > j:
                # Use symmetric property (already calculated)
                corr_matrix[i, j] = corr_matrix[j, i]
                method_matrix[i, j] = method_matrix[j, i]
            
            else:
                # Calculate correlation based on types
                col1_numeric = col1 in numeric_cols
                col2_numeric = col2 in numeric_cols
                
                try:
                    if col1_numeric and col2_numeric:
                        # Numeric vs Numeric: Pearson
                        corr, method = pearson_correlation(df[col1], df[col2])
                    
                    elif not col1_numeric and not col2_numeric:
                        # Categorical vs Categorical: Cramér's V
                        corr, method = cramers_v(df[col1], df[col2])
                    
                    else:
                        # Categorical vs Numeric: Correlation Ratio (Eta)
                        if col1_numeric:
                            corr, method = correlation_ratio(df[col2], df[col1])
                        else:
                            corr, method = correlation_ratio(df[col1], df[col2])
                    
                    corr_matrix[i, j] = corr
                    method_matrix[i, j] = method
                
                except Exception as e:
                    print(f"⚠️  Error calculating correlation for {col1} vs {col2}: {str(e)}")
                    corr_matrix[i, j] = 0.0
                    method_matrix[i, j] = 'Error'
    
    # Create DataFrames
    corr_df = pd.DataFrame(corr_matrix, index=all_cols, columns=all_cols)
    method_df = pd.DataFrame(method_matrix, index=all_cols, columns=all_cols)
    
    # Create visualization
    fig = create_correlation_heatmap(corr_df, method_df, figsize, cmap, annot_size, show_formulas)
    
    return {
        'correlation_matrix': corr_df,
        'method_matrix': method_df,
        'fig': fig
    }


def pearson_correlation(x, y):
    """Calculate Pearson correlation between two numeric variables."""
    # Remove NaN values
    mask = ~(pd.isna(x) | pd.isna(y))
    x_clean = x[mask]
    y_clean = y[mask]
    
    if len(x_clean) < 2:
        return 0.0, 'Pearson'
    
    corr, _ = stats.pearsonr(x_clean, y_clean)
    return corr, 'Pearson'


def correlation_ratio(categorical, numeric):
    """
    Calculate Correlation Ratio (Eta) between categorical and numeric variables.
    Eta-squared measures the proportion of variance in numeric variable explained by categorical.
    
    Returns value between 0 and 1 (we take sqrt to get Eta, not Eta-squared).
    """
    # Remove NaN values
    mask = ~(pd.isna(categorical) | pd.isna(numeric))
    categorical_clean = categorical[mask]
    numeric_clean = numeric[mask]
    
    if len(categorical_clean) < 2:
        return 0.0, 'Eta'
    
    # Group numeric values by categories
    categories = categorical_clean.unique()
    
    if len(categories) < 2:
        return 0.0, 'Eta'
    
    # Calculate overall mean
    overall_mean = numeric_clean.mean()
    
    # Calculate between-group variance (SSB)
    ssb = 0
    for cat in categories:
        cat_values = numeric_clean[categorical_clean == cat]
        cat_mean = cat_values.mean()
        cat_count = len(cat_values)
        ssb += cat_count * (cat_mean - overall_mean) ** 2
    
    # Calculate total variance (SST)
    sst = ((numeric_clean - overall_mean) ** 2).sum()
    
    if sst == 0:
        return 0.0, 'Eta'
    
    # Eta-squared
    eta_squared = ssb / sst
    
    # Return Eta (square root of eta-squared) for scale 0-1
    eta = np.sqrt(eta_squared)
    
    return eta, 'Eta'


def cramers_v(x, y):
    """
    Calculate Cramér's V between two categorical variables.
    Based on chi-square test of independence.
    
    Returns value between 0 and 1.
    """
    # Remove NaN values
    mask = ~(pd.isna(x) | pd.isna(y))
    x_clean = x[mask]
    y_clean = y[mask]
    
    if len(x_clean) < 2:
        return 0.0, "Cramér's V"
    
    # Create contingency table
    contingency_table = pd.crosstab(x_clean, y_clean)
    
    if contingency_table.shape[0] < 2 or contingency_table.shape[1] < 2:
        return 0.0, "Cramér's V"
    
    # Chi-square test
    chi2, _, _, _ = chi2_contingency(contingency_table)
    
    # Calculate Cramér's V
    n = len(x_clean)
    min_dim = min(contingency_table.shape[0] - 1, contingency_table.shape[1] - 1)
    
    if min_dim == 0 or n == 0:
        return 0.0, "Cramér's V"
    
    cramers = np.sqrt(chi2 / (n * min_dim))
    
    return cramers, "Cramér's V"


def create_correlation_heatmap(corr_df, method_df, figsize, cmap, annot_size, show_formulas):
    """Create heatmap with transparency based on correlation strength and method labels."""
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Get absolute values for color intensity (transparency handled separately)
    corr_abs = np.abs(corr_df.values)
    
    # Create custom colormap: Blue (weak) to Green (strong)
    from matplotlib.colors import LinearSegmentedColormap
    colors = ['#3498db', '#2ecc71']  # Blue to Green
    n_bins = 100
    cmap_custom = LinearSegmentedColormap.from_list('weak_to_strong', colors, N=n_bins)
    
    # Create the heatmap base using absolute values (0 to 1)
    im = ax.imshow(corr_abs, cmap=cmap_custom, aspect='auto', vmin=0, vmax=1)
    
    # Add transparency layer based on absolute correlation
    # Create alpha values: low correlation = more transparent
    alpha_matrix = corr_abs ** 2  # Square to make low values even more transparent
    
    # Apply transparency by creating a white overlay with inverse alpha
    white_overlay = np.ones((*corr_df.shape, 4))
    white_overlay[:, :, :3] = 1  # White color
    white_overlay[:, :, 3] = 1 - alpha_matrix  # Alpha based on correlation strength
    
    ax.imshow(white_overlay, aspect='auto', extent=[-0.5, corr_df.shape[1]-0.5, 
                                                     corr_df.shape[0]-0.5, -0.5])
    
    # Add text annotations with correlation values and methods
    for i in range(len(corr_df)):
        for j in range(len(corr_df.columns)):
            corr_val = corr_df.iloc[i, j]
            method = method_df.iloc[i, j]
            
            # Choose text color based on background
            text_color = 'white' if abs(corr_val) > 0.5 else 'black'
            
            # Format correlation value
            if method == 'Self':
                text = '1.00\n(Self)'
            else:
                text = f'{corr_val:.2f}\n({method})'
            
            ax.text(j, i, text, ha='center', va='center',
                   color=text_color, fontsize=annot_size, fontweight='bold')
    
    # Set ticks and labels
    ax.set_xticks(np.arange(len(corr_df.columns)))
    ax.set_yticks(np.arange(len(corr_df.index)))
    ax.set_xticklabels(corr_df.columns, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(corr_df.index, fontsize=10)
    
    # Remove gridlines
    ax.grid(False)
    ax.set_frame_on(True)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Correlation Strength', rotation=270, labelpad=20, fontsize=12)
    
    # Add title
    plt.title('Mixed Correlation Matrix\n(Green = Strong, Blue = Weak, Transparency = Strength)', 
             fontsize=16, fontweight='bold', pad=20)
    
    # Add legend for methods - conditional based on show_formulas parameter
    if show_formulas:
        # Create a more structured legend with better formatting
        legend_y_start = 0.24
        legend_x = 0.5
        line_height = 0.018
        
        # Title styling
        title_fontsize = 13
        title_weight = 'bold'
        
        # Content styling
        formula_fontsize = 11
        desc_fontsize = 10
        
        # PEARSON
        y_pos = legend_y_start
        plt.figtext(legend_x, y_pos, 'PEARSON (Numeric vs Numeric)', 
                   fontsize=title_fontsize, weight=title_weight, ha='center')
        y_pos -= line_height * 1.3
        plt.figtext(legend_x, y_pos, 'Formula:', fontsize=formula_fontsize, weight='bold', ha='center')
        y_pos -= line_height * 1.1
        plt.figtext(legend_x, y_pos, 'r = Σ[(xᵢ - x̄)(yᵢ - ȳ)] / √[Σ(xᵢ - x̄)² × Σ(yᵢ - ȳ)²]', 
                   fontsize=formula_fontsize, ha='center', style='italic', family='monospace')
        y_pos -= line_height * 1.3
        plt.figtext(legend_x, y_pos, 'Description:', fontsize=desc_fontsize, weight='bold', ha='center')
        y_pos -= line_height * 1.1
        desc_text = ('Measures linear relationship between two numeric variables. Calculates covariance\n'
                    'divided by product of standard deviations. Positive: variables increase together.\n'
                    'Negative: one increases as other decreases. Range: -1 to +1 (shown as absolute).')
        plt.figtext(legend_x, y_pos, desc_text, fontsize=desc_fontsize, ha='center', va='top')
        
        # ETA
        y_pos -= line_height * 4.5
        plt.figtext(legend_x, y_pos, 'ETA / CORRELATION RATIO (Categorical vs Numeric)', 
                   fontsize=title_fontsize, weight=title_weight, ha='center')
        y_pos -= line_height * 1.3
        plt.figtext(legend_x, y_pos, 'Formula:', fontsize=formula_fontsize, weight='bold', ha='center')
        y_pos -= line_height * 1.1
        plt.figtext(legend_x, y_pos, 'η = √(SSB / SST)    where SSB = between-group sum of squares, SST = total sum of squares', 
                   fontsize=formula_fontsize, ha='center', style='italic', family='monospace')
        y_pos -= line_height * 1.3
        plt.figtext(legend_x, y_pos, 'Description:', fontsize=desc_fontsize, weight='bold', ha='center')
        y_pos -= line_height * 1.1
        desc_text = ('Measures how much variance in numeric variable is explained by categorical groups.\n'
                    'SST = spread of all values from overall mean. SSB = spread of group averages from overall mean.\n'
                    'High Eta means group averages differ significantly. Example: Does Brand affect Price? Range: 0 to 1.')
        plt.figtext(legend_x, y_pos, desc_text, fontsize=desc_fontsize, ha='center', va='top')
        
        # CRAMÉR'S V
        y_pos -= line_height * 4.5
        plt.figtext(legend_x, y_pos, "CRAMÉR'S V (Categorical vs Categorical)", 
                   fontsize=title_fontsize, weight=title_weight, ha='center')
        y_pos -= line_height * 1.3
        plt.figtext(legend_x, y_pos, 'Formula:', fontsize=formula_fontsize, weight='bold', ha='center')
        y_pos -= line_height * 1.1
        plt.figtext(legend_x, y_pos, 'V = √[χ² / (n × min(r-1, c-1))]    where χ² = chi-square, n = sample size, r = rows, c = columns', 
                   fontsize=formula_fontsize, ha='center', style='italic', family='monospace')
        y_pos -= line_height * 1.3
        plt.figtext(legend_x, y_pos, 'Description:', fontsize=desc_fontsize, weight='bold', ha='center')
        y_pos -= line_height * 1.1
        desc_text = ('Measures association between categorical variables via frequency distribution.\n'
                    'Creates contingency table of combinations. Chi-square compares observed vs expected frequencies.\n'
                    'High V means specific combinations occur more than random chance. Example: Brand × FuelType. Range: 0 to 1.')
        plt.figtext(legend_x, y_pos, desc_text, fontsize=desc_fontsize, ha='center', va='top')
        
        # Note at bottom
        y_pos -= line_height * 4.5
        plt.figtext(legend_x, y_pos, 'Note: Lower transparency = Stronger correlation', 
                   fontsize=10, ha='center', style='italic', 
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.8))
        
        rect_adjust = [0, 0.26, 1, 1]
    else:
        legend_text = (
            "Methods:\n"
            "• Pearson: Numeric vs Numeric (range: -1 to +1, shown as absolute)\n"
            "• Eta: Categorical vs Numeric (range: 0 to 1)\n"
            "• Cramér's V: Categorical vs Categorical (range: 0 to 1)\n"
            "\n"
            "Note: Lower transparency = Stronger correlation"
        )
        fontsize_legend = 10
        bbox_legend = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        rect_adjust = [0, 0.08, 1, 1]
        
        plt.figtext(0.02, 0.02, legend_text, fontsize=fontsize_legend, 
                   bbox=bbox_legend,
                   verticalalignment='bottom')
    
    plt.tight_layout(rect=rect_adjust)
    
    return fig

