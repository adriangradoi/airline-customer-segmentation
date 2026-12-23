# Airline Customer Segmentation

**Objective:** I grouped airline loyalty members by how they fly and what they are worth.

## Problem

Amazing International Airlines Inc. (AIAI) runs a loyalty program with about 16,000 members. Treating them all alike wastes marketing money and misses the ones about to leave. I looked for groups that differ in behaviour and value, so each can get its own offer.

## Data

Two tables covering 2019 to 2021: 16,921 loyalty member records and 608,436 monthly flight records. There is no public source to link to. The data is not stored here, and notebook outputs that printed customer rows were cleared.

## Approach

1. **Explore and prepare** (`eda.ipynb`): I checked quality, removed duplicates and built one row per customer.
2. **Set aside special groups** (`clustering.ipynb`): I kept apart members who never flew, who cancelled, who only just started or who stopped flying. 12,819 active members remain.
3. **Cluster on two views**: I grouped members by behaviour and by value, with five methods: hierarchical clustering, K Means, SOM with K Means, Mean Shift and DBSCAN.
4. **Merge:** I combined both views into final segments and profiled them.
5. **Map** (`geospatial.ipynb`): I mapped customers by city and province.

## Results

I found that of the 16,574 customers with flight data, 1,473 never flew and 58.3% flew in the final month.

![New and cancelled memberships per month](figures/enrolments_over_time.png)

*A 2021 promotion lifted enrolments for a few months, while cancellations have risen slowly since 2016.*

![Customers by flight frequency and distance](figures/flight_frequency_vs_distance.png)

*Two groups stand out: rare long distance flyers (1,459) and frequent short distance flyers (1,277). Only 162 members fly both often and far.*

| View | Best method | Clusters | R2 | Silhouette |
|---|---|---|---|---|
| Behaviour | K Means | 3 | 0.33 | 0.21 |
| Value | SOM with K Means | 4 | 0.53 | 0.29 |

Merging both views gave me four segments:

| Segment | Members | Share | What sets it apart |
|---|---|---|---|
| 3, high value | 5,076 | 40% | Longer flights, most revenue per flight, redeem their points |
| 1, short distance | 4,094 | 32% | Short and cheap flights, redeem their points |
| 0, newcomers | 1,817 | 14% | Started flying recently and already fly often |
| 2, point savers | 1,586 | 12% | Hardly ever redeem and hold the most unused points |

![Profile and size of the final segments](figures/customer_segments.png)

*Segment profiles. Green is above average and pink is below. The remaining 246 unusual members (2%, shown as minus 1) fit no segment.*

![Customer value by activity status](figures/churn_risk_by_value.png)

*The most valuable members (score 5) make up about a fifth of active and of lapsing members alike.*

## Conclusions

* **Loyalty does not protect the best customers.** High value members drift away as often as low value ones. Retention offers should start with them.
* **Point savers need a nudge.** They hold many unused points, which are a cost waiting to happen. Simple rewards could bring them back into the program.
* **Newcomers are an opportunity.** They already fly often, so early contact can turn them into high value members.
* **Income and demographics say little about flying.** Target by behaviour, not by gender, education or income.
* **Segments overlap.** The separation scores are moderate, so use the groups to guide campaigns and test offers on a small scale first.

The exploratory analysis is written up in `report/customer_segmentation_report.docx`.

## Tech stack

Python, pandas, `scikit-learn`, SciPy, MiniSom, Matplotlib, Seaborn, Plotly, Folium

## How to run

1. Run `pip install -r requirements.txt`.
2. Place `DM_AIAI_CustomerDB.csv` and `DM_AIAI_FlightsDB.csv` in the repository root and create a `data` folder.
3. Run `eda.ipynb`, which writes `data/df_cf_unique_for_modeling.csv`. It takes about 3 minutes.
4. Run `clustering.ipynb`. It takes about 12 minutes and uses `preprocessing_functions.py` and `clustering_functions.py`.

`geospatial.ipynb` also needs a customer table saved as `data/df_cf_unique.csv` and public border files for Canada in GeoJSON format.
