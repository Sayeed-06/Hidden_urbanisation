# Learning a Continuous Rural-Urban Index for India

**Independent Research | Geospatial ML | 2026**

> *Is there any truly rural land left in India? The administrative binary says "yes." The data says something far more complex.*

---

## Overview

India's Census classifies ~600,000 human settlements as either a **Town** (Urban) or a **Village** (Rural) using a rigid set of discrete cutoffs. This project challenges that binary by building a nationwide, **data-driven, continuous 0-100 Rural-Urban Index** from the ground up, using feature engineering, ANOVA-based selection, hierarchical PCA, and geospatial visualization to reveal that **14,980 official "villages" are structurally more urban than the lowest-performing statutory towns**.

---

## Resume-Worthy Highlights

- Built a nationwide settlement-level geospatial dataset from the **SHRUG** database, integrating demographic, infrastructure, economic and **remotely sensed** (VIIRS nightlights) features across ~600,000 Indian settlements.
- Developed an automated **feature engineering and selection** pipeline using correlation pruning (|r| > 0.85) and **ANOVA F-value ranking** to identify the most informative urbanization indicators from 170+ raw variables.
- Designed a **hierarchical PCA** framework to learn latent representations across demographic, infrastructure, agrarian, and non-agrarian dimensions and construct a continuous **0-100 Rural-Urban Index**.
- Applied **K-means clustering** (k=5) on the learned representation to classify settlements along a continuous rural-urban spectrum and identify **14,980 structurally urbanizing villages**.
- Engineered an enriched **GeoPackage** (.gpkg) with all scores joined to spatial geometries, enabling full QGIS choropleth visualization across India.

---

## Directory Structure

```
Hidden_Urbanization_Research_Submission/
|
+-- Scripts/                              # Core ML pipeline (run in order)
|   +-- build_unified_dataset.py          # Step 1: Merge SHRUG tables -> master feature matrix
|   +-- automated_index_pipeline.py       # Step 2: Feature selection (ANOVA) + Hierarchical PCA scoring
|   +-- generate_hierarchical_proofs.py   # Step 3: KDE, CDF, K-means cluster stats
|   +-- generate_final_supplementary_plots.py  # Step 4: Radar chart, feature importance, correlation
|   +-- generate_tree_diagram.py          # Step 5: Renders the algorithmic tree architecture PNG
|   +-- get_cutoffs.py                    # Step 6: Computes exact score boundaries per tier
|   +-- create_enriched_gpkg.py           # Step 7: Joins scores to india_master.gpkg (QGIS-ready)
|
+-- Data/
|   +-- ml_hierarchical_scores.csv        # Final output: 596,051 rows x [shrid2, score, tier, is_town]
|   +-- unified_core_features.csv         # Processed feature matrix (infrastructure + remote sensing)
|
+-- Visualizations/                       # All publication-quality figures (300 DPI PNG)
|   +-- algorithmic_tree_tall.png         # Full ML tree architecture with PCA weights
|   +-- feature_fvalues.png               # ANOVA F-value ranking of selected features
|   +-- correlation_heatmap_final.png     # Inter-feature correlation matrix
|   +-- hierarchical_kde.png              # Dual KDE: Villages vs. Towns score overlap
|   +-- hierarchical_cdf.png              # CDF parity: 14,980 villages above town baseline
|   +-- tier_radar_chart.png              # Radar chart: structural profile of all 5 tiers
|
+-- Reports/
    +-- comprehensive_final_report.md     # Full project report with all embedded figures
    +-- methodology_transition_section.md # Standalone methodology section (thesis-ready)
    +-- hierarchical_research_paper.md    # Concise research paper draft
```

---

## The Pipeline

### Step 1 - Data Assembly

Synthesized a master matrix from the **SHRUG 2.1** repository (Socioeconomic High-resolution Rural-Urban Geographic Dataset for India), combining:
- **Population Census 2011 (PC11)**: Population, workforce, literacy, agriculture
- **Economic Census 2013**: Bank branches, non-farm activity
- **SECC Infrastructure**: Schools, hospitals, roads, electricity
- **VIIRS Nightlights**: Satellite-derived luminosity as an economic density proxy

### Step 2 - Automated Feature Selection

Raw variables (~170) were processed through:
1. **Scale Normalization**: All count variables converted to per-capita percentages to remove settlement-size bias
2. **Correlation Pruning**: Redundant features with |r| > 0.85 dropped
3. **ANOVA F-value Ranking (SelectKBest)**: Features ranked by statistical power to separate towns from villages. Top 12 selected.

**The 12 Selected Features:**

| Feature | Segment | F-Value Rank |
|---|---|:---:|
| Log Population | Scale | 1 |
| Literacy Rate (%) | Non-Agrarian Economy | 2 |
| Non-Agrarian Workers (%) | Non-Agrarian Economy | 3 |
| Log Nightlights | Non-Agrarian Economy | 4 |
| Senior Secondary Schools | Infrastructure | 5 |
| Electricity | Infrastructure | 6 |
| Total Workforce (%) | Agrarian Economy | 7 |
| Hospitals | Infrastructure | 8 |
| Marginal Workers (%) | Agrarian Economy | 9 |
| Banks | Non-Agrarian Economy | 10 |
| Paved Roads* | Infrastructure | - |
| Cultivators (%) | Agrarian Economy | 12 |

> *Paved Roads: manually overridden into the model to capture physical connectivity/isolation.

### Step 3 - Two-Stage Hierarchical PCA

Features were grouped into **4 structural segments**, each scored independently (Stage 1), then combined via a global PCA (Stage 2):

```
Final Urbanization Score (0-100)
+-- Scale             [Global Weight: +0.54]
|   +-- Log Population (1.00)
|
+-- Infrastructure    [Global Weight: +0.53]
|   +-- Paved Roads (0.57)
|   +-- Electricity (0.55)
|   +-- Schools (0.50)
|   +-- Hospitals (0.35)
|
+-- Non-Agrarian Econ [Global Weight: +0.52]
|   +-- Literacy Rate (0.58)
|   +-- Other Workers (0.58)
|   +-- Nightlights (0.47)
|   +-- Banks (0.32)
|
+-- Agrarian Economy  [Global Weight: -0.39]  <- Negative: agriculture DRAGS score down
    +-- Total Workers (0.78)
    +-- Marginal Workers (0.57)
    +-- Cultivators (0.26)
```

> **Key Finding**: The PCA objectively assigned a **negative weight (-0.39)** to the Agrarian segment, mathematically proving that agricultural dependence decreases a settlement's urbanization score.

### Step 4 - Classification via K-Means

K-Means (k=5) applied to the 0-100 scores to identify data-driven cluster boundaries:

| Tier | Classification | Count | Score Range | Avg Score |
|:---:|---|---:|---|:---:|
| 1 | Deep Rural | 63,995 | 0.00 - 24.54 | 18.4 |
| 2 | Rural | 149,539 | 24.54 - 35.36 | 30.6 |
| 3 | Transitional | 199,429 | 35.36 - 44.45 | 40.0 |
| 4 | Emerging Urban | 143,129 | 44.45 - 56.26 | 48.8 |
| 5 | Highly Urbanized | 32,311 | 56.26 - 100.0 | 63.6 |

**14,980 officially classified villages score above the 10th percentile of towns** - structurally more urban than the least urbanized statutory towns in India.

---

## Key Visualizations

### Algorithmic Tree Architecture
![Tree Architecture](Visualizations/algorithmic_tree_tall.png)

### Statistical Overlap: Villages vs. Towns
![KDE Overlap](Visualizations/hierarchical_kde.png)

### Cumulative Distribution: 14,980 Hidden Towns
![CDF Parity](Visualizations/hierarchical_cdf.png)

### Structural Profile of the 5 Tiers
![Radar Chart](Visualizations/tier_radar_chart.png)

---

## QGIS Visualization

The final pipeline generates `india_ml_scores.gpkg` - a GeoPackage enriched with all 12 feature variables and the final `ML_Hierarchical_Score` for every polygon. Load into QGIS, apply a graduated colour ramp on `ML_Hierarchical_Score`, and the result is a full choropleth map of India's hidden urbanization.

*(GPKG file excluded from repo due to size ~1.8 GB. Run `create_enriched_gpkg.py` with `india_master.gpkg` to regenerate.)*

---

## Data Source

**SHRUG 2.1** - Socioeconomic High-resolution Rural-Urban Geographic Dataset for India
[Development Data Lab](https://www.devdatalab.org/shrug)
Asher, S., Lunt, T., Matsuura, R., & Novosad, P. (2021). Development Research at High Geographic Resolution. *The World Bank Economic Review*.

---

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
networkx
sqlite3 (stdlib)
```

Run scripts using uv:
```bash
uv run --with pandas --with scikit-learn --with matplotlib --with seaborn --with networkx python Scripts/<script_name>.py
```

---

## Author

**Sayeed** | Independent Research, 2026
