import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.cluster import KMeans

def main():
    base_dir = r"C:\Users\SAYEED\Documents\Codex\2026-07-15\mal\outputs"
    artifact_dir = r"C:\Users\SAYEED\.gemini\antigravity\brain\112c4333-6a18-4916-9229-0872897ba4ea"
    
    print("Loading data for supplementary plots...")
    
    scores_df = pd.read_csv(os.path.join(base_dir, 'ml_hierarchical_scores.csv'))
    infra_df = pd.read_csv(os.path.join(base_dir, 'unified_core_features.csv'))
    demo_df = pd.read_csv(r'C:\Users\SAYEED\Documents\Neer\shrug-pca11-csv\pc11_pca_clean_shrid.csv', low_memory=False)
    
    for df in [infra_df, demo_df]:
        for col in df.columns:
            if df[col].dtype == 'object' and col != 'shrid2':
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
    demo_df['pct_main_ot_p'] = (demo_df['pc11_pca_main_ot_p'] / demo_df['pc11_pca_tot_p'].replace(0, 1)) * 100
    demo_df['pct_p_lit'] = (demo_df['pc11_pca_p_lit'] / demo_df['pc11_pca_tot_p'].replace(0, 1)) * 100
    demo_df['pct_main_cl_p'] = (demo_df['pc11_pca_main_cl_p'] / demo_df['pc11_pca_tot_p'].replace(0, 1)) * 100
    demo_df['pct_tot_work_p'] = (demo_df['pc11_pca_tot_work_p'] / demo_df['pc11_pca_tot_p'].replace(0, 1)) * 100
    demo_df['pct_margwork_p'] = (demo_df['pc11_pca_margwork_p'] / demo_df['pc11_pca_tot_p'].replace(0, 1)) * 100
    
    merged = pd.merge(scores_df, infra_df, on='shrid2', how='left')
    merged = pd.merge(merged, demo_df, on='shrid2', how='left')
    
    merged['Log_Population'] = np.log10(merged['Population'] + 1)
    merged['Log_Nightlights'] = np.log10(merged['Nightlights'] + 1)
    merged = merged.fillna(0)
    
    features = [
        'Has_Hospital', 'Has_SenSec_School', 'Has_Paved_Road', 'Has_Electricity',
        'Log_Population', 
        'pct_main_cl_p', 'pct_tot_work_p', 'pct_margwork_p',
        'Has_Bank', 'pct_main_ot_p', 'Log_Nightlights', 'pct_p_lit'
    ]
    
    # ---------------------------------------------------------
    # 1. Feature Importance (F-Values)
    # ---------------------------------------------------------
    print("Generating Feature Importance (ANOVA F-Value) plot...")
    from sklearn.feature_selection import f_classif
    X = merged[features]
    y = merged['Is_Town'].astype(int)
    f_vals, _ = f_classif(X, y)
    
    importance = pd.Series(f_vals, index=features).sort_values(ascending=True)
    
    plt.figure(figsize=(10, 8))
    importance.plot(kind='barh', color='#1f77b4')
    plt.title('ANOVA F-Value: Separation Power of Selected Features', fontsize=14, weight='bold')
    plt.xlabel('F-Value (Higher = Better separation between Towns and Villages)')
    plt.tight_layout()
    plt.savefig(os.path.join(artifact_dir, 'feature_fvalues.png'), dpi=300)
    plt.close()
    
    # ---------------------------------------------------------
    # 2. Correlation Matrix
    # ---------------------------------------------------------
    print("Generating Correlation Heatmap...")
    corr_cols = features + ['ML_Hierarchical_Score']
    corr_matrix = merged[corr_cols].corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0, vmin=-1, vmax=1)
    plt.title('Correlation Matrix of ML Selected Features & Final Score', fontsize=14, weight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(artifact_dir, 'correlation_heatmap_final.png'), dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # 3. Radar Chart for the 5 Tiers
    # ---------------------------------------------------------
    print("Generating Radar Chart...")
    villages = merged[merged['Is_Town'] == False].copy()
    X_v = villages['ML_Hierarchical_Score'].values.reshape(-1, 1)
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    villages['Cluster'] = kmeans.fit_predict(X_v)
    
    c_means = villages.groupby('Cluster')['ML_Hierarchical_Score'].mean().sort_values()
    mapping = {old: new for new, old in enumerate(c_means.index)}
    villages['Tier'] = villages['Cluster'].map(mapping)
    
    radar_cols = ['Log_Population', 'Has_Paved_Road', 'pct_main_ot_p', 'pct_main_cl_p']
    radar_data = villages.groupby('Tier')[radar_cols].mean()
    radar_data_norm = (radar_data - radar_data.min()) / (radar_data.max() - radar_data.min())
    
    labels = ["Scale (Pop)", "Infra (Road)", "Non-Agri (Other Wk)", "Agri (Cultivator)"]
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
    radar_data_norm_values = np.concatenate((radar_data_norm.values, radar_data_norm.values[:,[0]]), axis=1)
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    tier_names = ["Tier 1: Deep Rural", "Tier 2: Rural", "Tier 3: Transitional", "Tier 4: Emerging Urban", "Tier 5: Highly Urbanized"]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i in range(5):
        ax.plot(angles, radar_data_norm_values[i], color=colors[i], linewidth=2, label=tier_names[i])
        ax.fill(angles, radar_data_norm_values[i], color=colors[i], alpha=0.1)
        
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=12)
    
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.title('Structural Composition of the 5 Urbanization Tiers', y=1.1, fontsize=14, weight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(artifact_dir, 'tier_radar_chart.png'), dpi=300)
    plt.close()
    
    print("All supplementary plots generated!")

if __name__ == '__main__':
    main()
