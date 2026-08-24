import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.cluster import KMeans

def main():
    base_dir = r"C:\Users\SAYEED\Documents\Codex\2026-07-15\mal\outputs"
    artifact_dir = r"C:\Users\SAYEED\.gemini\antigravity\brain\112c4333-6a18-4916-9229-0872897ba4ea"
    
    print("Loading ML hierarchical scores...")
    df = pd.read_csv(os.path.join(base_dir, 'ml_hierarchical_scores.csv'))
    
    towns = df[df['Is_Town'] == True]
    villages = df[df['Is_Town'] == False]
    
    # ---------------------------------------------------------
    # 1. Dual KDE Overlap Plot
    # ---------------------------------------------------------
    print("Generating Hierarchical KDE Plot...")
    plt.figure(figsize=(10, 6))
    sns.kdeplot(villages['ML_Hierarchical_Score'], fill=True, color='#2ca02c', label='Official Villages', alpha=0.5)
    sns.kdeplot(towns['ML_Hierarchical_Score'], fill=True, color='#d62728', label='Official Towns', alpha=0.5)
    
    plt.title("Convergence of Administrative Types (Hierarchical Index)", fontsize=14, weight='bold')
    plt.xlabel("Hierarchical Urbanization Score (0-100)")
    plt.ylabel("Density")
    plt.legend()
    
    kde_path = os.path.join(artifact_dir, 'hierarchical_kde.png')
    plt.savefig(kde_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    # ---------------------------------------------------------
    # 2. Cumulative Distribution Function (CDF) Plot
    # ---------------------------------------------------------
    print("Generating Hierarchical CDF Plot...")
    plt.figure(figsize=(10, 6))
    
    sns.ecdfplot(data=villages, x="ML_Hierarchical_Score", label="Official Villages", color='#2ca02c', linewidth=2)
    sns.ecdfplot(data=towns, x="ML_Hierarchical_Score", label="Official Towns", color='#d62728', linewidth=2)
    
    town_10th = towns['ML_Hierarchical_Score'].quantile(0.10)
    town_25th = towns['ML_Hierarchical_Score'].quantile(0.25)
    
    plt.axvline(x=town_10th, color='gray', linestyle='--', alpha=0.7)
    plt.axvline(x=town_25th, color='gray', linestyle='--', alpha=0.7)
    
    plt.title("CDF of Hierarchical Urbanization Scores", fontsize=14, weight='bold')
    plt.xlabel("Hierarchical Urbanization Score (0-100)")
    plt.ylabel("Cumulative Probability")
    plt.legend()
    
    cdf_path = os.path.join(artifact_dir, 'hierarchical_cdf.png')
    plt.savefig(cdf_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    # ---------------------------------------------------------
    # 3. K-Means Clustering on Hierarchical Score
    # ---------------------------------------------------------
    print("Recalculating 5-Tier Clusters...")
    X_villages = villages['ML_Hierarchical_Score'].values.reshape(-1, 1)
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    
    villages = villages.copy()
    villages['Cluster'] = kmeans.fit_predict(X_villages)
    
    cluster_means = villages.groupby('Cluster')['ML_Hierarchical_Score'].mean().sort_values()
    mapping = {old_id: new_id for new_id, old_id in enumerate(cluster_means.index)}
    villages['Ordered_Cluster'] = villages['Cluster'].map(mapping)
    
    labels = ["Deep Rural", "Rural", "Transitional", "Emerging Urban", "Highly Urbanized"]
    
    print("\n--- NEW HIERARCHICAL CLUSTER STATS ---")
    for i in range(5):
        subset = villages[villages['Ordered_Cluster'] == i]
        print(f"Tier {i+1} ({labels[i]}): {len(subset)} units, Avg Score: {subset['ML_Hierarchical_Score'].mean():.1f}")
        
    print("\n--- OVERLAP STATS ---")
    v_over_10 = len(villages[villages['ML_Hierarchical_Score'] > town_10th])
    print(f"Villages scoring higher than bottom 10% of Towns: {v_over_10}")

    print(f"\nAll plots saved to {artifact_dir}")

if __name__ == '__main__':
    main()
