import pandas as pd
from sklearn.cluster import KMeans

df = pd.read_csv(r'C:\Users\SAYEED\Documents\Codex\2026-07-15\mal\outputs\ml_hierarchical_scores.csv')
villages = df[df['Is_Town'] == False].copy()

X = villages['ML_Hierarchical_Score'].values.reshape(-1, 1)
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
villages['Cluster'] = kmeans.fit_predict(X)

c_means = villages.groupby('Cluster')['ML_Hierarchical_Score'].mean().sort_values()
mapping = {old: new for new, old in enumerate(c_means.index)}
villages['Tier'] = villages['Cluster'].map(mapping)

labels = ['Deep Rural', 'Rural', 'Transitional', 'Emerging Urban', 'Highly Urbanized']

for i in range(5):
    sub = villages[villages['Tier'] == i]
    min_score = sub['ML_Hierarchical_Score'].min()
    max_score = sub['ML_Hierarchical_Score'].max()
    print(f"Tier {i+1} ({labels[i]}): {min_score:.2f} to {max_score:.2f}")
