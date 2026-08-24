import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
import os
import json

def main():
    base_dir = r"C:\Users\SAYEED\Documents\Neer"
    out_dir = r"C:\Users\SAYEED\Documents\Codex\2026-07-15\mal\outputs"
    
    print("Loading datasets...")
    # Load PCA (Demographics & Employment)
    pca_df = pd.read_csv(os.path.join(base_dir, 'shrug-pca11-csv', 'pc11_pca_clean_shrid.csv'))
    pca_df = pca_df.set_index('shrid2')
    
    # Load unified infrastructure features
    uni_df = pd.read_csv(os.path.join(out_dir, 'unified_core_features.csv'), index_col='shrid2')
    
    # Load rural centric scores for Is_Town label
    df_scores = pd.read_csv(os.path.join(out_dir, 'rural_centric_scores.csv'), index_col='shrid2')
    
    # Combine
    df = pca_df.join(uni_df).join(df_scores[['Is_Town']])
    
    print(f"Initial shape: {df.shape}")
    
    # --- PHASE 1: ALGORITHMIC HARMONIZATION ---
    print("Harmonizing variables into percentages...")
    tot_p = df['pc11_pca_tot_p'].replace(0, np.nan)
    
    features = pd.DataFrame(index=df.index)
    
    # Scale & Environment
    features['Log_Population'] = np.log10(df['Population'].clip(lower=1))
    features['Tree_Cover'] = df['Tree_Cover']
    
    # Infrastructure
    infra_cols = ['Has_Hospital', 'Has_SenSec_School', 'Has_Paved_Road', 'Has_Electricity']
    for col in infra_cols:
        features[col] = df[col]
        
    # Economy (Basic)
    features['Has_Bank'] = df['Has_Bank']
    features['Has_Cinema'] = df['Has_Cinema']
    features['Log_Nightlights'] = np.log10(df['Nightlights'].clip(lower=0.01))
    
    # Employment & Demographics (Percentages)
    cols_to_pct = [
        'pc11_pca_p_sc', 'pc11_pca_p_st', 'pc11_pca_p_lit', 
        'pc11_pca_tot_work_p', 'pc11_pca_mainwork_p', 'pc11_pca_margwork_p',
        'pc11_pca_main_al_p', 'pc11_pca_main_cl_p', 'pc11_pca_main_hh_p', 'pc11_pca_main_ot_p'
    ]
    for col in cols_to_pct:
        if col in df.columns:
            new_name = col.replace('pc11_pca_', 'pct_')
            features[new_name] = (df[col] / tot_p) * 100
            
    # Drop NaNs
    features = features.dropna()
    is_town = df.loc[features.index, 'Is_Town']
    villages = features[is_town == False]
    
    print(f"Matrix built: {features.shape[1]} features, {features.shape[0]} units.")
    
    # --- PHASE 2: AUTOMATED FEATURE SELECTION (Dropping useless features) ---
    print("\nExecuting Feature Selection...")
    
    # Correlation Pruning (Drop highly collinear features > 0.85)
    corr_matrix = villages.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.85)]
    pruned_vars = [x for x in features.columns if x not in to_drop]
    print(f"Dropped {len(to_drop)} highly correlated features: {to_drop}")
    
    # Objective Selection (ANOVA F-value)
    print("Running SelectKBest (ANOVA F-value) to objectively drop low-value features...")
    subset = features[pruned_vars]
    y_subset = is_town.loc[subset.index]
    
    # Drop NaNs for training
    mask = ~y_subset.isna()
    X_train = subset[mask]
    y_train = y_subset[mask].astype(int)
    
    selector = SelectKBest(f_classif, k=12)
    selector.fit(X_train, y_train)
    
    importance = pd.Series(selector.scores_, index=pruned_vars).sort_values(ascending=False)
    
    # Keep top 12 features that add actual value
    final_vars = importance.head(12).index.tolist()
    
    # User Override: Replace Cinema with Connectivity (Paved Road)
    if 'Has_Cinema' in final_vars:
        final_vars.remove('Has_Cinema')
    if 'Has_Paved_Road' not in final_vars:
        final_vars.append('Has_Paved_Road')
        
    print(f"Top 12 ML Selected Features (With Connectivity Override): {final_vars}")
    
    # --- PHASE 3: GUIDED SEGMENTATION ---
    print("\nAssigning to logical segments...")
    segments = {'Scale': [], 'Infrastructure': [], 'Agrarian_Economy': [], 'NonAgrarian_Economy': []}
    
    for var in final_vars:
        if var in ['Log_Population', 'Tree_Cover', 'pct_p_sc', 'pct_p_st']:
            segments['Scale'].append(var)
        elif var in ['Has_Hospital', 'Has_SenSec_School', 'Has_Paved_Road', 'Has_Electricity']:
            segments['Infrastructure'].append(var)
        elif var in ['pct_main_cl_p', 'pct_tot_work_p', 'pct_margwork_p', 'pct_main_al_p']:
            segments['Agrarian_Economy'].append(var)
        else:
            segments['NonAgrarian_Economy'].append(var) # Catch-all for banks, nightlights, literacy, other workers
            
    for k, v in segments.items():
        print(f"  {k}: {v}")
        
    # --- PHASE 4: TWO-STAGE PCA ---
    print("\nExecuting Two-Stage PCA...")
    scaler = StandardScaler()
    
    v_scaled = pd.DataFrame(scaler.fit_transform(villages[final_vars]), columns=final_vars, index=villages.index)
    all_scaled = pd.DataFrame(scaler.transform(features[final_vars]), columns=final_vars, index=features.index)
    
    segment_scores_all = pd.DataFrame(index=features.index)
    segment_scores_villages = pd.DataFrame(index=villages.index)
    
    for k, feats in segments.items():
        if len(feats) == 0:
            print(f"WARNING: Segment {k} is empty!")
            continue
            
        pca = PCA(n_components=1)
        pca.fit(v_scaled[feats])
        weights = pca.components_[0]
        
        # Ensure positive direction
        if np.sum(weights) < 0: weights = -weights
        
        # Print Level-1 Weights
        print(f"--- Segment {k} Weights ---")
        for f, w in zip(feats, weights):
            print(f"  {f}: {w:.4f}")
            
        segment_scores_villages[f'Segment_{k}'] = np.dot(v_scaled[feats], weights)
        segment_scores_all[f'Segment_{k}'] = np.dot(all_scaled[feats], weights)
        
    # Level 2 PCA
    l2_scaler = StandardScaler()
    l2_v_scaled = l2_scaler.fit_transform(segment_scores_villages)
    l2_all_scaled = l2_scaler.transform(segment_scores_all)
    
    pca_l2 = PCA(n_components=1)
    pca_l2.fit(l2_v_scaled)
    
    l2_weights = pca_l2.components_[0]
    if np.sum(l2_weights) < 0: l2_weights = -l2_weights
    
    print("\n--- Final Level-2 Weights ---")
    for s_name, w in zip(segment_scores_villages.columns, l2_weights):
        print(f"  {s_name}: {w:.4f}")
        
    final_raw = np.dot(l2_all_scaled, l2_weights)
    
    # Min-Max Scaling
    min_val = np.percentile(final_raw, 0.1)
    max_val = np.percentile(final_raw, 99.9)
    final_scaled = ((final_raw - min_val) / (max_val - min_val)) * 100
    final_scaled = np.clip(final_scaled, 0, 100)
    
    features['ML_Hierarchical_Score'] = final_scaled
    out_df = features[['ML_Hierarchical_Score']].join(df[['Is_Town']])
    out_path = os.path.join(out_dir, 'ml_hierarchical_scores.csv')
    out_df.to_csv(out_path)
    
    print(f"\nSaved ML Hierarchical Scores to {out_path}")

if __name__ == '__main__':
    main()
