import pandas as pd
import numpy as np
import os

def main():
    base_dir = r"C:\Users\SAYEED\Documents\Neer"
    out_dir = r"C:\Users\SAYEED\Documents\Codex\2026-07-15\mal\outputs"
    
    print("Loading datasets...")
    # Load base files that have data for ALL units (villages and towns)
    pca_df = pd.read_csv(os.path.join(base_dir, r"shrug-pca11-csv\pc11_pca_clean_shrid.csv"), usecols=['shrid2', 'pc11_pca_tot_p'])
    viirs_df = pd.read_csv(os.path.join(base_dir, r"shrug-viirs-annual-csv\viirs_annual_shrid.csv"), usecols=['shrid2', 'viirs_annual_mean'])
    vcf_df = pd.read_csv(os.path.join(base_dir, r"shrug-vcf-csv\vcf_shrid.csv"), usecols=['shrid2', 'vcf_mean'])
    
    # Load Village Directory (VD)
    vd_cols = ['shrid2', 'pc11_vd_all_hosp', 'pc11_vd_s_s_sch_gov', 'pc11_vd_comm_bank', 'pc11_vd_rd_p_btr', 'pc11_vd_power_all', 'pc11_vd_cine_hall']
    vd_df = pd.read_csv(os.path.join(base_dir, r"shrug-vd11-csv\pc11_vd_clean_shrid.csv"), usecols=vd_cols)
    
    # Load Town Directory (TD)
    td_cols = ['shrid2', 'pc11_td_all_hospital', 'pc11_td_s_sec_gov', 'pc11_td_s_sec_priv', 'pc11_td_bank_gov', 'pc11_td_bank_priv_com', 'pc11_td_p_road', 'pc11_td_el_dom', 'pc11_td_cinema_gov', 'pc11_td_cinema_priv']
    td_df = pd.read_csv(os.path.join(base_dir, r"shrug-td11-csv\pc11_td_clean_shrid.csv"), usecols=td_cols)
    
    # Set index and deduplicate correctly
    pca_df = pca_df.set_index('shrid2')
    pca_df = pca_df[~pca_df.index.duplicated(keep='first')]
    
    viirs_df = viirs_df.set_index('shrid2')
    viirs_df = viirs_df[~viirs_df.index.duplicated(keep='first')]
    
    vcf_df = vcf_df.set_index('shrid2')
    vcf_df = vcf_df[~vcf_df.index.duplicated(keep='first')]
    
    vd_df = vd_df.set_index('shrid2')
    vd_df = vd_df[~vd_df.index.duplicated(keep='first')]
    
    td_df = td_df.set_index('shrid2')
    td_df = td_df[~td_df.index.duplicated(keep='first')]

    print("Merging dataframes...")
    # Base merge of the universally available data
    df = pca_df.join(viirs_df, how='outer').join(vcf_df, how='outer')
    
    # Add TD and VD
    df = df.join(vd_df, how='outer').join(td_df, how='outer')
    
    print("Binarizing and unifying features...")
    # We create unified boolean columns (1 if feature exists/is > 0, else 0). 
    # If a unit has NaN for BOTH TD and VD, it remains NaN so it can be median imputed later.
    
    # 1. Hospitals
    has_vd_hosp = vd_df['pc11_vd_all_hosp'] > 0
    has_td_hosp = td_df['pc11_td_all_hospital'] > 0
    df['Has_Hospital'] = has_vd_hosp.combine_first(has_td_hosp).astype(float)
    
    # 2. Senior Secondary Schools
    has_vd_school = vd_df['pc11_vd_s_s_sch_gov'] > 0
    has_td_school = (td_df['pc11_td_s_sec_gov'] > 0) | (td_df['pc11_td_s_sec_priv'] > 0)
    df['Has_SenSec_School'] = has_vd_school.combine_first(has_td_school).astype(float)
    
    # 3. Banks
    has_vd_bank = vd_df['pc11_vd_comm_bank'] > 0
    has_td_bank = (td_df['pc11_td_bank_gov'] > 0) | (td_df['pc11_td_bank_priv_com'] > 0)
    df['Has_Bank'] = has_vd_bank.combine_first(has_td_bank).astype(float)
    
    # 4. Paved Roads (assuming NaN means no paved road if the unit exists in the directory)
    # Actually, let's treat >0 or ==1 as True. For TD it's often 0 or NaN.
    # We'll fillna(0) just for the boolean check, but preserve true NaNs if the unit wasn't in the directory at all.
    vd_mask = df.index.isin(vd_df.index)
    td_mask = df.index.isin(td_df.index)
    
    has_vd_road = vd_df['pc11_vd_rd_p_btr'] > 0
    has_td_road = td_df['pc11_td_p_road'] > 0
    df.loc[vd_mask, 'Has_Paved_Road'] = has_vd_road.astype(float)
    df.loc[td_mask, 'Has_Paved_Road'] = has_td_road.astype(float)
    
    # 5. Power Supply (Electricity)
    has_vd_power = vd_df['pc11_vd_power_all'] > 0 # hours per day > 0
    has_td_power = td_df['pc11_td_el_dom'] > 0 # domestic connections > 0
    df.loc[vd_mask, 'Has_Electricity'] = has_vd_power.astype(float)
    df.loc[td_mask, 'Has_Electricity'] = has_td_power.astype(float)
    
    # 6. Cinema / Entertainment
    has_vd_cinema = vd_df['pc11_vd_cine_hall'] > 0
    has_td_cinema = (td_df['pc11_td_cinema_gov'] > 0) | (td_df['pc11_td_cinema_priv'] > 0)
    df.loc[vd_mask, 'Has_Cinema'] = has_vd_cinema.astype(float)
    df.loc[td_mask, 'Has_Cinema'] = has_td_cinema.astype(float)
    
    # Keep only the unified columns and the continuous features
    unified_cols = [
        'pc11_pca_tot_p', 'viirs_annual_mean', 'vcf_mean',
        'Has_Hospital', 'Has_SenSec_School', 'Has_Bank', 
        'Has_Paved_Road', 'Has_Electricity', 'Has_Cinema'
    ]
    df_unified = df[unified_cols].copy()
    
    # Rename continuous for clarity
    df_unified.rename(columns={
        'pc11_pca_tot_p': 'Population',
        'viirs_annual_mean': 'Nightlights',
        'vcf_mean': 'Tree_Cover'
    }, inplace=True)
    
    print(f"Unified dataset shape: {df_unified.shape}")
    
    out_path = os.path.join(out_dir, 'unified_core_features.csv')
    df_unified.to_csv(out_path)
    print(f"Saved to {out_path}")

if __name__ == '__main__':
    main()
