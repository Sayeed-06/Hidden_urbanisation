import os
import shutil
import sqlite3
import pandas as pd
import time

print("Loading data...")
# Load the datasets
scores_df = pd.read_csv('ml_hierarchical_scores.csv')
infra_df = pd.read_csv('unified_core_features.csv')
demo_df = pd.read_csv(r'C:\Users\SAYEED\Documents\Neer\shrug-pca11-csv\pc11_pca_clean_shrid.csv', low_memory=False)

# Convert strings to numeric
for df in [infra_df, demo_df]:
    for col in df.columns:
        if df[col].dtype == 'object' and col != 'shrid2':
            df[col] = pd.to_numeric(df[col], errors='coerce')

# Harmonize demographic features
print("Harmonizing demographics...")
demo_df['pct_main_ot_p'] = (demo_df['pc11_pca_main_ot_p'] / demo_df['pc11_pca_tot_p'].replace(0, 1)) * 100
demo_df['pct_p_lit'] = (demo_df['pc11_pca_p_lit'] / demo_df['pc11_pca_tot_p'].replace(0, 1)) * 100
demo_df['pct_main_cl_p'] = (demo_df['pc11_pca_main_cl_p'] / demo_df['pc11_pca_tot_p'].replace(0, 1)) * 100
demo_df['pct_tot_work_p'] = (demo_df['pc11_pca_tot_work_p'] / demo_df['pc11_pca_tot_p'].replace(0, 1)) * 100
demo_df['pct_margwork_p'] = (demo_df['pc11_pca_margwork_p'] / demo_df['pc11_pca_tot_p'].replace(0, 1)) * 100

# Merge all
merged = pd.merge(scores_df, infra_df, on='shrid2', how='left')
merged = pd.merge(merged, demo_df, on='shrid2', how='left')

# Keep only the final columns
features = [
    'shrid2', 'ML_Hierarchical_Score', 'Is_Town',
    'Log_Population', 'Has_Hospital', 'Has_SenSec_School', 'Has_Paved_Road', 'Has_Electricity',
    'pct_main_cl_p', 'pct_tot_work_p', 'pct_margwork_p',
    'Has_Bank', 'pct_main_ot_p', 'Log_Nightlights', 'pct_p_lit'
]
# For missing infra columns from merge: (Log_Pop and Log_Nightlights were in the pipeline)
import numpy as np
merged['Log_Population'] = np.log10(merged['Population'] + 1)
merged['Log_Nightlights'] = np.log10(merged['Nightlights'] + 1)

final_df = merged[features].copy()

# Fill NaNs with 0
final_df = final_df.fillna(0)

print(f"Prepared {len(final_df)} rows for export.")

# Copy GPKG
source_gpkg = r'C:\Users\SAYEED\Documents\Neer\india_master.gpkg'
target_gpkg = r'C:\Users\SAYEED\Documents\Codex\2026-07-15\mal\outputs\india_ml_scores.gpkg'

if not os.path.exists(target_gpkg):
    print("Copying 1.8GB GPKG... this may take a minute.")
    shutil.copy2(source_gpkg, target_gpkg)
else:
    print("Target GPKG already exists, updating it in place...")

print("Connecting to SQLite...")
# Write final_df to a temporary SQLite db
temp_db = 'temp_ml_data.db'
if os.path.exists(temp_db):
    os.remove(temp_db)
    
conn_temp = sqlite3.connect(temp_db)
final_df.to_sql('ml_data', conn_temp, index=False)
conn_temp.execute('CREATE INDEX idx_ml_data_shrid2 ON ml_data(shrid2);')
conn_temp.close()

# Update GPKG
print("Updating GPKG with new columns...")
conn = sqlite3.connect(target_gpkg)
conn.execute(f"ATTACH DATABASE '{temp_db}' AS temp_db;")

cursor = conn.cursor()
# Check existing columns
cursor.execute("PRAGMA table_info('india_master')")
existing_cols = [r[1] for r in cursor.fetchall()]

# Add columns
for col in features:
    if col != 'shrid2' and col not in existing_cols:
        print(f"Adding column {col}...")
        cursor.execute(f"ALTER TABLE india_master ADD COLUMN {col} REAL;")

# Drop problematic triggers
print("Temporarily dropping update triggers...")
cursor.execute("DROP TRIGGER IF EXISTS rtree_india_master_geom_update4;")
cursor.execute("DROP TRIGGER IF EXISTS rtree_india_master_geom_update5;")

print("Running bulk update... this may take a few minutes.")
start_t = time.time()

# Single massive update using SQLite UPDATE FROM (requires SQLite 3.33+)
try:
    set_clause = ", ".join([f"{col} = temp_db.ml_data.{col}" for col in features if col != 'shrid2'])
    sql = f"UPDATE india_master SET {set_clause} FROM temp_db.ml_data WHERE india_master.shrid2 = temp_db.ml_data.shrid2;"
    cursor.execute(sql)
except sqlite3.OperationalError:
    print("UPDATE FROM not supported, falling back to correlated subqueries... this will take longer.")
    for col in features:
        if col != 'shrid2':
            cursor.execute(f"UPDATE india_master SET {col} = (SELECT {col} FROM temp_db.ml_data WHERE temp_db.ml_data.shrid2 = india_master.shrid2);")

print("Recreating triggers...")
cursor.execute("""
CREATE TRIGGER "rtree_india_master_geom_update5" AFTER UPDATE ON "india_master" WHEN OLD."fid" != NEW."fid" AND (NEW."geom" NOTNULL AND NOT ST_IsEmpty(NEW."geom")) BEGIN DELETE FROM "rtree_india_master_geom" WHERE id = OLD."fid"; INSERT OR REPLACE INTO "rtree_india_master_geom" VALUES (NEW."fid",ST_MinX(NEW."geom"), ST_MaxX(NEW."geom"),ST_MinY(NEW."geom"), ST_MaxY(NEW."geom")); END
""")
cursor.execute("""
CREATE TRIGGER "rtree_india_master_geom_update4" AFTER UPDATE ON "india_master" WHEN OLD."fid" != NEW."fid" AND (NEW."geom" ISNULL OR ST_IsEmpty(NEW."geom")) BEGIN DELETE FROM "rtree_india_master_geom" WHERE id IN (OLD."fid", NEW."fid"); END
""")

conn.commit()
conn.close()

if os.path.exists(temp_db):
    os.remove(temp_db)

print(f"GPKG successfully created at: {target_gpkg}")
print(f"Time taken: {time.time() - start_t:.1f} seconds")
