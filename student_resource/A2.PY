import os, re, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack, csr_matrix
import lightgbm as lgb

DATA_PATH = Path(r"C:/Users/PUNIT/Downloads/68e8d1d70b66d_student_resource/student_resource/dataset")
OUT_DIR = DATA_PATH / "outputs"
OUT_DIR.mkdir(exist_ok=True, parents=True)
print("Saving outputs to:", OUT_DIR.resolve())

RANDOM_SEED = 42
TFIDF_MAX_FEATURES = 12000
TFIDF_NGRAM = (1, 2)
SVD_COMPONENTS = 300
TEST_SIZE = 0.15

train = pd.read_csv(DATA_PATH / "train.csv")
test = pd.read_csv(DATA_PATH / "test.csv")
sample_test = pd.read_csv(DATA_PATH / "sample_test.csv")
sample_test_out = pd.read_csv(DATA_PATH / "sample_test_out.csv")

print(f"Train:{train.shape}  Test:{test.shape}  Sample:{sample_test.shape}")

def smape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom[denom == 0] = 1.0
    return 100 * np.mean(np.abs(y_true - y_pred) / denom)

def extract_pack_quantity(text):
    text = str(text).lower()
    patterns = [r'pack of (\d+)', r'(\d+)\s*pack', r'(\d+)\s*pcs',
                r'(\d+)\s*x\s', r'(\d+)[ ]?unit', r'set of (\d+)']
    for p in patterns:
        m = re.search(p, text)
        if m:
            try:
                return float(m.group(1))
            except:
                pass
    return 1.0

brands = [
    'apple','samsung','mi','sony','boat','nike','adidas','amazon',
    'hp','dell','asus','lg','realme','puma','philips','lenovo',
    'canon','oneplus','vivo','oppo'
]

def detect_brand(s):
    s = str(s).lower()
    for b in brands:
        if b in s:
            return b
    return "other"

for df in [train, test, sample_test]:
    df['brand'] = df['catalog_content'].apply(detect_brand)
    df['pack_qty'] = df['catalog_content'].apply(extract_pack_quantity)
    df['len'] = df['catalog_content'].str.len()
    df['words'] = df['catalog_content'].apply(lambda x: len(str(x).split()))
    df['digits'] = df['catalog_content'].str.count(r'\d')

brand_stats = train.groupby('brand')['price'].agg(['mean', 'count'])
brand_stats.columns = ['brand_mean', 'brand_count']

train = train.merge(brand_stats, how='left', left_on='brand', right_index=True)
test = test.merge(brand_stats, how='left', left_on='brand', right_index=True)
sample_test = sample_test.merge(brand_stats, how='left', left_on='brand', right_index=True)

for df in [train, test, sample_test]:
    df['brand_mean'] = df['brand_mean'].fillna(train['price'].median())
    df['brand_count'] = df['brand_count'].fillna(0)

print("Building TF-IDF features...")
vectorizer = TfidfVectorizer(
    max_features=TFIDF_MAX_FEATURES,
    ngram_range=TFIDF_NGRAM,
    stop_words='english',
    dtype=np.float32
)
vectorizer.fit(pd.concat([
    train['catalog_content'],
    test['catalog_content'],
    sample_test['catalog_content']
], axis=0).fillna(""))

X_train_text = vectorizer.transform(train['catalog_content'])
X_test_text = vectorizer.transform(test['catalog_content'])
X_sample_text = vectorizer.transform(sample_test['catalog_content'])
print("TF-IDF shapes:", X_train_text.shape, X_test_text.shape, X_sample_text.shape)

num_cols = ['brand_mean','brand_count','pack_qty','len','words','digits']
X_train_num = train[num_cols].values
X_test_num = test[num_cols].values
X_sample_num = sample_test[num_cols].values

scaler = StandardScaler()
scaler.fit(np.vstack([X_train_num, X_test_num, X_sample_num]))
X_train_num = scaler.transform(X_train_num)
X_test_num = scaler.transform(X_test_num)
X_sample_num = scaler.transform(X_sample_num)

X_train = hstack([X_train_text, csr_matrix(X_train_num)])
X_test = hstack([X_test_text, csr_matrix(X_test_num)])
X_sample = hstack([X_sample_text, csr_matrix(X_sample_num)])

y_train = np.log1p(train['price'].clip(upper=train['price'].quantile(0.995)))

X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=TEST_SIZE, random_state=RANDOM_SEED)

params = {
    'objective': 'regression_l1',
    'metric': 'mae',
    'learning_rate': 0.025,
    'num_leaves': 80,
    'max_depth': 14,
    'feature_fraction': 0.85,
    'bagging_fraction': 0.8,
    'bagging_freq': 4,
    'lambda_l1': 1.2,
    'lambda_l2': 1.0,
    'min_data_in_leaf': 25,
    'verbosity': -1,
    'seed': RANDOM_SEED,
    'n_jobs': -1
}

print("Training LightGBM...")
dtrain = lgb.Dataset(X_tr, label=y_tr)
dval = lgb.Dataset(X_val, label=y_val)
model_lgb = lgb.train(
    params, dtrain,
    valid_sets=[dval],
    num_boost_round=1400,
    callbacks=[lgb.early_stopping(80), lgb.log_evaluation(100)]
)
print("LightGBM done. Best iteration:", model_lgb.best_iteration)

print("Training SVD + Ridge...")
svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=RANDOM_SEED)
X_train_svd = svd.fit_transform(X_train_text)
X_test_svd = svd.transform(X_test_text)
X_sample_svd = svd.transform(X_sample_text)

X_train_ridge = np.hstack([X_train_svd, X_train_num])
ridge = Ridge(alpha=1.0, random_state=RANDOM_SEED)
ridge.fit(X_train_ridge, np.expm1(y_train))

pred_val_lgb = np.expm1(model_lgb.predict(X_val, num_iteration=model_lgb.best_iteration))
val_smape = smape(np.expm1(y_val), pred_val_lgb)
print(f"Validation SMAPE (LGB): {val_smape:.3f}%")

w_lgb, w_ridge = 0.6, 0.4

print("\nEvaluating on sample_test...")
X_sample_ridge = np.hstack([X_sample_svd, X_sample_num])
pred_sample_lgb = np.expm1(model_lgb.predict(X_sample, num_iteration=model_lgb.best_iteration))
pred_sample_ridge = ridge.predict(X_sample_ridge)
pred_sample = np.maximum(0, w_lgb * pred_sample_lgb + w_ridge * pred_sample_ridge)
smape_sample = smape(sample_test_out['price'], pred_sample)
print(f"SAMPLE TEST SMAPE: {smape_sample:.3f}%")

print("\nGenerating final predictions...")
X_test_ridge = np.hstack([X_test_svd, X_test_num])
pred_test_lgb = np.expm1(model_lgb.predict(X_test, num_iteration=model_lgb.best_iteration))
pred_test_ridge = ridge.predict(X_test_ridge)
pred_test = np.maximum(0, w_lgb * pred_test_lgb + w_ridge * pred_test_ridge)

pd.DataFrame({'sample_id': test['sample_id'], 'price': pred_test}).to_csv(OUT_DIR / 'test_out.csv', index=False)
pd.DataFrame({'sample_id': sample_test['sample_id'], 'price': pred_sample}).to_csv(OUT_DIR / 'sample_test_out.csv', index=False)

print("\n✅ Done.")
print(f"Final SAMPLE SMAPE: {smape_sample:.3f}%")
print("Outputs saved in:", OUT_DIR.resolve())
