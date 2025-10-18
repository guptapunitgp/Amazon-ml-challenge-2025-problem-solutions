import os, re, gc, pickle, time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
import lightgbm as lgb

DATA_PATH = Path(r"C:/Users/PUNIT/Downloads/68e8d1d70b66d_student_resource/student_resource/dataset")
OUT_DIR = DATA_PATH / "outputs"
OUT_DIR.mkdir(exist_ok=True, parents=True)
print("Saving outputs to:", OUT_DIR.resolve())

RANDOM_SEED = 42
TFIDF_MAX_FEATURES = 12000
TFIDF_NGRAM = (1, 2)
NUM_BOOST_ROUND = 1400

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
    patterns = [
        r'pack of (\d+)', r'(\d+)\s*pack', r'(\d+)\s*pcs',
        r'(\d+)\s*x\s', r'(\d+)[ ]?unit', r'set of (\d+)'
    ]
    for p in patterns:
        m = re.search(p, text)
        if m: return float(m.group(1))
    return 1.0

brands = ['apple','samsung','mi','sony','boat','nike','adidas','amazon','hp','dell','asus',
          'lg','realme','puma','philips','lenovo','canon','oneplus','vivo','oppo']

def detect_brand(s):
    s = str(s).lower()
    for b in brands:
        if b in s: return b
    return "other"

def create_num_features(df):
    df = df.copy()
    df["brand_code"] = df["catalog_content"].apply(detect_brand)
    df["pack_qty"] = df["catalog_content"].apply(extract_pack_quantity)
    df["len"] = df["catalog_content"].str.len()
    df["words"] = df["catalog_content"].apply(lambda x: len(str(x).split()))
    df["digits"] = df["catalog_content"].str.count(r'\d')
    brand_map = {v:i for i,v in enumerate(sorted(set(df["brand_code"])))}
    df["brand_code"] = df["brand_code"].map(brand_map).fillna(0)
    return df[["brand_code","pack_qty","len","words","digits"]].astype(np.float32)


print("Building TF-IDF (12k features, bi-gram)...")
vectorizer = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES,
                             ngram_range=TFIDF_NGRAM,
                             stop_words='english', dtype=np.float32)
vectorizer.fit(pd.concat([train['catalog_content'],
                          test['catalog_content'],
                          sample_test['catalog_content']], axis=0).fillna("").astype(str))

X_train_text = vectorizer.transform(train['catalog_content'])
X_test_text = vectorizer.transform(test['catalog_content'])
X_sample_text = vectorizer.transform(sample_test['catalog_content'])

X_train_num = create_num_features(train)
X_test_num = create_num_features(test)
X_sample_num = create_num_features(sample_test)

scaler = StandardScaler()
scaler.fit(pd.concat([X_train_num, X_test_num, X_sample_num]))
X_train_num = scaler.transform(X_train_num)
X_test_num = scaler.transform(X_test_num)
X_sample_num = scaler.transform(X_sample_num)

X_train = hstack([X_train_text, csr_matrix(X_train_num)])
X_test = hstack([X_test_text, csr_matrix(X_test_num)])
X_sample = hstack([X_sample_text, csr_matrix(X_sample_num)])

y_train = np.log1p(train['price'].clip(lower=1))
print("Shapes:", X_train.shape, X_test.shape, X_sample.shape)


params = {
    'objective': 'regression_l1',
    'metric': 'mae',
    'learning_rate': 0.025,
    'num_leaves': 90,
    'max_depth': 14,
    'feature_fraction': 0.85,
    'bagging_fraction': 0.8,
    'bagging_freq': 4,
    'lambda_l1': 1.5,
    'lambda_l2': 1.0,
    'min_data_in_leaf': 30,
    'verbosity': -1,
    'seed': RANDOM_SEED,
    'n_jobs': -1
}

X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=RANDOM_SEED)
dtrain = lgb.Dataset(X_tr, label=y_tr)
dval = lgb.Dataset(X_val, label=y_val)
callbacks = [lgb.early_stopping(80), lgb.log_evaluation(100)]

print("Training LightGBM...")
start = time.time()
model = lgb.train(params, dtrain, num_boost_round=NUM_BOOST_ROUND,
                  valid_sets=[dtrain, dval], callbacks=callbacks)
print(f"Training complete in {time.time()-start:.1f}s | Best iter: {model.best_iteration}")


pred_val = np.expm1(model.predict(X_val, num_iteration=model.best_iteration))
val_smape = smape(np.expm1(y_val), pred_val)
print(f"Validation SMAPE: {val_smape:.3f}%")


print("\nEvaluating on sample_test_out.csv ...")
pred_sample = np.expm1(model.predict(X_sample, num_iteration=model.best_iteration))
pred_sample = np.maximum(0, pred_sample)
smape_score = smape(sample_test_out["price"].values, pred_sample)
print(f"SAMPLE SMAPE: {smape_score:.3f}% (Goal ≤ 40)")


def save_preds(model, X, ids, path):
    preds = np.expm1(model.predict(X, num_iteration=model.best_iteration))
    preds = np.maximum(0, preds)
    pd.DataFrame({"sample_id": ids, "price": preds}).to_csv(path, index=False)
    print(f"Saved -> {path}")

save_preds(model, X_train, train["sample_id"], OUT_DIR / "train_out.csv")
save_preds(model, X_sample, sample_test["sample_id"], OUT_DIR / "sample_test_out.csv")
save_preds(model, X_test, test["sample_id"], OUT_DIR / "test_out.csv")

print("\n✅ All done! Outputs stored at:", OUT_DIR.resolve())
