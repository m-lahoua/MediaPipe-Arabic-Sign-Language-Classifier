import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# =============================================================================
# PROTOCOL 1 — Standard Mixed Evaluation (Baseline)
#
# Both signers' data is pooled together for every class.
# A standard 80/20 stratified split is applied to the combined pool.
# Training AND test sets contain images from both Mohammed and Ayman.
#
# Question answered: "How accurate is the model when trained and tested on
# mixed multi-signer data?"
# =============================================================================

# ── Load combined dataset ────────────────────────────────────────────────────
data_dict  = pickle.load(open('./data/data_combined.pickle', 'rb'))
raw_data   = data_dict['data']
raw_labels = data_dict['labels']
# signer_ids are intentionally ignored in Protocol 1 — all data is pooled

# ── Validate feature vectors ─────────────────────────────────────────────────
clean_data, clean_labels = [], []
for feat, lbl in zip(raw_data, raw_labels):
    if len(feat) == 108:
        clean_data.append(feat)
        clean_labels.append(lbl)
    else:
        print(f"[WARNING] Discarding sample with {len(feat)} features (expected 108)")

if not clean_data:
    print("[ERROR] No valid samples found. Exiting.")
    exit()

data   = np.asarray(clean_data)
labels = np.asarray(clean_labels)

print(f"[Protocol 1 — Mixed]")
print(f"  Total samples : {len(data)}")
print(f"  Classes       : {len(set(labels))}")
print(f"  Feature size  : {data.shape[1]}")
print("="*55)

# ── 80/20 stratified split ───────────────────────────────────────────────────
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels, random_state=42
)
print(f"  Train samples : {len(x_train)}")
print(f"  Test samples  : {len(x_test)}")

# ── Train Random Forest ──────────────────────────────────────────────────────
model = RandomForestClassifier(
    n_estimators=300, max_depth=25, min_samples_split=3,
    min_samples_leaf=1, max_features='sqrt', random_state=42,
    n_jobs=-1, verbose=1
)
print("\n[INFO] Training...")
model.fit(x_train, y_train)

# ── Evaluate ─────────────────────────────────────────────────────────────────
y_pred = model.predict(x_test)
score  = accuracy_score(y_test, y_pred)

print('\n' + '='*55)
print(f'PROTOCOL 1 ACCURACY (Mixed 80/20): {score * 100:.2f}%')
print('='*55)
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

# ── Save model ───────────────────────────────────────────────────────────────
with open('./models/model_protocol1.p', 'wb') as f:
    pickle.dump({'model': model}, f)
print("\n[SUCCESS] Model saved to: ./models/model_protocol1.p")
