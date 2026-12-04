import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# =============================================================================
# PROTOCOL 2 — Leave-One-Subject-Out (LOSO)
#
# Run 1: Train on ALL Mohammed's data → Test on ALL Ayman's data
# Run 2: Train on ALL Ayman's data   → Test on ALL Mohammed's data
# Final accuracy = average of both runs.
#
# This is the STRICTEST evaluation: the test signer is completely unseen
# during training for all 45 classes.
# =============================================================================

# ── Load combined dataset ────────────────────────────────────────────────────
data_dict  = pickle.load(open('./data/data_combined.pickle', 'rb'))
raw_data   = data_dict['data']
raw_labels = data_dict['labels']
raw_signers = data_dict['signer_ids']

# ── Validate & split by signer ───────────────────────────────────────────────
mohammed_data, mohammed_labels = [], []
ayman_data,    ayman_labels    = [], []

for feat, lbl, signer in zip(raw_data, raw_labels, raw_signers):
    if len(feat) != 108:
        continue
    if signer == 'mohammed':
        mohammed_data.append(feat);   mohammed_labels.append(lbl)
    elif signer == 'ayman':
        ayman_data.append(feat);      ayman_labels.append(lbl)

mohammed_data   = np.asarray(mohammed_data)
mohammed_labels = np.asarray(mohammed_labels)
ayman_data      = np.asarray(ayman_data)
ayman_labels    = np.asarray(ayman_labels)

print("[Protocol 2 — Leave-One-Subject-Out (LOSO)]")
print(f"  Mohammed samples : {len(mohammed_data)}")
print(f"  Ayman samples    : {len(ayman_data)}")
print("="*55)

def train_and_evaluate(x_train, y_train, x_test, y_test, run_label):
    """Train a fresh Random Forest and evaluate it."""
    model = RandomForestClassifier(
        n_estimators=300, max_depth=25, min_samples_split=3,
        min_samples_leaf=1, max_features='sqrt', random_state=42,
        n_jobs=-1, verbose=0
    )
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    score  = accuracy_score(y_test, y_pred)

    print(f"\n{'='*55}")
    print(f"  {run_label}")
    print(f"  Train: {len(x_train)} samples  |  Test: {len(x_test)} samples")
    print(f"  ACCURACY: {score * 100:.2f}%")
    print(f"{'='*55}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred))

    return model, score

# ── Run 1: Train Mohammed → Test Ayman ───────────────────────────────────────
print("\n[RUN 1] Training on Mohammed's data, testing on Ayman's data...")
model_run1, score_run1 = train_and_evaluate(
    mohammed_data, mohammed_labels,
    ayman_data,    ayman_labels,
    "Run 1: Train=Mohammed  |  Test=Ayman"
)

# ── Run 2: Train Ayman → Test Mohammed ───────────────────────────────────────
print("\n[RUN 2] Training on Ayman's data, testing on Mohammed's data...")
model_run2, score_run2 = train_and_evaluate(
    ayman_data,    ayman_labels,
    mohammed_data, mohammed_labels,
    "Run 2: Train=Ayman  |  Test=Mohammed"
)

# ── Final LOSO result ────────────────────────────────────────────────────────
avg_score = (score_run1 + score_run2) / 2
print(f"\n{'='*55}")
print(f"  Run 1 Accuracy : {score_run1 * 100:.2f}%")
print(f"  Run 2 Accuracy : {score_run2 * 100:.2f}%")
print(f"  LOSO AVERAGE   : {avg_score * 100:.2f}%")
print(f"{'='*55}")

# ── Save both models ─────────────────────────────────────────────────────────
# Run 1 model (trained on Mohammed) is more useful for deployment
# since Mohammed's environment may be the reference for inference
with open('./models/model_protocol2_run1.p', 'wb') as f:
    pickle.dump({'model': model_run1}, f)
with open('./models/model_protocol2_run2.p', 'wb') as f:
    pickle.dump({'model': model_run2}, f)

print("\n[SUCCESS] Models saved:")
print("  ./models/model_protocol2_run1.p  (trained on Mohammed, tested on Ayman)")
print("  ./models/model_protocol2_run2.p  (trained on Ayman, tested on Mohammed)")
