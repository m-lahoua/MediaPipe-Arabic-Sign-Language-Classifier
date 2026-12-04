import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# =============================================================================
# PROTOCOL 3 — Custom Cross-Person Protocol (Recommended)
#
# One model is trained on ALL 45 classes, but the data source alternates:
#   - Classes  0–21 (first half) : Training from Mohammed, Test from Ayman
#   - Classes 22–44 (second half): Training from Ayman,    Test from Mohammed
#
# For EVERY class, the test samples come from the signer who did NOT provide
# the training data for that class.
# One model, one test run, one accuracy score.
# =============================================================================

# ── Load combined dataset ────────────────────────────────────────────────────
data_dict   = pickle.load(open('./data/data_combined.pickle', 'rb'))
raw_data    = data_dict['data']
raw_labels  = data_dict['labels']
raw_signers = data_dict['signer_ids']

# ── Determine sorted class list ───────────────────────────────────────────────
all_classes = sorted(set(raw_labels), key=lambda x: int(x) if x.isdigit() else x)
num_classes = len(all_classes)
split_idx   = num_classes // 2   # midpoint: first half vs second half

# Classes where Mohammed trains and Ayman tests
mohammed_trains = set(all_classes[:split_idx])   # classes 0 .. split_idx-1
# Classes where Ayman trains and Mohammed tests
ayman_trains    = set(all_classes[split_idx:])    # classes split_idx .. end

print("[Protocol 3 — Custom Cross-Person]")
print(f"  Total classes        : {num_classes}")
print(f"  Mohammed trains on   : classes {all_classes[0]} – {all_classes[split_idx-1]}  ({split_idx} classes)")
print(f"  Ayman trains on      : classes {all_classes[split_idx]} – {all_classes[-1]}  ({num_classes - split_idx} classes)")
print("="*55)

# ── Build training and test sets ─────────────────────────────────────────────
x_train, y_train = [], []
x_test,  y_test  = [], []
skipped = 0

for feat, lbl, signer in zip(raw_data, raw_labels, raw_signers):
    if len(feat) != 108:
        skipped += 1
        continue

    if lbl in mohammed_trains:
        # Mohammed's samples → training; Ayman's samples → test
        if signer == 'mohammed':
            x_train.append(feat);  y_train.append(lbl)
        elif signer == 'ayman':
            x_test.append(feat);   y_test.append(lbl)

    elif lbl in ayman_trains:
        # Ayman's samples → training; Mohammed's samples → test
        if signer == 'ayman':
            x_train.append(feat);  y_train.append(lbl)
        elif signer == 'mohammed':
            x_test.append(feat);   y_test.append(lbl)

x_train = np.asarray(x_train)
y_train = np.asarray(y_train)
x_test  = np.asarray(x_test)
y_test  = np.asarray(y_test)

print(f"  Training samples  : {len(x_train)}")
print(f"  Test samples      : {len(x_test)}")
print(f"  Skipped (bad feat): {skipped}")

if len(x_train) == 0 or len(x_test) == 0:
    print("[ERROR] Empty train or test set — check that both signer folders have data.")
    exit()

# ── Verify every class appears in both train and test ────────────────────────
train_classes = set(y_train)
test_classes  = set(y_test)
missing_in_test  = train_classes - test_classes
missing_in_train = test_classes  - train_classes
if missing_in_test:
    print(f"[WARNING] These classes have NO test samples: {sorted(missing_in_test)}")
if missing_in_train:
    print(f"[WARNING] These classes have NO training samples: {sorted(missing_in_train)}")

# ── Train ONE Random Forest on all 45 classes ────────────────────────────────
model = RandomForestClassifier(
    n_estimators=300, max_depth=25, min_samples_split=3,
    min_samples_leaf=1, max_features='sqrt', random_state=42,
    n_jobs=-1, verbose=1
)
print("\n[INFO] Training one model on all 45 classes (mixed sources)...")
model.fit(x_train, y_train)

# ── Evaluate ─────────────────────────────────────────────────────────────────
y_pred = model.predict(x_test)
score  = accuracy_score(y_test, y_pred)

print('\n' + '='*55)
print(f'PROTOCOL 3 ACCURACY (Custom Cross-Person): {score * 100:.2f}%')
print('='*55)
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

# ── Save model ───────────────────────────────────────────────────────────────
with open('./models/model_protocol3.p', 'wb') as f:
    pickle.dump({'model': model}, f)
print("\n[SUCCESS] Model saved to: ./models/model_protocol3.p")
