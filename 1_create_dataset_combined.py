import os
import pickle
import numpy as np
import mediapipe as mp
import cv2

# =============================================================================
# COMBINED DATASET CREATOR
# Reads data from BOTH signers and tags every sample with who collected it.
# Output: data_combined.pickle  →  used by all three training protocol scripts
# =============================================================================

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.3)

# ── Signer data directories ──────────────────────────────────────────────────
SIGNERS = {
    'mohammed': './data/data-mohammed-lahoua',
    'ayman':    './data/data-ayman-hayyani',
}

# ── Helper functions (identical to original pipeline) ────────────────────────
def calculate_distance(p1, p2):
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def calculate_angle(p1, p2, p3):
    v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return np.arccos(np.clip(cos_angle, -1.0, 1.0))

def extract_advanced_features(hand_landmarks):
    """54-feature geometric vector — identical to original script."""
    features = []
    points = [(lm.x, lm.y) for lm in hand_landmarks.landmark]

    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    min_x, min_y = min(x_coords), min(y_coords)
    max_x, max_y = max(x_coords), max(y_coords)

    # 1. Normalized coordinates (42 features)
    for x, y in points:
        features.append((x - min_x) / (max_x - min_x + 1e-6))
        features.append((y - min_y) / (max_y - min_y + 1e-6))

    # 2. Fingertip distances from wrist (5 features)
    wrist = points[0]
    for tip_idx in [4, 8, 12, 16, 20]:
        features.append(calculate_distance(wrist, points[tip_idx]))

    # 3. Joint angles (5 features)
    for p1_idx, p2_idx, p3_idx in [(2,3,4),(6,7,8),(10,11,12),(14,15,16),(18,19,20)]:
        features.append(calculate_angle(points[p1_idx], points[p2_idx], points[p3_idx]))

    # 4. Palm width (1 feature)
    features.append(calculate_distance(points[5], points[17]))

    # 5. Aspect ratio (1 feature)
    hand_width  = max_x - min_x
    hand_height = max_y - min_y
    features.append(hand_width / (hand_height + 1e-6))

    return features  # length = 54

# ── Main processing loop ─────────────────────────────────────────────────────
data        = []   # feature vectors  (108 values each)
labels      = []   # class index as string ("0", "1", ...)
signer_ids  = []   # "mohammed" or "ayman" for every sample

total_processed = 0
total_skipped   = 0

for signer_name, data_dir in SIGNERS.items():
    if not os.path.exists(data_dir):
        print(f"[WARNING] Directory not found: {data_dir} — skipping signer '{signer_name}'")
        continue

    print(f"\n[INFO] Processing signer: {signer_name.upper()}  ({data_dir})")
    signer_processed = 0
    signer_skipped   = 0

    for dir_ in sorted(os.listdir(data_dir), key=lambda x: int(x) if x.isdigit() else x):
        dir_path = os.path.join(data_dir, dir_)
        if not os.path.isdir(dir_path):
            continue

        for img_name in os.listdir(dir_path):
            img_path = os.path.join(dir_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                signer_skipped += 1
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            if results.multi_hand_landmarks:
                data_aux = []
                sorted_hands = sorted(results.multi_hand_landmarks,
                                      key=lambda h: h.landmark[0].x)
                for hand_lm in sorted_hands:
                    data_aux.extend(extract_advanced_features(hand_lm))

                # Pad to 108 if only one hand detected
                if len(data_aux) == 54:
                    data_aux.extend([0.0] * 54)

                if len(data_aux) == 108:
                    data.append(data_aux)
                    labels.append(dir_)
                    signer_ids.append(signer_name)
                    signer_processed += 1
                else:
                    signer_skipped += 1
            else:
                signer_skipped += 1

    print(f"  Processed: {signer_processed}  |  Skipped: {signer_skipped}")
    total_processed += signer_processed
    total_skipped   += signer_skipped

# ── Save combined dataset ────────────────────────────────────────────────────
output_path = './data/data_combined.pickle'
with open(output_path, 'wb') as f:
    pickle.dump({'data': data, 'labels': labels, 'signer_ids': signer_ids}, f)

print(f"\n{'='*55}")
print(f"DONE — Combined dataset saved to: {output_path}")
print(f"  Total samples : {total_processed}")
print(f"  Total skipped : {total_skipped}")
print(f"  Classes       : {len(set(labels))}")
print(f"  Signers       : {set(signer_ids)}")
print(f"{'='*55}")
