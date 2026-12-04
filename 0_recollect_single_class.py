import os
import cv2

# the directory of data samples
DATA_DIR = './data/data-mohammed-lahoua'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# ===== CHANGE THIS TO THE CLASS YOU WANT TO RECOLLECT =====
class_to_collect = 0  # Change this number to recollect different classes
# ===========================================================

dataset_size = 50  # number of samples per class

# Create directory if it doesn't exist
class_dir = os.path.join(DATA_DIR, str(class_to_collect))
if not os.path.exists(class_dir):
    os.makedirs(class_dir)

print(f'='*60)
print(f'Collecting data for class {class_to_collect}')
print(f'This will save {dataset_size} images to: {class_dir}')
print(f'='*60)

# the camera we will be using to collect data samples
cap = cv2.VideoCapture(0)

# Wait for user to get ready
print('\nGet ready to make the sign...')
while True:
    ret, frame = cap.read()
    cv2.putText(frame, f'Class {class_to_collect} - Ready? Press "Q"!', 
                (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f'Will capture {dataset_size} images', 
                (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.imshow('frame', frame)
    if cv2.waitKey(25) == ord('q'):
        break

# Start capturing
counter = 0
print(f'\nCapturing images... Hold your sign steady!')
while counter < dataset_size:
    ret, frame = cap.read()
    
    # Show progress
    progress_text = f'Capturing: {counter + 1}/{dataset_size}'
    cv2.putText(frame, progress_text, (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3, cv2.LINE_AA)
    cv2.imshow('frame', frame)
    cv2.waitKey(25)
    
    # Save image
    img_path = os.path.join(class_dir, f'{counter}.jpg')
    cv2.imwrite(img_path, frame)
    
    counter += 1
    
    # Print progress every 10 images
    if counter % 10 == 0:
        print(f'  Captured {counter}/{dataset_size} images...')

cap.release()
cv2.destroyAllWindows()

print(f'\n{"="*60}')
print(f'✓ Done! Collected {dataset_size} images for class {class_to_collect}')
print(f'  Saved to: {class_dir}')
print(f'{"="*60}')
print('\nNext steps:')
print('1. Run: python 1_create_dataset_advanced.py')
print('2. Run: python 2_train_classifier_advanced.py')
print('3. Run: python 3_inference_classifier_advanced.py')
