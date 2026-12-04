import os
import cv2

# the directory of data samples
DATA_DIR = './data/data-name-familyname'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

number_of_classes = 45 #number of data classes
dataset_size = 50 #number of samples per class


# Open the default webcam (index 0).
cap = cv2.VideoCapture(0)

# Iterate through every class (from 0 to 44) to collect data sequentially.
for j in range(number_of_classes):
    # Create a specific sub-folder for the current class if it doesn't exist
    if not os.path.exists(os.path.join(DATA_DIR, str(j))):
        os.makedirs(os.path.join(DATA_DIR, str(j)))

    print('Collecting data for class {}'.format(j))

    # This loop keeps the camera feed open but DOES NOT record yet.
    # It gives the user time to position their hand correctly for the specific sign.
    # The recording only starts when the user presses "Q".
    done = False
    while True:
        ret, frame = cap.read()
        cv2.putText(frame, 'Ready? Press "Q" ! :)', (100, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3,
                    cv2.LINE_AA)
        cv2.imshow('frame', frame)
        if cv2.waitKey(25) == ord('q'):
            break

    counter = 0
    while counter < dataset_size:
        ret, frame = cap.read()
        cv2.imshow('frame', frame)
        cv2.waitKey(25) # Small delay to allow slight hand movement between frames
        cv2.imwrite(os.path.join(DATA_DIR, str(j), '{}.jpg'.format(counter)), frame)

        counter += 1

# Release the camera resource and close all OpenCV windows.
cap.release()
cv2.destroyAllWindows()
