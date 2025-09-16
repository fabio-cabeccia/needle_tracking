import numpy as np
import cv2
import quaternion as qt
import time 
import matplotlib.pyplot as plt
import pickle
from scipy.optimize import least_squares

# Path to your dataset file.
pkl_file = 'dataset/static/dist_35mm/dataset_static_35mm.pkl'

# Load dataset
with open(pkl_file, "rb") as f:
    dataset = pickle.load(f)

print("Initial dataset size:", len(dataset))
filtered_dataset = []

# Loop over each entry in the dataset.
for idx, entry in enumerate(dataset):
    # Get the left image (assumed to be stored under 'img')
    left_img = entry['left_img']

    # Display the left image.
    cv2.imshow("Left Image", left_img)
    print(f"Frame {idx+1}/{len(dataset)}: Press 'k' to keep, 'r' to remove.")
    
    # Wait for a key press indefinitely.
    key = cv2.waitKey(0) & 0xFF
    cv2.destroyAllWindows()

    if key == ord('r'):
        print("Removing this frame.")
    else:
        print("Keeping this frame.")
        filtered_dataset.append(entry)

# Save the filtered dataset back to the same PKL file.
with open(pkl_file, "wb") as f:
    pickle.dump(filtered_dataset, f)

print("Finished filtering. New dataset size:", len(filtered_dataset))