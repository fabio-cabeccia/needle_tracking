import pandas as pd
import numpy as np

# Paths to your CSV files
pred_csv = 'results/dlc_likelihoods/left_likelihoods.csv'
gt_csv   = 'results/dlc_likelihoods/gt_left.csv'
def load_xy_coords(csv_path, scale=None):
    """
    Load a DeepLabCut CSV and extract only x,y coords per bodypart.
    If `scale` is provided as (sx, sy), multiply x by sx and y by sy.
    """
    # Read with a 3‑row header: (scorer, bodypart, coords)
    df = pd.read_csv(csv_path, header=[0,1,2], index_col=0)
    # Mask to pick only the 'x' and 'y' columns (level‑2 of the MultiIndex)
    mask = df.columns.get_level_values(2).isin(['x','y'])
    coords = df.loc[:, mask].copy()
    # Build a new 2‑level MultiIndex: (bodypart, coord)
    tuples = list(zip(
        coords.columns.get_level_values(1),
        coords.columns.get_level_values(2),
    ))
    coords.columns = pd.MultiIndex.from_tuples(tuples, names=['bodypart','coord'])
    # Apply scaling if requested
    if scale is not None:
        sx, sy = scale
        # Multiply all x columns by sx, all y columns by sy
        coords.loc[:, (slice(None), 'x')] *= sx
        coords.loc[:, (slice(None), 'y')] *= sy
    return coords

# Scale factors from 448x448 → 960x540
scale_x = 960 / 960
scale_y = 540 / 540

# Load and scale predictions
pred_coords = load_xy_coords(pred_csv, scale=None)
# Load ground-truth (no scaling)
gt_coords   = load_xy_coords(gt_csv, scale=None)

# Inspect
print("Predictions (scaled) head:\n", pred_coords.head(), "\n")
print("Ground truth head:\n", gt_coords.head())

# 1. Ensure they have the same number of columns
assert pred_coords.shape[1] == gt_coords.shape[1], "Different number of keypoint columns!"

# 2. Truncate both to the same number of rows (the shorter length)
n_frames = min(len(pred_coords), len(gt_coords))
pred_trunc = pred_coords.iloc[:n_frames]
gt_trunc   = gt_coords.iloc[:n_frames]

# 3. Convert to NumPy arrays
pred_arr = pred_trunc.to_numpy()   # shape (n_frames, n_keypoints*2)
gt_arr   = gt_trunc.to_numpy()

# 4. Compute per-frame RMSE
#    - (pred_arr - gt_arr)**2 gives squared error per element
#    - np.mean(..., axis=1) averages across all columns for each frame
#    - np.sqrt(...) gives RMSE
mse_per_frame = np.mean((pred_arr - gt_arr)**2, axis=1)
rmse_per_frame = np.sqrt(mse_per_frame)

# 5. Wrap in a Series for easy viewing
rmse_series = pd.Series(rmse_per_frame, 
                        index=pred_trunc.index, 
                        name='frame_rmse')

print("First 5 per‑frame RMSE values:")
print(rmse_series.head())