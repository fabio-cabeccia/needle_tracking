import os
import numpy as np
import matplotlib.pyplot as plt

# 1) Paths to your error files
base = 'results/static_tracking/dist_85mm'
rot_with_chord_path     = os.path.join(base, 'with_chord',    'rot_errs.npy')
trans_with_chord_path   = os.path.join(base, 'with_chord',    'trans_errs.npy')
rot_without_chord_path  = os.path.join(base, 'without_chord', 'rot_errs.npy')
trans_without_chord_path= os.path.join(base, 'without_chord', 'trans_errs.npy')

# 2) Load the numpy arrays
rot_with_chord    = np.load(rot_with_chord_path)
trans_with_chord  = np.load(trans_with_chord_path)
rot_without_chord = np.load(rot_without_chord_path)
trans_without_chord = np.load(trans_without_chord_path)

# 3) Convert units
trans_with_chord_mm    = trans_with_chord * 1000.0
trans_without_chord_mm = trans_without_chord * 1000.0

rot_with_chord_deg    = np.degrees(rot_with_chord)
rot_without_chord_deg = np.degrees(rot_without_chord)

# 4) Compute means
mean_t_with    = np.mean(trans_with_chord_mm)
mean_t_without = np.mean(trans_without_chord_mm)

mean_r_with    = np.mean(rot_with_chord_deg)
mean_r_without = np.mean(rot_without_chord_deg)

# 5) Prepare output directory
out_dir = 'figures/plots'
os.makedirs(out_dir, exist_ok=True)

# 6) Translation error plot (mm) + mean lines
plt.figure(figsize=(8, 4))
plt.plot(trans_with_chord_mm,    label='reprojection + chord residuals', color='blue')
plt.plot(trans_without_chord_mm, label='reprojection residuals',           color='orange')
# mean lines
plt.axhline(mean_t_with,    color='blue',   linestyle='--',
            label=f'mean reproj+chord ({mean_t_with:.1f} mm)')
plt.axhline(mean_t_without, color='orange', linestyle='--',
            label=f'mean reproj only ({mean_t_without:.1f} mm)')
plt.xlabel('Frame Index')
plt.ylabel('Translation Error (mm)')
plt.title('Static Translation Error Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, 'trans_errors_static.svg'), format='svg')
plt.close()

# 7) Rotation error plot (deg) + mean lines
plt.figure(figsize=(8, 4))
plt.plot(rot_with_chord_deg,    label='reprojection + chord residuals', color='blue')
plt.plot(rot_without_chord_deg, label='reprojection residuals',           color='orange')
# mean lines
plt.axhline(mean_r_with,    color='blue',   linestyle='--',
            label=f'mean reproj+chord ({mean_r_with:.2f}°)')
plt.axhline(mean_r_without, color='orange', linestyle='--',
            label=f'mean reproj only ({mean_r_without:.2f}°)')
plt.xlabel('Frame Index')
plt.ylabel('Rotation Error (deg)')
plt.title('Static Rotation Error Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, 'rot_errors_static.svg'), format='svg')
plt.close()
