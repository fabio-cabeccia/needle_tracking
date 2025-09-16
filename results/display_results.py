import os
import numpy as np

# STATIC

# 35 MM
# - with chord
# trans_errs_chord_35_dynamic = np.load('results/dynamic_tracking/dist_35mm/with_chord/trans_errs.npy')
# trans_errs_pnp_chord_35_dynamic = np.load('results/dynamic_tracking/dist_35mm/with_chord/trans_errs_pnp.npy')
# trans_errs_pcr_chord_35_dynamic = np.load('results/dynamic_tracking/dist_35mm/with_chord/trans_errs_pcr.npy')

# rot_errs_chord_35_dynamic = np.load('results/dynamic_tracking/dist_35mm/with_chord/rot_errs.npy')
# rot_errs_pnp_chord_35_dynamic = np.load('results/dynamic_tracking/dist_35mm/with_chord/rot_errs_pnp.npy')
# rot_errs_pcr_chord_35_dynamic = np.load('results/dynamic_tracking/dist_35mm/with_chord/rot_errs_pcr.npy')

# -without chord
trans_errs_35_dynamic = np.load('results/dynamic_tracking/dist_35mm/dynamic_trans_errs.npy')
trans_errs_pnp_35_dynamic = np.load('results/dynamic_tracking/dist_35mm/dynamic_trans_errs_pnp.npy')
trans_errs_pcr_35_dynamic = np.load('results/dynamic_tracking/dist_35mm/dynamic_trans_errs_pcr.npy')

rot_errs_35_dynamic = np.load('results/dynamic_tracking/dist_35mm/dynamic_rot_errs.npy')
rot_errs_pnp_35_dynamic = np.load('results/dynamic_tracking/dist_35mm/dynamic_rot_errs_pnp.npy')
rot_errs_pcr_35_dynamic = np.load('results/dynamic_tracking/dist_35mm/dynamic_rot_errs_pcr.npy')

# print(f"[35mm, Chord]\nOptimized errors: {np.mean(trans_errs_chord_35_dynamic)*1000:.4f}mm, {np.rad2deg(np.mean(rot_errs_chord_35_dynamic)):.4f}deg")
# print(f"Std:  {np.std(trans_errs_chord_35_dynamic)*1000:.4f}mm, {np.rad2deg(np.std(rot_errs_chord_35_dynamic)):.4f}deg")

# print(f"PnP errors: {np.mean(trans_errs_pnp_chord_35_dynamic)*1000:.4f}mm, {np.rad2deg(np.mean(rot_errs_pnp_chord_35_dynamic)):.4f}deg")
# print(f"Std:  {np.std(trans_errs_pnp_chord_35_dynamic)*1000:.4f}mm, {np.rad2deg(np.std(rot_errs_pnp_chord_35_dynamic)):.4f}deg")

# print(f"PCR errors: {np.mean(trans_errs_pcr_chord_35_dynamic)*1000:.4f}mm, {np.rad2deg(np.mean(rot_errs_pcr_chord_35_dynamic)):.4f}deg")
# print(f"Std:  {np.std(trans_errs_pcr_chord_35_dynamic)*1000:.4f}mm, {np.rad2deg(np.std(rot_errs_pcr_chord_35_dynamic)):.4f}deg")

print(f"[35mm, No-Chord]\nOptimized errors: {np.mean(trans_errs_35_dynamic)*1000:.4f}mm, {np.rad2deg(np.mean(rot_errs_35_dynamic)):.4f}deg")
print(f"Std:  {np.std(trans_errs_35_dynamic)*1000:.4f}mm, {np.rad2deg(np.std(rot_errs_35_dynamic)):.4f}deg")

print(f"PnP errors: {np.mean(trans_errs_pnp_35_dynamic)*1000:.4f}mm, {np.rad2deg(np.mean(rot_errs_pnp_35_dynamic)):.4f}deg")
print(f"Std:  {np.std(trans_errs_pnp_35_dynamic)*1000:.4f}mm, {np.rad2deg(np.std(rot_errs_pnp_35_dynamic)):.4f}deg")

print(f"PCR errors: {np.mean(trans_errs_pcr_35_dynamic)*1000:.4f}mm, {np.rad2deg(np.mean(rot_errs_pcr_35_dynamic))}deg")
print(f"Std:  {np.std(trans_errs_pcr_35_dynamic)*1000:.4f}mm, {np.rad2deg(np.std(rot_errs_pcr_35_dynamic)):.4f}deg")

# 85 MM
# - with chord
# trans_errs_chord_85_dynamic = np.load('results/dynamic_tracking/dist_85mm/with_chord/trans_errs.npy')
# trans_errs_pnp_chord_85_dynamic = np.load('results/dynamic_tracking/dist_85mm/with_chord/trans_errs_pnp.npy')
# trans_errs_pcr_chord_85_dynamic = np.load('results/dynamic_tracking/dist_85mm/with_chord/trans_errs_pcr.npy')

# rot_errs_chord_85_dynamic = np.load('results/dynamic_tracking/dist_85mm/with_chord/rot_errs.npy')
# rot_errs_pnp_chord_85_dynamic = np.load('results/dynamic_tracking/dist_85mm/with_chord/rot_errs_pnp.npy')
# rot_errs_pcr_chord_85_dynamic = np.load('results/dynamic_tracking/dist_85mm/with_chord/rot_errs_pcr.npy')

# print(f"[85mm, Chord]\nOptimized errors: {np.mean(trans_errs_chord_85_dynamic)*1000:.4f}mm, {np.rad2deg(np.mean(rot_errs_chord_85_dynamic)):.4f}deg")
# print(f"Std:  {np.std(trans_errs_chord_85_dynamic)*1000:.4f}mm, {np.rad2deg(np.std(rot_errs_chord_85_dynamic)):.4f}deg")

# print(f"PnP errors: {np.mean(trans_errs_pnp_chord_85_dynamic)*1000:.4f}mm, {np.rad2deg(np.mean(rot_errs_pnp_chord_85_dynamic)):.4f}deg")
# print(f"Std:  {np.std(trans_errs_pnp_chord_85_dynamic)*1000:.4f}mm, {np.rad2deg(np.std(rot_errs_pnp_chord_85_dynamic)):.4f}deg")

# print(f"PCR errors: {np.mean(trans_errs_pcr_chord_85_dynamic)*1000}mm, {np.rad2deg(np.mean(rot_errs_pcr_chord_85_dynamic)):.4f}deg")
# print(f"Std:  {np.std(trans_errs_pcr_chord_85_dynamic)*1000:.4f}mm, {np.rad2deg(np.std(rot_errs_pcr_chord_85_dynamic)):.4f}deg")

# -without chord
trans_errs_85_dynamic = np.load('results/dynamic_tracking/dist_85mm/dynamic_trans_errs.npy')
trans_errs_pnp_85_dynamic = np.load('results/dynamic_tracking/dist_85mm/dynamic_trans_errs_pnp.npy')
trans_errs_pcr_85_dynamic = np.load('results/dynamic_tracking/dist_85mm/dynamic_trans_errs_pcr.npy')

rot_errs_85_dynamic = np.load('results/dynamic_tracking/dist_85mm/dynamic_rot_errs.npy')
rot_errs_pnp_85_dynamic = np.load('results/dynamic_tracking/dist_85mm/dynamic_rot_errs_pnp.npy')
rot_errs_pcr_85_dynamic = np.load('results/dynamic_tracking/dist_85mm/dynamic_rot_errs_pcr.npy')



print(f"[85mm, No-Chord]\nOptimized errors: {np.mean(trans_errs_85_dynamic)*1000:.4f}mm, {np.rad2deg(np.mean(rot_errs_85_dynamic)):.4f}deg")
print(f"Std:  {np.std(trans_errs_85_dynamic)*1000:.4f}mm, {np.rad2deg(np.std(rot_errs_85_dynamic)):.4f}deg")

print(f"PnP errors: {np.mean(trans_errs_pnp_85_dynamic)*1000:.4f}mm, {np.rad2deg(np.mean(rot_errs_pnp_85_dynamic)):.4f}deg")
print(f"Std:  {np.std(trans_errs_pnp_85_dynamic)*1000:.4f}mm, {np.rad2deg(np.std(rot_errs_pnp_85_dynamic)):.4f}deg")

print(f"PCR errors: {np.mean(trans_errs_pcr_85_dynamic)*1000:.4f}mm, {np.rad2deg(np.mean(rot_errs_pcr_85_dynamic)):.4f}deg")
print(f"Std:  {np.std(trans_errs_pcr_85_dynamic)*1000:.4f}mm, {np.rad2deg(np.std(rot_errs_pcr_85_dynamic)):.4f}deg")




