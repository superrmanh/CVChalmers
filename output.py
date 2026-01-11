import pickle
from sfm import visualize_sfm

# Load the saved SFM result
with open('sfm_result_dataset2.pkl', 'rb') as f:
    result = pickle.load(f)

print("Loaded SFM result!")
print(f"Number of cameras: {len(result['C_abs'])}")
print(f"Number of valid cameras: {sum(1 for C in result['C_abs'] if C is not None)}")
print(f"Number of 3D points: {result['X_all_world'].shape[1]}")

# Generate and show the visualization
fig, ax = visualize_sfm(result, scale=1.0, point_size=1.0)