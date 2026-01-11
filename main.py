import pickle
from sfm import run_sfm

# Run SFM on dataset
result = run_sfm(dataset_id=2, sift_ratio=0.75, ransac_iters=100, seed=1, visualize=False)
print("SFM completed!")

# Save everything
with open('sfm_result_dataset2.pkl', 'wb') as f:
    pickle.dump(result, f)
print("Results saved to sfm_result_dataset2.pkl")