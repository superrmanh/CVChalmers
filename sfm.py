#1
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from functions import (
    load_and_gray, compute_sift, match_descriptors, matches_to_homogeneous_points,
    estimate_relative_pose_E_only, chain_absolute_rotations,
    triangulate_inlier_points_from_pair, rotate_points_to_world,
    match_2d_to_3d_descriptors, normalize,triangulate_3D_point_DLT, estimate_T_2pt_ransac,
    camera_center_from_RT, filter_bad_points
)
from data_2025.project_helpers import get_dataset_info


def visualize_sfm(result, scale=1.0, point_size=1.0, show_orientations=True):
    """
    Visualize Structure from Motion results.
    
    Args:
        result: Dictionary returned from run_sfm() containing:
            - C_abs: List of camera centers (some may be None)
            - R_abs: List of absolute rotation matrices
            - X_all_world: 3D point cloud (3 x N array) or X0_world as fallback
        scale: Scale factor for camera orientation arrows
        point_size: Size of 3D points in scatter plot
        show_orientations: Whether to show camera orientation arrows
    """
    C_abs = result['C_abs']
    R_abs = result['R_abs']
    # Try X_all_world first, fallback to X0_world if not available
    X_all_world = result.get('X_all_world', result.get('X0_world', np.zeros((3, 0))))
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot 3D point cloud
    if X_all_world.size > 0 and X_all_world.shape[0] == 3 and X_all_world.shape[1] > 0:
        ax.scatter(X_all_world[0, :], X_all_world[1, :], X_all_world[2, :], 
                  c='blue', s=point_size*0.4, alpha=0.6, label='3D Points')
    
    # Plot camera centers and orientations
    valid_cameras = []
    for i, (C, R) in enumerate(zip(C_abs, R_abs)):
        if C is not None and R is not None:
            valid_cameras.append(i)
            # Plot camera center
            ax.scatter(C[0], C[1], C[2], c='red', s=100, marker='o', 
                      label='Camera' if i == valid_cameras[0] else '')
            
            # Plot camera orientation (principal axis - third column of R)
            # Plot camera orientation (principal axis - camera forward direction in world coordinates)
            if show_orientations:
                # R is world→camera, so camera forward [0,0,1] in camera frame = R.T @ [0,0,1] in world
                forward_world = R.T @ np.array([0.0, 0.0, 1.0])
                direction = forward_world * scale
                ax.quiver(C[0], C[1], C[2], 
                         direction[0], direction[1], direction[2],
                         color='green', arrow_length_ratio=0.3, linewidth=2,
                         label='Camera Orientation' if i == valid_cameras[0] else '')
    
    # Set labels and title
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('Structure from Motion Reconstruction\n(Cameras: Red, Points: Blue, Orientations: Green)')
    
    # Set equal aspect ratio for better visualization
    all_points_list = []
    if X_all_world.size > 0 and X_all_world.shape[0] == 3 and X_all_world.shape[1] > 0:
        all_points_list.append(X_all_world)
    valid_cam_centers = np.array([C for C in C_abs if C is not None])
    if len(valid_cam_centers) > 0:
        all_points_list.append(valid_cam_centers.T)
    
    if len(all_points_list) > 0:
        all_points = np.hstack(all_points_list)
        max_range = np.array([all_points[0].max() - all_points[0].min(),
                             all_points[1].max() - all_points[1].min(),
                             all_points[2].max() - all_points[2].min()]).max() / 3
        if max_range > 0:
            mid_x = (all_points[0].max() + all_points[0].min()) * 0.5
            mid_y = (all_points[1].max() + all_points[1].min()) * 0.5
            mid_z = (all_points[2].max() + all_points[2].min()) * 0.5
            ax.set_xlim(mid_x - max_range, mid_x + max_range)
            ax.set_ylim(mid_y - max_range, mid_y + max_range)
            ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    ax.legend()
    plt.tight_layout()
    plt.show()
    return fig, ax


def run_sfm(dataset_id, sift_ratio=0.75, ransac_iters=2000, seed=1, min_matches_for_pose=100, visualize=True, scale=1.0, point_size=1.0):
    """
    Run Structure from Motion pipeline on a dataset.
    
    Args:
        dataset_id: Dataset number (1-9)
        sift_ratio: Ratio threshold for SIFT matching (default: 0.75)
        ransac_iters: Number of RANSAC iterations (default: 2000)
        seed: Random seed for reproducibility (default: 1)
        min_matches_for_pose: Minimum matches required for pose estimation (default: 50)
        visualize: Whether to automatically visualize results (default: True)
        scale: Scale factor for camera orientation arrows in visualization (default: 1.0)
        point_size: Size of 3D points in visualization (default: 1.0)
    
    Returns:
        Dictionary containing:
            - K: Camera calibration matrix
            - img_names: List of image paths
            - init_pair: Initial image pair indices
            - pixel_threshold: Pixel inlier threshold
            - R_rel: List of relative rotation matrices
            - t_rel: List of relative translation vectors
            - rel_inliers: List of inlier masks for relative poses
            - R_abs: List of absolute rotation matrices
            - T_abs: List of absolute translation vectors
            - C_abs: List of camera centers
            - X0_world: Initial 3D points in world coordinates
            - des_X0: Descriptors for initial 3D points
            - R12_init: Relative rotation for initial pair
            - t12_init: Relative translation for initial pair
            - X_all_world: All 3D points in world coordinates
            - des_all: Descriptors for all 3D points
    """
    np.random.seed(seed)
    K, img_names, init_pair, px_thr = get_dataset_info(dataset_id)
    img_names = [os.path.join('data_2025', name) for name in img_names]    
    
    n = len(img_names)

    # 2.1 Match features between consecutive images
    sift = cv2.SIFT_create()
    kps, dess = zip(*[compute_sift(load_and_gray(p)[1], sift=sift) for p in img_names])

    # 2.2 Robustly estimate relative pose (R, T) between consecutive images
    R_rel, t_rel, rel_inl = [], [], []
    for i in range(n - 1):
        m = match_descriptors(dess[i], dess[i + 1], ratio=sift_ratio)
        x1, x2 = matches_to_homogeneous_points(kps[i], kps[i + 1], m)
        R, t, inl = estimate_relative_pose_E_only(x1, x2, K, px_thr, iters=ransac_iters, seed=seed + i)
        R_rel.append(R); t_rel.append(t); rel_inl.append(inl)

    # 3. Upgrade relative rotations to absolute rotations
    R_abs = chain_absolute_rotations(R_rel)

    # 4. Initial 3D reconstruction
    i1, i2 = init_pair
    m12 = match_descriptors(dess[i1], dess[i2], ratio=sift_ratio)
    x1p, x2p = matches_to_homogeneous_points(kps[i1], kps[i2], m12)
    R12, t12, inl12 = estimate_relative_pose_E_only(x1p, x2p, K, px_thr, iters=ransac_iters, seed=seed + 1000)

    # 4.3 Triangulate initial 3D points
    X0w = rotate_points_to_world(triangulate_inlier_points_from_pair(x1p, x2p, K, R12, t12, inl12), R_abs[i1])

    # 4.5 Store descriptors
    inl_m12 = [mm for mm, ok in zip(m12, inl12) if ok]
    des_X0 = np.array([dess[i1][mm.queryIdx] for mm in inl_m12], dtype=np.float32)

    # 5. Camera translation estimation for each image
    T_abs, C_abs = [None] * n, [None] * n
    T_abs[i1] = np.zeros(3, np.float64)
    C_abs[i1] = camera_center_from_RT(R_abs[i1], T_abs[i1])

    for i in range(n):
        if i == i1:
            continue

        # 5.1 Establish 2D-3D correspondences
        pairs = match_2d_to_3d_descriptors(dess[i], des_X0, ratio=sift_ratio)
        if len(pairs) < 2:
            continue

        img_idx = np.fromiter((a for a, _ in pairs), int)
        pt3_idx = np.fromiter((b for _, b in pairs), int)

        pts2d = np.array([kps[i][j].pt for j in img_idx], np.float64)
        x_pix = np.vstack([pts2d.T, np.ones((1, pts2d.shape[0]))])

        xn = normalize(x_pix, K)
        Xw = X0w[:, pt3_idx]

        # 5.2 Robustly estimate translation T_i
        T_i, inl = estimate_T_2pt_ransac(xn, Xw, R_abs[i], K, px_thr, iters=ransac_iters, seed=seed + 2000 + i)
        T_abs[i] = T_i
        C_abs[i] = camera_center_from_RT(R_abs[i], T_i)

    # 6. Triangulation of full sequence
    X_all = X0w.copy()
    des_all = des_X0.copy()

    for i in range(n - 1):
        if T_abs[i] is None or T_abs[i + 1] is None:
            continue

        m = match_descriptors(dess[i], dess[i + 1], ratio=sift_ratio)
        if len(m) < 8:
            continue

        x1, x2 = matches_to_homogeneous_points(kps[i], kps[i + 1], m)
        
        # Re-estimate relative pose to get inliers for current matches
        R_est, t_est, inl = estimate_relative_pose_E_only(
            x1, x2, K, px_thr, iters=ransac_iters, seed=seed + 3000 + i
        )
        
        # Use inliers to get normalized points
        x1n = normalize(x1[:, inl], K)
        x2n = normalize(x2[:, inl], K)

        # Camera projection matrices in world coordinates
        P1 = np.hstack([R_abs[i],   T_abs[i].reshape(3,1)])      # world->cam_i
        P2 = np.hstack([R_abs[i+1], T_abs[i+1].reshape(3,1)])    # world->cam_{i+1}

        M = x1n.shape[1]
        X_new = np.zeros((3, M), dtype=np.float64)

        for j in range(M):
            Xh = triangulate_3D_point_DLT(x1n[:2, j], x2n[:2, j], P1, P2)
            X_new[:, j] = Xh[:3] / (Xh[3] + 1e-12)  # Added small epsilon for safety

        inl_m = [mm for mm, ok in zip(m, inl) if ok]
        des_new = np.array([dess[i][mm.queryIdx] for mm in inl_m], dtype=np.float32)

        # 6.2 Filter bad points
        mask = filter_bad_points(X_new, C_abs)
        if np.sum(mask) > 0:
            X_new_filtered = X_new[:, mask]
            des_new_filtered = des_new[mask, :]

            if X_all.shape[1] > 0:
                pairs = match_2d_to_3d_descriptors(des_new_filtered, des_all, ratio=sift_ratio)
                # Get indices of new points that match existing points
                duplicate_indices = set(a for a, _ in pairs)  # a is index into des_new_filtered
                new_mask = np.ones(X_new_filtered.shape[1], dtype=bool)
                for idx in duplicate_indices:
                    if idx < X_new_filtered.shape[1]:
                        new_mask[idx] = False

                X_all = np.hstack([X_all, X_new_filtered[:, new_mask]])
                des_all = np.vstack([des_all, des_new_filtered[new_mask, :]])
            else:
                X_all = X_new_filtered
                des_all = des_new_filtered

    # Final filtering
    final_mask = filter_bad_points(X_all, C_abs)
    X_all = X_all[:, final_mask]
    des_all = des_all[final_mask, :]

    result = dict(
        K=K, img_names=img_names, init_pair=init_pair, pixel_threshold=px_thr,
        R_rel=R_rel, t_rel=t_rel, rel_inliers=rel_inl,
        R_abs=R_abs, T_abs=T_abs, C_abs=C_abs,
        X0_world=X0w, des_X0=des_X0, R12_init=R12, t12_init=t12,
        X_all_world=X_all, des_all=des_all
    )
    
    # 7. Visualization
    if visualize:
        print(f"SFM completed for dataset {dataset_id}!")
        print(f"Number of cameras: {len(C_abs)}")
        print(f"Number of valid cameras: {sum(1 for C in C_abs if C is not None)}")
        print(f"Number of 3D points: {X_all.shape[1]}")
        visualize_sfm(result, scale=scale, point_size=point_size)
    
    return result


if __name__ == '__main__':
    # Example usage: just call run_sfm with dataset number
    result = run_sfm(dataset_id=2, sift_ratio=0.75, ransac_iters=100, seed=1,min_matches_for_pose=50)

