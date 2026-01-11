#1
import numpy as np
import cv2
from data_2025.project_helpers import correct_H_sign, homography_to_RT

def load_and_gray(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray


def compute_sift(gray, sift=None):
    if sift is None:
        sift = cv2.SIFT_create()
    kp, des = sift.detectAndCompute(gray, None)
    return kp, des


def match_descriptors(des1, des2, ratio=0.75):
    if des1 is None or des2 is None:
        return []

    if des1.dtype != np.float32:
        des1 = des1.astype(np.float32)
    if des2.dtype != np.float32:
        des2 = des2.astype(np.float32)

    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    knn = flann.knnMatch(des1, des2, k=2)
    good = []
    for m, n in knn:
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def matches_to_homogeneous_points(kp1, kp2, matches):
    pts1 = np.array([kp1[m.queryIdx].pt for m in matches], dtype=np.float64)
    pts2 = np.array([kp2[m.trainIdx].pt for m in matches], dtype=np.float64)
    x1 = np.vstack([pts1.T, np.ones((1, pts1.shape[0]))])
    x2 = np.vstack([pts2.T, np.ones((1, pts2.shape[0]))])
    return x1, x2


def normalize(x, K):
    return np.linalg.inv(K) @ x


def estimate_camera_DLT(x, Xmodel):
    if x.shape[0] == 2:
        x = np.vstack([x, np.ones((1, x.shape[1]))])
    if Xmodel.shape[0] == 3:
        Xmodel = np.vstack([Xmodel, np.ones((1, Xmodel.shape[1]))])
    
    n_points = x.shape[1]
    M = []
    
    for i in range(n_points):
        X_i = Xmodel[:, i]
        x_i = x[:, i]
        u, v, w = x_i[0], x_i[1], x_i[2]
        
        row1 = np.hstack([np.zeros(4), -w * X_i, u * X_i])
        row2 = np.hstack([w * X_i, np.zeros(4), -v * X_i])
        M.append(row1)
        M.append(row2)
 
    M = np.array(M)  
    U, S, Vt = np.linalg.svd(M)

    P_vec = Vt[-1, :]
    P = P_vec.reshape(3, 4)
    
    smallest_sv = S[-1]
    Mv_norm = np.linalg.norm(M @ P_vec)
    
   # print(f"Smallest SV: {smallest_sv:.6f}")
    #print(f"Mv: {Mv_norm:.6f}")
    
    return P


def estimate_F_DLT(x1s, x2s):
    N = x1s.shape[1]
    M = np.zeros((N, 9), dtype=np.float64)
    for i in range(N):
        x1 = x1s[:, i]
        x2 = x2s[:, i]
        M[i, :] = [
            x1[0] * x2[0], x1[1] * x2[0], x2[0],
            x1[0] * x2[1], x1[1] * x2[1], x2[1],
            x1[0], x1[1], 1
        ]
    _, _, Vt = np.linalg.svd(M)
    f = Vt[-1, :]
    return f.reshape(3, 3)


def enforce_essential(E_approx):
    U, _, Vt = np.linalg.svd(E_approx)
    S = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    return U @ np.diag(S) @ Vt


def compute_epipolar_errors(E, x1s, x2s):
    lines2 = E @ x1s
    N = x1s.shape[1]
    d = np.zeros(N, dtype=np.float64)
    for i in range(N):
        l = lines2[:, i]
        p = x2s[:, i]
        d[i] = (np.abs(l.T @ p)) / np.sqrt(l[0] ** 2 + l[1] ** 2 + 1e-12)
    return d

def extract_P_from_E(E):
    U, _, Vt = np.linalg.svd(E)
    V = Vt.T

    # Keep the sign correction without an if/raise:
    # If det(UV^T) < 0, multiply V by -1; else multiply by +1.
    s = -1.0 if (np.linalg.det(U @ V.T) < 0) else 1.0
    Vt = (s * V).T

    W = np.array([[0, -1, 0],
                  [1,  0, 0],
                  [0,  0, 1]], dtype=np.float64)

    u3 = U[:, 2]
    P = np.zeros((4, 3, 4), dtype=np.float64)
    P[0] = np.hstack([U @ W @ Vt,  u3.reshape(3, 1)])
    P[1] = np.hstack([U @ W @ Vt, -u3.reshape(3, 1)])
    P[2] = np.hstack([U @ W.T @ Vt,  u3.reshape(3, 1)])
    P[3] = np.hstack([U @ W.T @ Vt, -u3.reshape(3, 1)])
    return P


def triangulate_3D_point_DLT(x1, x2, P1, P2):
    x1 = np.asarray(x1).reshape(-1)
    x2 = np.asarray(x2).reshape(-1)
    if x1.shape[0] == 2:
        x1 = np.hstack([x1, 1.0])
    if x2.shape[0] == 2:
        x2 = np.hstack([x2, 1.0])

    M = np.vstack([
        x1[0] * P1[2, :] - P1[0, :],
        x1[1] * P1[2, :] - P1[1, :],
        x2[0] * P2[2, :] - P2[0, :],
        x2[1] * P2[2, :] - P2[1, :]
    ])
    _, _, Vt = np.linalg.svd(M)
    X = Vt[-1, :]
    if X[3] < 0:
        X = -X
    return X


def ransac_E_only(x1_pix, x2_pix, K, pixel_threshold, iters=2000, seed=1):
    rng = np.random.default_rng(seed)

    x1n = normalize(x1_pix, K)
    x2n = normalize(x2_pix, K)
    N = x1n.shape[1]

    f = K[0, 0]
    epipolar_thr = pixel_threshold / f

    best_E = None
    best_inl = np.zeros(N, dtype=bool)
    best_cnt = 0

    for _ in range(iters):
        idx = rng.choice(N, 8, replace=False)
        E_tilde = estimate_F_DLT(x1n[:, idx], x2n[:, idx])
        E = enforce_essential(E_tilde)

        d = compute_epipolar_errors(E, x1n, x2n)
        inl = d < epipolar_thr
        cnt = int(np.sum(inl))

        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl
            best_E = E

    # No failure checks; assume best_inl has enough points
    E_tilde = estimate_F_DLT(x1n[:, best_inl], x2n[:, best_inl])
    best_E = enforce_essential(E_tilde)
    return best_E, best_inl


def RT_from_E_cheirality(E, x1_pix, x2_pix, K, inliers, max_points=200):
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2s = extract_P_from_E(E)

    x1n = normalize(x1_pix[:, inliers], K)
    x2n = normalize(x2_pix[:, inliers], K)

    M = x1n.shape[1]
    m = min(M, max_points)
    idxs = np.linspace(0, M - 1, m).astype(int)

    best_k, best_cnt = 0, -1
    for k in range(4):
        P2 = P2s[k]
        cnt = 0
        for j in idxs:
            X = triangulate_3D_point_DLT(x1n[:2, j], x2n[:2, j], P1, P2)
            if (P1 @ X)[2] > 1e-9 and (P2 @ X)[2] > 1e-9:
                cnt += 1
        if cnt > best_cnt:
            best_cnt = cnt
            best_k = k

    R = P2s[best_k][:, :3]
    t = P2s[best_k][:, 3]
    t = t / (np.linalg.norm(t) + 1e-12)
    return R, t


def estimate_relative_pose_E_only(x1_pix, x2_pix, K, pixel_threshold, iters=2000, seed=1):
    E, inl = ransac_E_only(x1_pix, x2_pix, K, pixel_threshold, iters=iters, seed=seed)
    R, t = RT_from_E_cheirality(E, x1_pix, x2_pix, K, inl)
    return R, t, inl


def chain_absolute_rotations(R_rels):
    R_abs = [np.eye(3)]
    for i in range(len(R_rels)):
        R_abs.append(R_rels[i] @ R_abs[i])
    return R_abs


def triangulate_inlier_points_from_pair(x1_pix, x2_pix, K, R, t, inliers):
    x1n = normalize(x1_pix[:, inliers], K)
    x2n = normalize(x2_pix[:, inliers], K)

    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R, t.reshape(3, 1)])

    M = x1n.shape[1]
    Xs = np.zeros((3, M), dtype=np.float64)

    for j in range(M):
        Xh = triangulate_3D_point_DLT(x1n[:2, j], x2n[:2, j], P1, P2)
        Xs[:, j] = Xh[:3] / (Xh[3] + 1e-12)

    return Xs


def rotate_points_to_world(X_cam1, R_abs_i1):
    return R_abs_i1.T @ X_cam1


def estimate_T_2pt_ransac(xn, Xw, R, K, pixel_threshold, iters=2000, seed=1):
    rng = np.random.default_rng(seed)
    N = Xw.shape[1]

    f = K[0, 0]
    thr = 3.0 * pixel_threshold / f

    def skew(x):
        return np.array([[0, -x[2], x[1]],
                         [x[2], 0, -x[0]],
                         [-x[1], x[0], 0]], dtype=np.float64)

    def solve_T_from_idxs(idxs):
        A = []
        b = []
        for j in idxs:
            x = xn[:, j]
            X = Xw[:, j]
            Xx = skew(x)
            A.append(Xx)
            b.append(-Xx @ (R @ X))
        A = np.vstack(A)
        b = np.hstack(b)
        T, *_ = np.linalg.lstsq(A, b, rcond=None)
        return T

    best_T = None
    best_inl = np.zeros(N, dtype=bool)
    best_cnt = 0

    for _ in range(iters):
        idx = rng.choice(N, 2, replace=False)
        T = solve_T_from_idxs(idx)

        Xc = (R @ Xw) + T.reshape(3, 1)
        xhat = Xc[:2, :] / (Xc[2:3, :] + 1e-12)
        xobs = xn[:2, :] / (xn[2:3, :] + 1e-12)
        err = np.sqrt(np.sum((xobs - xhat) ** 2, axis=0))

        inl = (err < thr) & (Xc[2, :] > 1e-9)
        cnt = int(np.sum(inl))

        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl
            best_T = T

    idxs = np.where(best_inl)[0]
    A = []
    b = []
    for j in idxs:
        x = xn[:, j]
        X = Xw[:, j]
        Xx = skew(x)
        A.append(Xx)
        b.append(-Xx @ (R @ X))
    A = np.vstack(A)
    b = np.hstack(b)
    best_T, *_ = np.linalg.lstsq(A, b, rcond=None)

    return best_T, best_inl


def camera_center_from_RT(R, T):
    return -R.T @ T.reshape(3)


def match_2d_to_3d_descriptors(des_img, des_3d, ratio=0.75):
    if des_img is None or des_3d is None:
        return []

    if des_img.dtype != np.float32:
        des_img = des_img.astype(np.float32)
    if des_3d.dtype != np.float32:
        des_3d = des_3d.astype(np.float32)

    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    knn = flann.knnMatch(des_img, des_3d, k=2)
    pairs = []
    for m, n in knn:
        if m.distance < ratio * n.distance:
            pairs.append((m.queryIdx, m.trainIdx))
    return pairs

def filter_bad_points(Xw, C_abs, max_distance_factor=5.0):
    valid_cameras = np.array([C for C in C_abs if C is not None]).T
    dists_to_cameras = np.linalg.norm(Xw[:, :, None] - valid_cameras[:, None, :], axis=0)
    in_front = np.min(dists_to_cameras, axis=1) > 0.2
    
    center = np.mean(Xw, axis=1, keepdims=True)
    distances = np.linalg.norm(Xw - center, axis=0)
    not_far = distances < max_distance_factor * np.median(distances)
    
    return in_front & not_far