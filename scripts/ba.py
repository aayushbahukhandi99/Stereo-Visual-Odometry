import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
import pandas as pd
from glob import glob
import g2o

def optimize(intrinsics, keyframes, map_points, num_iterations=30):
    # ----------- Bundle Adjustment -----------
    optimizer = g2o.SparseOptimizer()
    solver = g2o.BlockSolverSE3(g2o.LinearSolverEigenSE3())
    solver = g2o.OptimizationAlgorithmLevenberg(solver)
    optimizer.set_algorithm(solver)

    # Add Camera
    cam = g2o.CameraParameters(intrinsics[0,0], (intrinsics[0,2], intrinsics[1,2]), 0)
    cam.set_id(0)
    optimizer.add_parameter(cam)

    

def plot_trajectory(ground_truth, odom=None):
    plt.figure(figsize=(10, 10))
    if odom is None:
        plt.plot(ground_truth[:, 0, 3], ground_truth[:, 2, 3])
    else:
        plt.plot(ground_truth[:, 0, 3], ground_truth[:, 2, 3], marker='o', color='green', label='Ground Truth')
        plt.plot(odom[:, 0, 3], odom[:, 2, 3], marker='x', color='red', label='VO Estimate')
    
    plt.xlabel('X')
    plt.ylabel('Z')
    plt.title('2D Trajectory')
    plt.grid()
    plt.legend()
    plt.axis('equal')
    plt.show()

def extract_features(image):
    detector = cv2.ORB_create(1000)
    kp, des = detector.detectAndCompute(image, None)
    return kp, des

def match_features(kpl, kpr, desl, desr):
    matches = []
    bfm = cv2.BFMatcher()
    bfMatches = bfm.knnMatch(desl, desr, k=2)
    for m, n in bfMatches:
        if m.distance < 0.75 * n.distance:
            matches.append(m)
    
    # Extract 2D point correspondences
    lpts = np.array([kpl[m.queryIdx].pt for m in matches], dtype=np.float32)
    rpts = np.array([kpr[m.trainIdx].pt for m in matches], dtype=np.float32)

    return lpts, rpts

def triangulate(p0, p1, left_image_points, right_image_points, K):
    # Triangulate 3D points from left-right stereo 2d correspondences
    intrinsics = [K[0,0],K[1,1],K[0,2],K[1,2],1226,370,0.5371657] # 1242, 375

    fx, fy, cx, cy, _, _, baseline = intrinsics
    points3d = []
    for lp, rp in zip(left_image_points, right_image_points):
        disparity = lp[0] - rp[0]
        if disparity > 0:
            depth = (fx * baseline) / disparity
            x = ((lp[0] - cx) * depth) / fx
            y = ((lp[1] - cy) * depth) / fy
            points3d.append([x, y, depth])
        else:
            points3d.append([0, 0, 0])  # Default invalid point

    return np.array(points3d, dtype=np.float32)

def transform_3Dpoints(points3d, R, t):
    transformed_points = np.array([])
    for idx in range(len(points3d)):
        if points3d[idx][0] is not None:
            transformed_points = np.append(transformed_points,\
                                    R.T.dot(points3d[idx])\
                                    +(-R.T.dot(t)))
    return transformed_points.reshape(int(len(transformed_points)/3),3).tolist()

def track_features(prev_imgL, imgL, p0, points3D):
    # Return 3D points from frame i and 2D correspondences from frame i+1
    lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    points2track = np.float32(p0.reshape(-1,1,2))
    p1, st, err = cv2.calcOpticalFlowPyrLK(prev_imgL, imgL, points2track, None, **lk_params)

    good_new = []
    points3D_ = []
    for i in range(len(st)):
        if st[i] == 1 and err[i] < 24.0:
            points3D_.append(points3D[i])
            good_new.append(p1[i])

    return np.asarray(points3D_), np.asarray(good_new)

def pose_graph_optim(trajectory, loop_closures = None):
    # Global PGO
    loop_closures = []
    with open("lc_dbow.txt", 'r') as f:
        for line in f:
            if line.strip():
                loop_closures.append(tuple(map(int, line.strip()[1:-1].split(','))))

    optimizer = g2o.SparseOptimizer()
    solver = g2o.BlockSolverSE3(g2o.LinearSolverEigenSE3())
    solver = g2o.OptimizationAlgorithmLevenberg(solver)
    optimizer.set_algorithm(solver)

    poses = []
    for i, P in enumerate(trajectory):
        R = P[:3, :3]
        t = P[:3, 3]

        q = g2o.Quaternion(R)

        se3 = g2o.SE3Quat(q, t)
        # se3 = g2o.Isometry3d(q, t)

        v_se3 = g2o.VertexSE3Expmap()
        v_se3.set_id(i)
        v_se3.set_estimate(se3)
        if i == 0:
            v_se3.set_fixed(True)

        optimizer.add_vertex(v_se3)
        poses.append(v_se3)

    sequence_length = 1100
    for i in range(sequence_length):
        edge = g2o.EdgeSE3Expmap()

        edge.set_vertex(0, poses[i])
        edge.set_vertex(1, poses[i+1])

        rel_pose = (edge.vertex(0).estimate().inverse() * edge.vertex(1).estimate())

        edge.set_measurement(rel_pose)
        edge.set_information(np.identity(6))

        optimizer.add_edge(edge)

    for i in range(len(loop_closures)):
        edge = g2o.EdgeSE3Expmap()

        u, v = loop_closures[i]
        edge.set_vertex(0, poses[u])
        edge.set_vertex(1, poses[v])

        rel_pose = (edge.vertex(0).estimate().inverse() * edge.vertex(1).estimate())

        edge.set_measurement(rel_pose)
        edge.set_information(1e-1 * np.identity(6))

        optimizer.add_edge(edge)

    print("Number of vertices:", len(optimizer.vertices()))
    print("Number of edges:", len(optimizer.edges()))

    optimizer.initialize_optimization()
    optimizer.compute_active_errors()
    print('Initial chi2 =', optimizer.chi2())
    optimizer.set_verbose(False)
    optimizer.optimize(100)

    optimized_poses = []
    for i in range(sequence_length):
        t_ = optimizer.vertex(i).estimate().translation().reshape((3,1))
        P = np.hstack((np.eye(3), t_))
        optimized_poses.append(P)

    return np.asarray(optimized_poses)

def vo(dataset):
    imgL_files = sorted(glob("../data/"+dataset+"/image_0/*.png"))
    imgR_files = sorted(glob("../data/"+dataset+"/image_1/*.png"))

    calibration = pd.read_csv(f'../data/{dataset}/calib.txt', delimiter=' ', header=None, index_col=0)
    P0 = np.array(calibration.loc['P0:']).reshape((3,4))
    P1 = np.array(calibration.loc['P1:']).reshape((3,4))
    K ,r1,t1,_,_,_,_= cv2.decomposeProjectionMatrix(P1)
    baseline = 0.5371657
    print(K)

    prev_imgL, prev_imgR = None,None
    prev_left_pts, prev_3d = None, None
    initialized = False
    estimated_trajectory = []

    start_frame = 0; end_frame = len(imgL_files)

    for i in range(start_frame,end_frame):
        print("Frame No: {}".format(i))

        imgL = cv2.imread(imgL_files[i])
        imgR = cv2.imread(imgR_files[i])

        kpl, desl = extract_features(imgL) 
        kpr, desr = extract_features(imgR)

        left_pts, right_pts = match_features(kpl, kpr, desl, desr)
        points3d = triangulate(P0, P1, left_pts, right_pts, K)

        if not initialized:
            P = np.hstack((np.eye(3), np.zeros((3,1))))     
            estimated_trajectory.append(P)
            initialized = True
        else:
            prev_points3d_, left_pts_ = track_features(prev_imgL, imgL, prev_left_pts, prev_3d)

            retval, rvec, tvec, inliers	= cv2.solvePnPRansac (prev_points3d_[:, ].astype('float32'), left_pts_[:, ].astype('float32'), 
                                                              K, distCoeffs = None, 
                                                              iterationsCount = 100, reprojectionError = 2.0, flags = cv2.SOLVEPNP_EPNP)

            R = cv2.Rodrigues(rvec)[0].T
            t = -R@tvec

            P = np.hstack((R, t))     
            estimated_trajectory.append(P)

            points3d = np.dot(points3d, R.T) + t.ravel()

        # Keep previous frames for tracking
        prev_imgL = imgL.copy()
        prev_imgR = imgR.copy()
        prev_left_pts = left_pts
        prev_3d = points3d

    return np.array(estimated_trajectory)

def main():
    dataset ="07"
    estimated_trajectory = vo(dataset)
    poses = np.loadtxt(f'../data/{dataset}/{dataset}.txt')
    gt = np.zeros((poses.shape[0], 3, 4))
    for i in range(poses.shape[0]):
        gt[i] = poses[i].reshape(3, 4)

    plot_trajectory(gt[:, ], estimated_trajectory)

if __name__ == '__main__':
    main()