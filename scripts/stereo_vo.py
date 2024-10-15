import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
import pandas as pd

from glob import glob
import dbow
import g2o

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

def read_left_stereo(i):
    left_image_path = '../data/07/image_0/{num:06d}.png'.format(num=i)
    left_img = cv2.imread(left_image_path, cv2.IMREAD_GRAYSCALE)
    return left_img

def read_right_stereo(i):
    right_image_path = '../data/07/image_1/{num:06d}.png'.format(num=i)
    right_img = cv2.imread(right_image_path, cv2.IMREAD_GRAYSCALE)
    return right_img

def extract_features(left_stereo_image, right_stereo_image):
    # Get pixel correspondances between stereo using GFTT and LK Flow Tracker

    # feature_params = dict(maxCorners=100, qualityLevel=0.01, minDistance=7, blockSize=7, k = 0.05)
    # p0 = cv2.goodFeaturesToTrack(left_stereo_image, mask=None, **feature_params)

    # lk_params = dict(winSize=(23,23), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03), 
    #                  minEigThreshold = 1e-4)
    
    # p1, st, err = cv2.calcOpticalFlowPyrLK(left_stereo_image, right_stereo_image, p0, None, **lk_params)

    # good_left = p0[st == 1]
    # good_right = p1[st == 1]

    # good_right_ = np.round(good_right).astype(int)
    # matching_indices = good_left[:, 1].astype(int) == good_right_[:, 1]
    # left_2d = good_left[matching_indices]
    # right_2d = good_right[matching_indices]

    # return np.asarray(good_left), np.asarray(good_right)
    detector = cv2.ORB_create(1000)

    # Detect and compute descriptors
    kpl, desl = detector.detectAndCompute(left_stereo_image, None)
    kpr, desr = detector.detectAndCompute(right_stereo_image, None)

    # Match features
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

def triangulate(p0, p1, left_image_points, right_image_points):
    # Triangulate 3D points from left-right stereo 2d correspondences
    # points_4D = cv2.triangulatePoints(p0, p1, left_image_points.T, right_image_points.T)
    # points_3D = points_4D[:3] / points_4D[3]
    # return points_3D.T
    # intrinsics = [721.5377,721.5377,609.5593,172.854,1242,375,0.5371657]
    intrinsics = [707.0912,707.0912,601.8873,183.1104,1226,370,0.5371657]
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

def track_features(left_frame1, left_frame2, p0, points3D):
    # Return 3D points from frame i and 2D correspondences from frame i+1
    lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    p1, st, err = cv2.calcOpticalFlowPyrLK(left_frame1, left_frame2, p0, None, **lk_params)

    good_new = []
    points3D_ = []
    for i in range(len(st)):
        if st[i] == 1 and err[i] < 24.0:
            points3D_.append(points3D[i])
            good_new.append(p1[i])

    return np.asarray(points3D_), np.asarray(good_new)

def loop_closure_detect(dataset = "07", similarity_threshold = 0.7):
    imgL_files = sorted(glob("../data/"+dataset+"/image_0/*.png"))

    images = []
    for image_path in imgL_files:
        images.append(cv2.imread(image_path))

    n_clusters = 10
    depth = 2
    print("Creating Vocabulary")
    vocabulary = dbow.Vocabulary(images, n_clusters, depth)

    orb = cv2.ORB_create()

    print("Creating Bag of Binary Words from Images")
    bows = []
    for image in images:
        kps, descs = orb.detectAndCompute(image, None)
        descs = [dbow.ORB.from_cv_descriptor(desc) for desc in descs]
        bows.append(vocabulary.descs_to_bow(descs))

    lc_edges = []
    num_images = len(images)

    for i in range(num_images):
        for j in range(i + 1, num_images):
            similarity = bows[i].score(bows[j])
            if similarity >= similarity_threshold:
                lc_edges.append([i,j])

    with open('lc_dbow.txt', 'w') as file:
        for pair in lc_edges:
            file.write(f"{pair}\n")

    return lc_edges

def compute_relative_transform(R1, t1, R2, t2):
    R_diff = R1.T @ R2
    t_diff = R1.T @ (t2 - t1)
    return R_diff, t_diff

def pose_graph_optim(trajectory, loop_closures):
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

        # R_, t_ = compute_relative_transform(trajectory[i][:3,:3], trajectory[i][:3, 3],
        #                                     trajectory[i+1][:3,:3], trajectory[i+1][:3, 3])
        # q_ = g2o.Quaternion(R_)
        # rel_pose = g2o.SE3Quat(q_, t_)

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

def vo():
    calibration = pd.read_csv('../data/07/calib.txt', delimiter=' ', header=None, index_col=0)
    P0 = np.array(calibration.loc['P0:']).reshape((3,4))
    P1 = np.array(calibration.loc['P1:']).reshape((3,4))
    K ,r1,t1,_,_,_,_= cv2.decomposeProjectionMatrix(P1)
    print(K)

    left_image = read_left_stereo(0)
    right_image = read_right_stereo(0)

    left_pts, right_pts = extract_features(left_image, right_image)
    points3d = triangulate(P0, P1, left_pts, right_pts)
    
    P = np.hstack((np.eye(3), np.zeros((3,1))))     
    estimated_trajectory = []
    estimated_trajectory.append(P)

    sequence_length = 1100

    for i in range(1, sequence_length + 1):
        left_image_new = read_left_stereo(i)
        points3d_, left_pts_new = track_features(left_image, left_image_new, left_pts, points3d)

        retval, rvec, tvec, inliers	= cv2.solvePnPRansac (points3d_[:, ].astype('float32'), left_pts_new[:, ].astype('float32'), K, 
                                                          distCoeffs = None, 
                                                          iterationsCount = 100, reprojectionError = 2.0, 
                                                          flags = cv2.SOLVEPNP_EPNP)

        # print(cv2.Rodrigues(rvec)[0].T)
        # print(-cv2.Rodrigues(rvec)[0].T@tvec)

        R = cv2.Rodrigues(rvec)[0].T
        t = -R@tvec

        P = np.hstack((R, t))     
        estimated_trajectory.append(P)

        left_image = left_image_new
        left_pts, right_pts = extract_features(left_image, read_right_stereo(i))
        points3d = triangulate(P0, P1, left_pts, right_pts)

        points3d = np.dot(points3d, R.T) + t.ravel()

    return np.array(estimated_trajectory)

def main():
    estimated_trajectory = vo()

    poses = np.loadtxt('../data/07/07.txt')
    gt = np.zeros((poses.shape[0], 3, 4))
    for i in range(poses.shape[0]):
        gt[i] = poses[i].reshape(3, 4)

    plot_trajectory(gt[:, ], estimated_trajectory)
    print("Starting Backend Optimization")

    # lc_edges = loop_closure_detect()
    # print(lc_edges)

    optim_trajectory = pose_graph_optim(estimated_trajectory, None)

    plot_trajectory(gt[:, ], optim_trajectory)

if __name__ == '__main__':
    main()