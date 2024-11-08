import cv2
import numpy as np
import os

import dbow
from glob import glob
import time

import matplotlib.pyplot as plt

def plot_trajectory(ground_truth, odom=None, loop_closures=None):
    plt.figure(figsize=(10, 10))
    
    plt.plot(ground_truth[:, 0, 3], ground_truth[:, 2, 3], marker='o', color='green', label='Ground Truth')
    
    if odom is not None:
        plt.plot(odom[:, 0, 3], odom[:, 2, 3], marker='x', color='red', label='VO Estimate')
    
    loop_vertices = set()
    for i, j in loop_closures:
        x_start, z_start = ground_truth[i, 0, 3], ground_truth[i, 2, 3]
        x_end, z_end = ground_truth[j, 0, 3], ground_truth[j, 2, 3]
        
        plt.arrow(x_start, z_start, x_end - x_start, z_end - z_start,
                    head_width=2, head_length=0.5, fc='blue', ec='blue', length_includes_head=True)
        
        loop_vertices.add(i)
        loop_vertices.add(j)
    
    loop_vertices = list(loop_vertices)
    x_ = ground_truth[loop_vertices, 0, 3]
    z_ = ground_truth[loop_vertices, 2, 3]
    plt.scatter(x_, z_, color='orange', s=50, label='Loop Closure Vertices', zorder=5)

    plt.xlabel('X')
    plt.ylabel('Z')
    plt.title('2D Trajectory with Loop Closures')
    plt.grid()
    plt.legend()
    plt.axis('equal')
    plt.show()

def loop_closure(imageL, dataset, similarity_threshold=0.9):
    images = []
    for image_path in imageL:
        images.append(cv2.imread(image_path))

    n_clusters = 10
    depth = 2

    vocabulary_file = f'vocabulary_{dataset}.pickle'

    if os.path.exists(vocabulary_file):
        print("Loading existing Vocabulary")
        vocabulary = dbow.Vocabulary.load(vocabulary_file)
    else:
        print("Creating Vocabulary")
        vocabulary = dbow.Vocabulary(images, n_clusters, depth)
        
        print("Saving Vocabulary")
        vocabulary.save(vocabulary_file)

    loop_closures = []

    orb = cv2.ORB_create()

    # Convert images to Bag of Binary Words and calculate scores between them
    bows = []
    for image in images:
        kps, descs = orb.detectAndCompute(image, None)
        descs = [dbow.ORB.from_cv_descriptor(desc) for desc in descs]
        bows.append(vocabulary.descs_to_bow(descs))

    n = len(bows)
    similarity_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(0, i):
            similarity_matrix[i, j] = bows[i].score(bows[j])

    similarity_matrix += similarity_matrix.T
    
    time_delta = 10

    keyframes = list(range(0, n, time_delta))
    loop_closures = []
    processed_frames = set()

    for i in keyframes:
        if i < time_delta:
            continue
        
        # Calculate the similarity with the prior keyframe (i - time_delta)
        prior_similarity = similarity_matrix[i, i - time_delta]
        
        for j in keyframes:
            if j >= i or (i, j) in processed_frames:
                continue
            
            normalized_similarity = similarity_matrix[i, j] / (prior_similarity + 1e-8)
            
            if normalized_similarity >= similarity_threshold and (i-j) > 11 * time_delta:
                kps1, descs1 = orb.detectAndCompute(images[i], None)
                kps2, descs2 = orb.detectAndCompute(images[j], None)

                if descs1 is None or descs2 is None:
                    continue
                
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                matches = bf.match(descs1, descs2)

                matches = sorted(matches, key=lambda x: x.distance)
                
                pts1 = np.float32([kps1[m.queryIdx].pt for m in matches])
                pts2 = np.float32([kps2[m.trainIdx].pt for m in matches])

                if len(pts1) >= 4:
                    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
                    inliers = np.sum(mask) if mask is not None else 0

                    if inliers >= 50:
                        loop_closures.append((i, j))
                        # Mark frames j+1 and j+2 as processed to group similar loops
                        # processed_frames.update({(i, j+1), (i, j+2)})

    # min_val = similarity_matrix.min()
    # max_val = similarity_matrix.max()
    # normalized_matrix = (similarity_matrix - min_val) / (max_val - min_val)

    # loop_closures = []
    # for i in range(n):
    #     for j in range(0, i):
    #         if normalized_matrix[i, j] >= similarity_threshold and (i - j) > 800:
    #             loop_closures.append((i, j))
    
    # for i in range(len(bows)):
    #     for j in range(0, i):
    #         score = bows[i].score(bows[j])
    #         if score >= similarity_threshold and (i - j) > 600:
    #             loop_closures.append([i,j]) 
    
    return loop_closures

def main():
    dataset = "07"
    imgL_files = sorted(glob("../data/"+dataset+"/image_0/*.png"))
    poses = np.loadtxt(f'../data/{dataset}/{dataset}.txt')
    gt = np.zeros((poses.shape[0], 3, 4))
    for i in range(poses.shape[0]):
        gt[i] = poses[i].reshape(3, 4)

    start_time = time.time()
    lc_list = loop_closure(imgL_files, dataset)
    end_time = time.time()

    print(f"Loop Closure runtime: {end_time - start_time:.6f} seconds")

    with open(f"lc_dbow_{dataset}.txt", "w") as file:
        for pair in lc_list:
            file.write(f"[{pair[0]},{pair[1]}]\n")

    plot_trajectory(gt, None, lc_list)

if __name__ == '__main__':
    main()
