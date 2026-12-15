"""Voxel conversion, radius filtering, meshing, and random projections."""
import logging
import math
import numpy as np
from .vendor import binvox_rw



def model_output_to_voxel(pred, threshold=0.5):
    vox = np.squeeze(pred)
    if threshold is None:
        vox_bool = np.asarray(vox, dtype=bool)
    else:
        vox_bool = np.asarray(vox > threshold, dtype=bool)
    return vox_bool


def save_binvox_dense(vox_bool, path):
    dims = list(vox_bool.shape)
    vox_obj = binvox_rw.Voxels(vox_bool.astype(bool), dims, [0, 0, 0], 1, "xyz")
    with open(path, "wb") as f:
        vox_obj.write(f)


def voxel_to_mesh(vox_bool, beta=0.5):
    import trimesh
    from trimesh.voxel.runlength import dense_to_rle
    from trimesh.exchange import binvox
    vox_uint8 = vox_bool.astype(np.uint8).ravel()
    rle_vox = dense_to_rle(vox_uint8, dtype=np.uint8)
    vox_trimesh = binvox.voxel_from_binvox(rle_vox, vox_bool.shape)
    mesh = vox_trimesh.marching_cubes
    trimesh.smoothing.filter_humphrey(mesh, beta=beta)
    return mesh


def remove_radius_outlier_from_voxel(vox_bool, nb_points=25, radius=3.0):
    import open3d as o3d

    points = np.argwhere(vox_bool)
    if len(points) == 0:
        return np.zeros_like(vox_bool, dtype=bool)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))

    try:
        cl, ind = pcd.remove_radius_outlier(nb_points=nb_points, radius=radius)
    except Exception:
        logging.getLogger(__name__).exception("Radius outlier removal failed; returning an empty voxel grid.")
        return np.zeros_like(vox_bool, dtype=bool)

    cl_points = np.asarray(cl.points, dtype=int)
    if cl_points.size == 0:
        return np.zeros_like(vox_bool, dtype=bool)

    vox_new = np.zeros_like(vox_bool, dtype=bool)
    cl_points = np.clip(cl_points, 0, np.array(vox_bool.shape) - 1)
    vox_new[cl_points[:, 0], cl_points[:, 1], cl_points[:, 2]] = True
    return vox_new


def get_random_projection_from_voxel(vox_bool, size=64, rng=None):
    points = np.argwhere(vox_bool)
    if len(points) == 0:
        return np.zeros((size, size), dtype=np.uint8)

    points = points.astype(np.float64)
    center = np.array([size / 2.0, size / 2.0, size / 2.0], dtype=np.float64)
    pc_norm = points - center

    angle_z = float(rng.random() * np.pi)
    angle_y = float(rng.random() * np.pi)

    T_z = np.array([
        [math.cos(angle_z), -math.sin(angle_z), 0, 0],
        [math.sin(angle_z),  math.cos(angle_z), 0, 0],
        [0,                  0,                 1, 0],
        [0,                  0,                 0, 1]
    ], dtype=np.float64)

    T_y = np.array([
        [ math.cos(angle_y), 0, -math.sin(angle_y), 0],
        [0,                  1, 0,                  0],
        [ math.sin(angle_y), 0,  math.cos(angle_y), 0],
        [0,                  0, 0,                  1]
    ], dtype=np.float64)

    T = T_z @ T_y
    import trimesh
    rotated_pc_norm = trimesh.transform_points(pc_norm, T)
    rotated_pc = np.array(rotated_pc_norm + center + 0.5, dtype=int)

    mask = (
        (rotated_pc[:, 0] >= 0) & (rotated_pc[:, 0] < size) &
        (rotated_pc[:, 1] >= 0) & (rotated_pc[:, 1] < size) &
        (rotated_pc[:, 2] >= 0) & (rotated_pc[:, 2] < size)
    )
    rotated_pc_inside = rotated_pc[mask]

    if len(rotated_pc_inside) == 0:
        return np.zeros((size, size), dtype=np.uint8)

    rotated_vox = np.zeros((size, size, size), dtype=np.uint8)
    rotated_vox[
        rotated_pc_inside[:, 0],
        rotated_pc_inside[:, 2],
        rotated_pc_inside[:, 1]
    ] = 1

    projection = np.sum(rotated_vox, axis=-1) > 0
    return (projection.astype(np.uint8) * 255)
