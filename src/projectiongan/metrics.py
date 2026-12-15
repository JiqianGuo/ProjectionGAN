"""Original mesh and silhouette descriptors; historical CSV names are retained."""
import logging
import os
import cv2
import feret
import numpy as np
from .geometry import voxel_to_mesh, get_random_projection_from_voxel



def compute_3d_metrics_from_voxel(vox_bool, mesh=None):
    result = {
        "elongation": np.nan,
        "aspect_ratio": np.nan,
        "flatness": np.nan,
        "sphericity": np.nan,
        "convexity": np.nan,
    }

    points = np.argwhere(vox_bool)
    if len(points) < 10:
        return result

    try:
        if mesh is None:
            mesh = voxel_to_mesh(vox_bool)
    except Exception:
        return result

    try:
        surf_area = float(mesh.area)
        volume = float(abs(mesh.volume))
        if surf_area <= 0 or volume <= 0:
            return result

        sphericity = ((36.0 * np.pi * volume ** 2) ** (1.0 / 3.0)) / surf_area

        convex = mesh.convex_hull
        convex_volume = float(abs(convex.volume))
        convexity = volume / convex_volume if convex_volume > 0 else np.nan
    except Exception:
        sphericity = np.nan
        convexity = np.nan

    try:
        pc = points.astype(np.float64)
        pc_centered = pc - np.mean(pc, axis=0, keepdims=True)

        cov = np.dot(pc_centered.T, pc_centered)
        eigvals, eigvecs = np.linalg.eigh(cov)
        rotated = pc_centered @ eigvecs

        mins = rotated.min(axis=0)
        maxs = rotated.max(axis=0)
        extents = np.sort(maxs - mins)[::-1]  # L, M, S

        L, M, S = extents[0], extents[1], extents[2]
        if L <= 0 or M <= 0:
            elongation = np.nan
            aspect_ratio = np.nan
            flatness = np.nan
        else:
            elongation = M / L
            aspect_ratio = S / L
            flatness = S / M
    except Exception:
        elongation = np.nan
        aspect_ratio = np.nan
        flatness = np.nan

    result["elongation"] = elongation
    result["aspect_ratio"] = aspect_ratio
    result["flatness"] = flatness
    result["sphericity"] = sphericity
    result["convexity"] = convexity
    return result


def get_largest_contour(binary_img_u8):
    contours, _ = cv2.findContours(binary_img_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(contours) == 0:
        return None
    return max(contours, key=cv2.contourArea)


def get_feret_3d(img_seq):
    feret_length_seq = []
    feret_width_seq = []
    for img in img_seq:
        feret_length, feret_width, _, _ = feret.all(img[:, :])
        feret_length_seq.append(feret_length)
        feret_width_seq.append(feret_width)

    feret_length_3d = max(feret_length_seq)
    feret_width_3d = max(feret_width_seq)
    feret_thickness = min(feret_width_seq)
    return feret_length_3d, feret_width_3d, feret_thickness


def get_roundness_3d(contour_seq, img_seq):
    area = [cv2.contourArea(c) for c in contour_seq]
    mean_area = np.mean(area)
    feret_length, _, _ = get_feret_3d(img_seq)
    return 4.0 * mean_area / (np.pi * feret_length ** 2) if feret_length > 0 else np.nan


def get_sphericity_3d(contour_seq):
    area = [cv2.contourArea(c) for c in contour_seq]
    mean_area = np.mean(area)
    perimeter = [cv2.arcLength(c, True) for c in contour_seq]
    mean_perimeter = np.mean(perimeter)
    return np.sqrt(4.0 * np.pi * mean_area / (mean_perimeter ** 2)) if mean_perimeter > 0 else np.nan


def get_convexity_3d(contour_seq):
    perimeter = [cv2.arcLength(c, True) for c in contour_seq]
    convex_perimeter = [cv2.arcLength(cv2.convexHull(c), True) for c in contour_seq]
    mean_perimeter = np.mean(perimeter)
    mean_convex_perimeter = np.mean(convex_perimeter)
    return mean_convex_perimeter / mean_perimeter if mean_perimeter > 0 else np.nan


def get_wl_aspect_ratio_3d(img_seq):
    feret_length, feret_width, _ = get_feret_3d(img_seq)
    return feret_width / feret_length if feret_length > 0 else np.nan


def get_tl_ratio(img_seq):
    feret_length, _, feret_thickness = get_feret_3d(img_seq)
    return feret_thickness / feret_length if feret_length > 0 else np.nan


def get_tw_ratio(img_seq):
    _, feret_width, feret_thickness = get_feret_3d(img_seq)
    return feret_thickness / feret_width if feret_width > 0 else np.nan


def compute_2d_metrics_from_voxel(
    vox_bool,
    size=64,
    projection_num=30,
    rng=None,
    save_projection_dir=None,
    particle_id=None,
):
    result = {
        "sphericity_3d": np.nan,
        "roundness_3d": np.nan,
        "convexity_3d": np.nan,
        "wl_aspect_ratio_3d": np.nan,
        "tl_ratio": np.nan,
        "tw_ratio": np.nan,
    }

    if rng is None:
        rng = np.random.default_rng()

    contour_seq = []
    image_seq = []

    for p in range(projection_num):
        img_u8 = get_random_projection_from_voxel(vox_bool, size=size, rng=rng)

        if np.max(img_u8) == 0:
            continue

        contour = get_largest_contour(img_u8)
        if contour is None or len(contour) < 5:
            continue

        image_seq.append(img_u8)
        contour_seq.append(contour)

        if save_projection_dir is not None:
            save_path = os.path.join(save_projection_dir, f"{particle_id}_{p + 1}.png")
            cv2.imwrite(save_path, 255 - img_u8)

    if len(image_seq) == 0:
        return result

    try:
        image_seq = np.array(image_seq, dtype=np.uint8)
        result["sphericity_3d"] = get_sphericity_3d(contour_seq)
        result["roundness_3d"] = get_roundness_3d(contour_seq, image_seq)
        result["convexity_3d"] = get_convexity_3d(contour_seq)
        result["wl_aspect_ratio_3d"] = get_wl_aspect_ratio_3d(image_seq)
        result["tl_ratio"] = get_tl_ratio(image_seq)
        result["tw_ratio"] = get_tw_ratio(image_seq)
    except Exception:
        logging.getLogger(__name__).exception("Projection metrics failed; preserving NaN fields.")

    return result
