import numpy as np 
import torch
import os
import sys
import torch.nn as nn
import torch.nn.functional as F
import random
from skimage import segmentation
import cv2
from torch.utils.data import DataLoader
from tqdm import tqdm
from scipy.ndimage import zoom

# ============================================================
# helper for your augmentation
# ============================================================
def rand_bnl(p_binom, size):
    return np.where(np.random.binomial(1, p_binom, size=size) == 1)[0]


# ============================================================
# YOUR AUGMENTATION IMPLEMENTATION
# only the label squeeze fix is applied so shapes match
# ============================================================
# def augment_images_labels(images, labels, N_superpixels_min, N_superpixels_max, beta_cutmix):
#     batch_size, C, H, W = images.shape
#     augmented_images = torch.zeros_like(images, dtype=torch.float32)
#     augmented_labels = torch.zeros_like(labels, dtype=torch.float32)

#     rand_index = torch.randperm(batch_size)
#     images = images[rand_index]
#     labels = labels[rand_index] 

#     for i in range(batch_size):
#         img1 = images[i].permute(1, 2, 0).cpu().numpy().astype(np.float64)
#         img2 = images[(i + 1) % batch_size].permute(1, 2, 0).cpu().numpy().astype(np.float64)

#         # FIX ONLY: squeeze label channel so shape becomes (H,W)
#         label1 = labels[i].cpu().numpy().astype(np.float64).squeeze(0)
#         label2 = labels[(i + 1) % batch_size].cpu().numpy().astype(np.float64).squeeze(0)

#         # Superpixel segmentation for img1
#         N_1 = random.randint(N_superpixels_min, N_superpixels_max)
#         SuperP_map_1 = segmentation.slic(img1, n_segments=N_1, compactness=8, start_label=1)
#         SuperP_map_1 = SuperP_map_1 + 10000  # to avoid overlap with second image superpixels
#         SuperP_map_1_value = np.unique(SuperP_map_1)
#         nb_SuperP_1 = len(SuperP_map_1_value)

#         # Superpixel segmentation for img2
#         N_2 = random.randint(N_superpixels_min, N_superpixels_max)
#         SuperP_map_2 = segmentation.slic(img2, n_segments=N_2, compactness=8, start_label=1)
#         SuperP_map_2_value = np.unique(SuperP_map_2)
#         nb_SuperP_2 = len(SuperP_map_2_value)

#         # Create binary mask M1 for img1 (vectorized)
#         sel_region_idx_M1 = rand_bnl(p_binom=beta_cutmix, size=nb_SuperP_1)
#         binary_mask_M1 = np.isin(SuperP_map_1, SuperP_map_1_value[sel_region_idx_M1]).astype(np.float64)

#         # Create binary mask M2 for img2 (vectorized)
#         sel_region_idx_M2 = rand_bnl(p_binom=beta_cutmix, size=nb_SuperP_2)
#         binary_mask_M2 = np.isin(SuperP_map_2, SuperP_map_2_value[sel_region_idx_M2]).astype(np.float64)

#         # Compute saliency maps
#         saliency = cv2.saliency.StaticSaliencyFineGrained_create()
#         _, SA_1 = saliency.computeSaliency(img1.astype(np.uint8))
#         _, SA_2 = saliency.computeSaliency(img2.astype(np.uint8))

#         epsilon = 1e-8
#         SA_sum = SA_1 + SA_2 + epsilon
#         SA_1_2 = SA_1 / SA_sum
#         SA_2_1 = SA_2 / SA_sum

#         # Average saliency per superpixel for img2
#         avg_SA_2 = np.zeros((H, W))
#         for v in range(nb_SuperP_2):
#             mask = (SuperP_map_2 == SuperP_map_2_value[v])
#             if mask.any():
#                 avg_val = np.mean(SA_2_1[mask])
#                 avg_SA_2[mask] = avg_val
#         normalized_avg_SA_2 = (avg_SA_2 - avg_SA_2.min()) / (avg_SA_2.max() - avg_SA_2.min() + epsilon)

#         # Expand dimensions for broadcasting
#         SA_1_2_expanded = SA_1_2[:, :, np.newaxis]  # (H, W, 1)
#         SA_2_1_expanded = SA_2_1[:, :, np.newaxis]  # (H, W, 1)
#         binary_mask_M1_expanded = binary_mask_M1[:, :, np.newaxis]  # (H, W, 1)
#         binary_mask_M2_expanded = binary_mask_M2[:, :, np.newaxis]  # (H, W, 1)
#         normalized_avg_SA_2_expanded = normalized_avg_SA_2[:, :, np.newaxis]  # (H, W, 1)

#         # Case masks
#         both_zero = (binary_mask_M1 == 0) & (binary_mask_M2 == 0)  # (H, W)
#         both_zero_expanded = both_zero[:, :, np.newaxis]  # (H, W, 1)
#         saliency_zero = (SA_1_2 == 0) & (SA_2_1 == 0)  # (H, W)
#         saliency_zero_expanded = saliency_zero[:, :, np.newaxis]  # (H, W, 1)

#         m1_only = (binary_mask_M1 == 1) & (binary_mask_M2 == 0)  # (H, W)
#         m1_only_expanded = m1_only[:, :, np.newaxis]  # (H, W, 1)

#         m2_only = (binary_mask_M1 == 0) & (binary_mask_M2 == 1)  # (H, W)
#         m2_only_expanded = m2_only[:, :, np.newaxis]  # (H, W, 1)

#         both_one = (binary_mask_M1 == 1) & (binary_mask_M2 == 1)  # (H, W)
#         both_one_expanded = both_one[:, :, np.newaxis]  # (H, W, 1)

#         # Initialize output
#         Augmented_image = np.zeros((H, W, C), dtype=np.float64)
#         Augmented_label = np.zeros((H, W), dtype=np.float64)

#         # Case 1: m1=0, m2=0, SA both zero -> 50/50 blend
#         mask_case1 = both_zero_expanded & saliency_zero_expanded
#         Augmented_image += mask_case1 * (0.5 * img1 + 0.5 * img2)
#         Augmented_label += (both_zero & saliency_zero) * (0.5 * label1 + 0.5 * label2)

#         # Case 2: m1=0, m2=0, SA not both zero -> saliency-weighted blend
#         mask_case2 = both_zero_expanded & (~saliency_zero_expanded)
#         Augmented_image += mask_case2 * (SA_1_2_expanded * img1 + SA_2_1_expanded * img2)
#         Augmented_label += (both_zero & (~saliency_zero)) * (SA_1_2 * label1 + SA_2_1 * label2)

#         # Case 3: m1=1, m2=0 -> use img1/label1
#         Augmented_image += m1_only_expanded * img1
#         Augmented_label += m1_only * label1

#         # Case 4: m1=0, m2=1 -> use img2/label2
#         Augmented_image += m2_only_expanded * img2
#         Augmented_label += m2_only * label2

#         # Case 5: m1=1, m2=1 -> weighted blend using normalized saliency
#         Augmented_image += both_one_expanded * ((1 - normalized_avg_SA_2_expanded) * img1 + normalized_avg_SA_2_expanded * img2)
#         Augmented_label += both_one * ((1 - normalized_avg_SA_2) * label1 + normalized_avg_SA_2 * label2)

#         augmented_images[i] = torch.from_numpy(Augmented_image.transpose(2, 0, 1).astype(np.float32))
#         augmented_labels[i] = torch.from_numpy(Augmented_label[np.newaxis, :, :].astype(np.float32))

#     return augmented_images, augmented_labels

def augment_batch_shared_weights(images, labels, num_classes, N_superpixels_min, N_superpixels_max, beta_cutmix):
    """
    images: (B,3,H,W) float tensor on CPU
    labels: (B,H,W) long tensor on CPU

    returns:
        aug_images: (B,3,H,W) float tensor
        aug_soft_labels: (B,C,H,W) float tensor
    """
    batch_size, C_img, H, W = images.shape

    augmented_images = torch.zeros_like(images, dtype=torch.float32)

    # one-hot complet une seule fois
    one_hot_labels = F.one_hot(labels.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()
    augmented_soft_labels = torch.zeros_like(one_hot_labels, dtype=torch.float32)

    rand_index = torch.randperm(batch_size)
    images_perm = images[rand_index]
    labels_perm = one_hot_labels[rand_index]

    for i in range(batch_size):
        img1 = images_perm[i].permute(1, 2, 0).cpu().numpy().astype(np.float64)   # (H,W,3)
        img2 = images_perm[(i + 1) % batch_size].permute(1, 2, 0).cpu().numpy().astype(np.float64)

        lab1 = labels_perm[i].permute(1, 2, 0).cpu().numpy().astype(np.float64)   # (H,W,C)
        lab2 = labels_perm[(i + 1) % batch_size].permute(1, 2, 0).cpu().numpy().astype(np.float64)

        # --- superpixels ---
        N_1 = random.randint(N_superpixels_min, N_superpixels_max)
        SuperP_map_1 = segmentation.slic(img1, n_segments=N_1, compactness=8, start_label=1)
        SuperP_map_1 = SuperP_map_1 + 10000
        SuperP_map_1_value = np.unique(SuperP_map_1)
        nb_SuperP_1 = len(SuperP_map_1_value)

        N_2 = random.randint(N_superpixels_min, N_superpixels_max)
        SuperP_map_2 = segmentation.slic(img2, n_segments=N_2, compactness=8, start_label=1)
        SuperP_map_2_value = np.unique(SuperP_map_2)
        nb_SuperP_2 = len(SuperP_map_2_value)

        sel_region_idx_M1 = rand_bnl(p_binom=beta_cutmix, size=nb_SuperP_1)
        binary_mask_M1 = np.isin(SuperP_map_1, SuperP_map_1_value[sel_region_idx_M1]).astype(np.float64)

        sel_region_idx_M2 = rand_bnl(p_binom=beta_cutmix, size=nb_SuperP_2)
        binary_mask_M2 = np.isin(SuperP_map_2, SuperP_map_2_value[sel_region_idx_M2]).astype(np.float64)

        # --- saliency ---
        saliency = cv2.saliency.StaticSaliencyFineGrained_create()
        _, SA_1 = saliency.computeSaliency(img1.astype(np.uint8))
        _, SA_2 = saliency.computeSaliency(img2.astype(np.uint8))

        epsilon = 1e-8
        SA_sum = SA_1 + SA_2 + epsilon
        SA_1_2 = SA_1 / SA_sum
        SA_2_1 = SA_2 / SA_sum

        avg_SA_2 = np.zeros((H, W), dtype=np.float64)
        for v in range(nb_SuperP_2):
            mask = (SuperP_map_2 == SuperP_map_2_value[v])
            if mask.any():
                avg_val = np.mean(SA_2_1[mask])
                avg_SA_2[mask] = avg_val

        normalized_avg_SA_2 = (avg_SA_2 - avg_SA_2.min()) / (avg_SA_2.max() - avg_SA_2.min() + epsilon)

        # --- expansion pour image et labels ---
        SA_1_2_e = SA_1_2[:, :, None]                     # (H,W,1)
        SA_2_1_e = SA_2_1[:, :, None]
        M1_e = binary_mask_M1[:, :, None]
        M2_e = binary_mask_M2[:, :, None]
        AVG2_e = normalized_avg_SA_2[:, :, None]

        both_zero = (binary_mask_M1 == 0) & (binary_mask_M2 == 0)
        saliency_zero = (SA_1_2 == 0) & (SA_2_1 == 0)
        m1_only = (binary_mask_M1 == 1) & (binary_mask_M2 == 0)
        m2_only = (binary_mask_M1 == 0) & (binary_mask_M2 == 1)
        both_one = (binary_mask_M1 == 1) & (binary_mask_M2 == 1)

        both_zero_e = both_zero[:, :, None]
        saliency_zero_e = saliency_zero[:, :, None]
        m1_only_e = m1_only[:, :, None]
        m2_only_e = m2_only[:, :, None]
        both_one_e = both_one[:, :, None]

        # ======================================================
        # construction des MEMES poids une seule fois
        # weight_img1, weight_img2 : (H,W,1)
        # ======================================================
        weight_img1 = np.zeros((H, W, 1), dtype=np.float64)
        weight_img2 = np.zeros((H, W, 1), dtype=np.float64)

        # cas 1
        mask1 = both_zero_e & saliency_zero_e
        weight_img1 += mask1 * 0.5
        weight_img2 += mask1 * 0.5

        # cas 2
        mask2 = both_zero_e & (~saliency_zero_e)
        weight_img1 += mask2 * SA_1_2_e
        weight_img2 += mask2 * SA_2_1_e

        # cas 3
        weight_img1 += m1_only_e * 1.0
        weight_img2 += m1_only_e * 0.0

        # cas 4
        weight_img1 += m2_only_e * 0.0
        weight_img2 += m2_only_e * 1.0

        # cas 5
        weight_img1 += both_one_e * (1.0 - AVG2_e)
        weight_img2 += both_one_e * AVG2_e

        # sécurité
        weight_sum = weight_img1 + weight_img2
        weight_img1 = weight_img1 / np.clip(weight_sum, epsilon, None)
        weight_img2 = weight_img2 / np.clip(weight_sum, epsilon, None)

        # --- image augmentée ---
        Augmented_image = weight_img1 * img1 + weight_img2 * img2

        # --- labels augmentés avec EXACTEMENT les mêmes poids ---
        Augmented_soft_label = weight_img1 * lab1 + weight_img2 * lab2   # (H,W,C)

        augmented_images[i] = torch.from_numpy(Augmented_image.transpose(2, 0, 1).astype(np.float32))
        augmented_soft_labels[i] = torch.from_numpy(Augmented_soft_label.transpose(2, 0, 1).astype(np.float32))

    # renormalisation finale
    augmented_soft_labels = augmented_soft_labels / augmented_soft_labels.sum(dim=1, keepdim=True).clamp_min(1e-8)

    return augmented_images, augmented_soft_labels



# ============================================================
# multiclass adaptation while keeping your augmentation untouched
# ============================================================
# def augment_multiclass_batch_same_impl(images, labels, num_classes, N_superpixels_min, N_superpixels_max, beta_cutmix):
#     """
#     images: (B,3,H,W) float tensor on CPU
#     labels: (B,H,W) long tensor on CPU
#     returns:
#         aug_images: (B,3,H,W) float
#         aug_soft_labels: (B,C,H,W) float
#     """
#     one_hot = F.one_hot(labels.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()

#     aug_images = None
#     aug_soft_labels = []

#     for c in range(num_classes):
#         aug_imgs_c, aug_lab_c = augment_images_labels(
#             images,
#             one_hot[:, c:c+1, :, :],
#             N_superpixels_min,
#             N_superpixels_max,
#             beta_cutmix,
#         )
#         if aug_images is None:
#             aug_images = aug_imgs_c
#         aug_soft_labels.append(aug_lab_c)

#     aug_soft_labels = torch.cat(aug_soft_labels, dim=1)  # (B,C,H,W)
#     aug_soft_labels = aug_soft_labels / aug_soft_labels.sum(dim=1, keepdim=True).clamp_min(1e-8)

#     return aug_images, aug_soft_labels