# S²GIM: Superpixel- and Saliency-Guided Image Mixing

## Overview

S²GIM is a data augmentation strategy designed to generate semantically consistent and diverse training samples for medical image segmentation.

The method combines superpixel segmentation and saliency information to guide the mixing of two input images and their corresponding ground-truth masks. Superpixels preserve local anatomical structures, while saliency maps guide the mixing process toward perceptually important regions.

Given two images \(X_1\) and \(X_2\), with their corresponding masks \(Y_1\) and \(Y_2\), S²GIM generates an augmented image \(X_{aug}\) and its corresponding mask \(Y_{aug}\).

## Methodology

S²GIM consists of two main stages:

**1. Weight Preparation**
- SLIC-based superpixel segmentation with randomly selected superpixel numbers.
- Random superpixel selection controlled by probability \(p\).
- Saliency map computation for both input images.
- Relative saliency estimation and superpixel-wise blending weight calculation.

**2. Pixel-wise Mixing**

A four-case mixing strategy combines the two input images using hard inheritance or saliency-guided blending. The same mixing strategy is applied to their corresponding ground-truth masks to generate consistent augmented image-mask pairs.
