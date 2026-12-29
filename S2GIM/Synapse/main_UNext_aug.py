# main_augmented_UNext.py
import os
import sys
import argparse
import random
import time 
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from scipy.ndimage import zoom
from skimage import segmentation


from networks.Unext_MultiLabel import UNext
from medpy import metric as medpy_metric
from New_aug import augment_batch_shared_weights

THIS_DIR = os.path.dirname(os.path.abspath(__file__))          
PROJECT_ROOT = os.path.dirname(THIS_DIR)                       
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Ibrahim.Datasets.synapse_dataset_config import SynapseDataset, RandomGenerator
from Ibrahim.losses.DiceLoss import MultiClassDiceLoss

# ============================================================
# Utils
# ============================================================
def estimate_ce_weights_from_loader(train_loader, num_classes, device, max_batches=200, clamp_min=0.1, clamp_max=10.0):
    counts = torch.zeros(num_classes, dtype=torch.float64)
    for k, s in enumerate(train_loader):
        if k >= max_batches:
            break
        y = s["label"].view(-1)
        binc = torch.bincount(y, minlength=num_classes).double()
        counts += binc
    freq = counts / counts.sum().clamp_min(1.0)
    w = 1.0 / (freq + 1e-12)
    w = w / w.mean().clamp_min(1e-12)
    w = w.float()
    w = torch.clamp(w, clamp_min, clamp_max).to(device)
    return w, counts


def append_csv(csv_path, header, row):
    exists = os.path.isfile(csv_path)
    with open(csv_path, "a", encoding="utf-8") as f:
        if not exists:
            f.write(header)
        f.write(row)


def soft_cross_entropy_loss(logits, soft_targets, class_weights=None):
    log_probs = F.log_softmax(logits, dim=1)

    if class_weights is not None:
        w = class_weights.view(1, -1, 1, 1)
        loss = -(soft_targets * w * log_probs).sum(dim=1)
    else:
        loss = -(soft_targets * log_probs).sum(dim=1)

    return loss.mean()


def soft_multiclass_dice_loss(logits, soft_targets, include_background=False, smooth=1e-5):
    probs = torch.softmax(logits, dim=1)

    if not include_background:
        probs = probs[:, 1:, :, :]
        soft_targets = soft_targets[:, 1:, :, :]

    dims = (0, 2, 3)
    intersection = (probs * soft_targets).sum(dim=dims)
    denom = probs.sum(dim=dims) + soft_targets.sum(dim=dims)

    dice = (2.0 * intersection + smooth) / (denom + smooth)
    return 1.0 - dice.mean()


# ============================================================
# 2D evaluation slice-by-slice from test_vol
# ============================================================
def evaluate_on_test_2d(model, test_loader, num_classes, img_size, device, ce_loss, dice_loss):
    model.eval()

    loss_sum = 0.0
    ce_sum = 0.0
    dice_sum = 0.0
    n_slices = 0

    sums = {c: np.array([0.0, 0.0, 0.0], dtype=np.float64) for c in range(1, num_classes)}
    counts = {c: np.array([0, 0, 0], dtype=np.int64) for c in range(1, num_classes)}

    with torch.no_grad():
        for samples in tqdm(test_loader, desc="TEST_2D", total=len(test_loader)):
            img = samples["image"]
            lab = samples["label"]

            if torch.is_tensor(img):
                img_np = img.squeeze(0).cpu().numpy()
            else:
                img_np = np.asarray(img)[0]

            if torch.is_tensor(lab):
                lab_np = lab.squeeze(0).cpu().numpy()
            else:
                lab_np = np.asarray(lab)[0]

            if img_np.ndim != 3:
                raise ValueError(f"Expected test volume with 3 dims, got shape {img_np.shape}")
            if lab_np.ndim != 3:
                raise ValueError(f"Expected label volume with 3 dims, got shape {lab_np.shape}")

            # force (D,H,W)
            depth_axis = int(np.argmin(list(img_np.shape)))
            if depth_axis != 0:
                img_np = np.moveaxis(img_np, depth_axis, 0)
                lab_np = np.moveaxis(lab_np, depth_axis, 0)

            D, _, _ = img_np.shape

            for z in range(D):
                slice_img = img_np[z]
                slice_lab = lab_np[z]

                H, W = slice_img.shape
                if (H, W) != (img_size, img_size):
                    slice_img_r = zoom(slice_img, (img_size / H, img_size / W), order=3)
                    slice_lab_r = zoom(slice_lab, (img_size / H, img_size / W), order=0)
                else:
                    slice_img_r = slice_img
                    slice_lab_r = slice_lab

                x = torch.from_numpy(slice_img_r.astype(np.float32)).unsqueeze(0).unsqueeze(0)
                y = torch.from_numpy(slice_lab_r.astype(np.int64)).unsqueeze(0)

                if x.size(1) == 1:
                    x = x.repeat(1, 3, 1, 1)

                x = x.to(device, dtype=torch.float32, non_blocking=True)
                y = y.to(device, dtype=torch.long, non_blocking=True)

                logits = model(x)

                l_ce = ce_loss(logits, y)
                l_d = dice_loss(logits, y)
                l = l_ce + l_d

                loss_sum += float(l.detach().cpu())
                ce_sum += float(l_ce.detach().cpu())
                dice_sum += float(l_d.detach().cpu())
                n_slices += 1

                pred = torch.argmax(torch.softmax(logits, dim=1), dim=1).squeeze(0).detach().cpu().numpy().astype(np.int64)

                if pred.shape != (H, W):
                    pred = zoom(pred, (H / pred.shape[0], W / pred.shape[1]), order=0)

                gt_np = slice_lab.astype(np.int64)

                for c in range(1, num_classes):
                    pred_c = (pred == c).astype(np.uint8)
                    gt_c = (gt_np == c).astype(np.uint8)

                    if gt_c.sum() == 0:
                        continue

                    if pred_c.sum() == 0:
                        d, j, h = 0.0, 0.0, np.nan
                    else:
                        d = medpy_metric.binary.dc(pred_c, gt_c)
                        j = medpy_metric.binary.jc(pred_c, gt_c)
                        try:
                            h = medpy_metric.binary.hd95(pred_c, gt_c)
                        except Exception:
                            h = np.nan

                    sums[c][0] += d
                    counts[c][0] += 1

                    sums[c][1] += j
                    counts[c][1] += 1

                    if not np.isnan(h):
                        sums[c][2] += h
                        counts[c][2] += 1

    test_loss = loss_sum / max(1, n_slices)
    test_ce = ce_sum / max(1, n_slices)
    test_dice_l = dice_sum / max(1, n_slices)

    test_per_class = {}
    for c in range(1, num_classes):
        d = sums[c][0] / counts[c][0] if counts[c][0] > 0 else np.nan
        j = sums[c][1] / counts[c][1] if counts[c][1] > 0 else np.nan
        h = sums[c][2] / counts[c][2] if counts[c][2] > 0 else np.nan
        test_per_class[c] = (
            float(d) if not np.isnan(d) else np.nan,
            float(j) if not np.isnan(j) else np.nan,
            float(h) if not np.isnan(h) else np.nan
        )

    return test_per_class, (test_loss, test_ce, test_dice_l)


def get_argparser():
    p = argparse.ArgumentParser()

    # predefined parameters
    p.add_argument("--root_dir", type=str, default="/data3/nkozah/my_project/Data/synapse")
    p.add_argument("--out_root", type=str, default="/data3/nkozah/my_project/experiments")

    p.add_argument("--exp_name", type=str, default="Synapse_UNext_AugSameImpl_2D")
    p.add_argument("--num_classes", type=int, default=9)

    p.add_argument("--NB_EPOCH", type=int, default=200)
    p.add_argument("--LR", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--random_seed", type=int, default=1234)

    p.add_argument("--ce_weight_batches", type=int, default=200)
    p.add_argument("--ce_w_min", type=float, default=0.1)
    p.add_argument("--ce_w_max", type=float, default=10.0)

    p.add_argument("--N_superpixels_min", type=int, default=50)
    p.add_argument("--N_superpixels_max", type=int, default=150)
    p.add_argument("--beta_cutmix", type=float, default=0.5)

    p.add_argument("--early_stop_patience", type=int, default=25)

    return p


def main():
    opts = get_argparser().parse_args()

    random.seed(opts.random_seed)
    np.random.seed(opts.random_seed)
    torch.manual_seed(opts.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(opts.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    exp_dir = os.path.join(opts.out_root, opts.exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    csv_path = os.path.join(exp_dir, "history_Unext_aug.csv")

    C = opts.num_classes

    header_cols = [
        "epoch", "lr",
        "train_loss", "train_ce", "train_dice_loss",
        "test_loss", "test_ce", "test_dice_loss",
        "test_macro_dice", "test_macro_jaccard", "test_macro_hd95",
        "best_test_macro_dice", "early_stop_counter",
        "avg_aug_time", "avg_step_time", "avg_total_batch_time"
    ]
    for c in range(1, C):
        header_cols += [f"test_dice_c{c:02d}", f"test_jac_c{c:02d}", f"test_hd95_c{c:02d}"]
    header = ",".join(header_cols) + "\n"

    tr_transform = RandomGenerator((opts.img_size, opts.img_size))
    train_ds = SynapseDataset(opts.root_dir, split="train", transform=tr_transform, strict=True, verbose=False)
    train_loader = DataLoader(train_ds, batch_size=opts.batch_size, shuffle=True, num_workers=2, pin_memory=True)

    test_ds = SynapseDataset(opts.root_dir, split="test_vol", transform=None, strict=True, verbose=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=1, pin_memory=True)

    print("Train samples:", len(train_ds))
    print("Test volumes :", len(test_ds))

    model = UNext(num_classes=C, input_channels=3, img_size=opts.img_size).to(device)

    ce_w, counts = estimate_ce_weights_from_loader(
        train_loader, C, device,
        max_batches=opts.ce_weight_batches,
        clamp_min=opts.ce_w_min,
        clamp_max=opts.ce_w_max,
    )
    print("Pixel counts:", counts.cpu().numpy().astype(np.int64))
    print("CE weights:", ce_w.detach().cpu().numpy())

    ce_loss_test = nn.CrossEntropyLoss(weight=ce_w, reduction="mean")
    dice_loss_test = MultiClassDiceLoss(include_background=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=opts.LR, weight_decay=opts.weight_decay)

    last_path = os.path.join(ckpt_dir, "model_last.pth")
    best_path = os.path.join(ckpt_dir, "model_best.pth")

    best_macro_dice = -np.inf
    early_stop_counter = 0

    def _fmt(x):
        return "" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{x}"

    for epoch in range(opts.NB_EPOCH):
        lr = optimizer.param_groups[0]["lr"]

        print("\n" + "=" * 80)
        print(f"Epoch {epoch}/{opts.NB_EPOCH - 1} | lr={lr:.6g}")
        print("=" * 80)

        # ====================================================
        # TRAIN 2D
        # ====================================================
        model.train()
        loss_sum = 0.0
        ce_sum = 0.0
        dice_sum = 0.0
        n_batches = 0

        aug_time_sum = 0.0
        step_time_sum = 0.0
        total_batch_time_sum = 0.0

        for samples in tqdm(train_loader, desc="TRAIN_2D", total=len(train_loader)):
            batch_t0 = time.perf_counter()

            images = samples["image"]
            labels = samples["label"]

            if images.dim() == 3:
                images = images.unsqueeze(1)
            if images.size(1) == 1:
                images = images.repeat(1, 3, 1, 1)

            images = images.float()
            labels = labels.long()

            aug_t0 = time.perf_counter()
            aug_imgs_cpu, aug_soft_labels_cpu = augment_batch_shared_weights(
                images,
                labels,
                num_classes=C,
                N_superpixels_min=opts.N_superpixels_min,
                N_superpixels_max=opts.N_superpixels_max,
                beta_cutmix=opts.beta_cutmix,
            )
            aug_t1 = time.perf_counter()

            imgs = aug_imgs_cpu.to(device, dtype=torch.float32, non_blocking=True)
            soft_targets = aug_soft_labels_cpu.to(device, dtype=torch.float32, non_blocking=True)

            step_t0 = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)

            loss_ce = soft_cross_entropy_loss(logits, soft_targets, class_weights=ce_w)
            loss_d = soft_multiclass_dice_loss(logits, soft_targets, include_background=False)
            loss = loss_ce + loss_d

            loss.backward()
            optimizer.step()

            step_t1 = time.perf_counter()
            batch_t1 = time.perf_counter()

            aug_time_sum += (aug_t1 - aug_t0)
            step_time_sum += (step_t1 - step_t0)
            total_batch_time_sum += (batch_t1 - batch_t0)

            loss_sum += float(loss.detach().cpu())
            ce_sum += float(loss_ce.detach().cpu())
            dice_sum += float(loss_d.detach().cpu())
            n_batches += 1

        train_loss = loss_sum / max(1, n_batches)
        train_ce = ce_sum / max(1, n_batches)
        train_dice_l = dice_sum / max(1, n_batches)

        avg_aug_time = aug_time_sum / max(1, n_batches)
        avg_step_time = step_time_sum / max(1, n_batches)
        avg_total_batch_time = total_batch_time_sum / max(1, n_batches)

        print(f"[TRAIN] Loss={train_loss:.6f} | CE={train_ce:.6f} | DiceLoss={train_dice_l:.6f}")
        print(f"[TIME ] Avg augmentation/batch    = {avg_aug_time:.4f}s")
        print(f"[TIME ] Avg forward+backward/batch = {avg_step_time:.4f}s")
        print(f"[TIME ] Avg total batch time       = {avg_total_batch_time:.4f}s")

        # ====================================================
        # TEST 2D
        # ====================================================
        test_per_class, test_losses = evaluate_on_test_2d(
            model, test_loader, C, opts.img_size, device, ce_loss_test, dice_loss_test
        )
        test_loss, test_ce, test_dice_l = test_losses

        dice_vals = [test_per_class[c][0] for c in range(1, C)]
        jac_vals = [test_per_class[c][1] for c in range(1, C)]
        hd_vals = [test_per_class[c][2] for c in range(1, C)]

        test_macro_dice = float(np.nanmean(dice_vals)) if len(dice_vals) > 0 else np.nan
        test_macro_jaccard = float(np.nanmean(jac_vals)) if len(jac_vals) > 0 else np.nan
        test_macro_hd95 = float(np.nanmean(hd_vals)) if len(hd_vals) > 0 else np.nan

        print(
            f"[TEST_2D] Loss={test_loss:.6f} | CE={test_ce:.6f} | DiceLoss={test_dice_l:.6f} "
            f"| MacroDice={test_macro_dice:.6f} | MacroJac={test_macro_jaccard:.6f} | MacroHD95={test_macro_hd95:.6f}"
        )
        for c in range(1, C):
            d, j, h = test_per_class.get(c, (np.nan, np.nan, np.nan))
            print(f"[TEST_2D] Class {c:02d}: Dice={_fmt(d)} | Jac={_fmt(j)} | HD95={_fmt(h)}")

        torch.save(model.state_dict(), last_path)
        print("Saved last checkpoint:", last_path)

        improved = test_macro_dice > best_macro_dice
        if improved:
            best_macro_dice = test_macro_dice
            early_stop_counter = 0
            torch.save(model.state_dict(), best_path)
            print("Saved best checkpoint:", best_path)
        else:
            early_stop_counter += 1

        print(f"[EARLY STOP] counter={early_stop_counter}/{opts.early_stop_patience} | best_macro_dice={best_macro_dice:.6f}")

        row = [
            str(epoch), f"{lr}",
            f"{train_loss}", f"{train_ce}", f"{train_dice_l}",
            f"{test_loss}", f"{test_ce}", f"{test_dice_l}",
            f"{test_macro_dice}", f"{test_macro_jaccard}", f"{test_macro_hd95}",
            f"{best_macro_dice}", f"{early_stop_counter}",
            f"{avg_aug_time}", f"{avg_step_time}", f"{avg_total_batch_time}"
        ]
        for c in range(1, C):
            d, j, h = test_per_class.get(c, (np.nan, np.nan, np.nan))
            row += [_fmt(d), _fmt(j), _fmt(h)]
        append_csv(csv_path, header, ",".join(row) + "\n")

        if early_stop_counter >= opts.early_stop_patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    print("Training finished.")


if __name__ == "__main__":
    main()