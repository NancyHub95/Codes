import sys
import os
sys.path.append(os.path.abspath('/data5/nkozah/my_project'))
from networks.A1220_TransUnet_vit_seg_modeling_binary_base import VisionTransformer as ViT_seg
from networks.A1220_TransUnet_vit_seg_modeling_binary_base import CONFIGS as Configs_ViT_Seg
import utils
import random
import argparse
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from skimage import segmentation
from scipy import stats
from datasets.Glas_dataset import RandomGenerator,ValGenerator,ImageToImage2D
from metrics.stream_metrics_hd95_fast2 import dice_binary_class, IoU_binary_class, hd95Dan
import random
import cv2
import torch
import torch.nn as nn
import datetime 
from losses.DiceLoss import BinaryDiceLoss
from sklearn.model_selection import KFold
torch.cuda.set_device(0)

def make_print_to_file(path='./'):
    import sys
    import os
    import datetime

    class Logger(object):
        def __init__(self, filename="Default.log", path="./"):
            self.terminal = sys.stdout
            os.makedirs(path, exist_ok=True)  # <-- Ensure the path exists
            self.log = open(os.path.join(path, filename), "a", encoding='utf8')

        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)

        def flush(self):
            pass

    fileName = datetime.datetime.now().strftime('DAY%Y_%m_%d_')
    sys.stdout = Logger(fileName + 'Glas_TransUNet_new_aug.log', path=path)
make_print_to_file(path='./logs')

def get_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default='Glas',
                        choices=['Glas', 'MoNuSeg', 'ISIC2017T1','ISIC2017T1_Small'], help='Name of dataset')
    parser.add_argument("--test_dataset", type=str, default='/data5/nkozah/my_project/Data/GlaS/Test_Folder',
                        help="path to Dataset")
    parser.add_argument("--train_dataset", type=str, default='/data5/nkozah/my_project/Data/GlaS/Train_Folder',
                        help="path to Dataset")
    
    # Train Options
    parser.add_argument("--RESUME", type=bool, default=False)
    parser.add_argument("--START_EPOCH", type=int, default=0,
                        help="epoch number (default: 30k)")
    parser.add_argument("--NB_EPOCH", type=int, default=420,
                        help="epoch number (default: 30k)")
    parser.add_argument("--warmup_itrs", type=int, default=5,
                        help="epoch number (default: 1k)")
    parser.add_argument("--LR", type=float, default=0.0001,
                        help="learning rate (default: 0.01)")
    parser.add_argument("--lr_policy", type=str, default='poly', choices=['poly', 'step'],
                        help="learning rate scheduler policy")
    parser.add_argument("--crop_val", action='store_true', default=True, 
                        help='crop validation (default: False)')
    parser.add_argument("--batch_size", type=int, default=4,
                        help='batch size (default: 4)')
    parser.add_argument("--val_batch_size", type=int, default=8,
                        help='batch size for validation (default: 4)')
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--kfold", type=int, default=5)
    parser.add_argument("--loss_type", type=str, default='BCE',
                        choices=['cross_entropy', 'focal_loss', 'BCE'], help="loss type (default: False)")
    parser.add_argument("--gpu_id", type=str, default='0',help="GPU ID")
    parser.add_argument("--gpu_ids", type=list, default=[0],help="GPU ID")
    parser.add_argument("--weight_decay", type=float, default=5e-4,
                        help='weight decay (default: 1e-4)')
    parser.add_argument("--random_seed", type=int, default=1234,
                        help="random seed (default: 1)")
    ########################################
    parser.add_argument("--beta_cutmix", type=float, default=0.3)
    parser.add_argument("--cutmix_prob", type=float, default=1)
    parser.add_argument("--N_min", type=int, default=200)
    parser.add_argument("--N_max", type=int, default=400)
    parser.add_argument("--download", action='store_true', default=False,
                        help="download datasets")
    return parser


def rand_bnl(size, p_binom=0.3):
    brl = stats.bernoulli.rvs(p_binom, size=size, random_state=None) 
    (zero_idx,) = np.where(brl == int(1))
    return zero_idx


def augment_images_labels(images, labels, N_superpixels_min, N_superpixels_max, beta_cutmix=0.3):

    batch_size, C, H, W = images.shape
    augmented_images = torch.zeros_like(images, dtype=torch.float32)
    augmented_labels = torch.zeros_like(labels, dtype=torch.float32)

    rand_index = torch.randperm(batch_size)
    images = images[rand_index]
    labels = labels[rand_index]

    for i in range(batch_size):
        img1 = images[i].permute(1, 2, 0).cpu().numpy().astype(np.float64)
        img2 = images[(i + 1) % batch_size].permute(1, 2, 0).cpu().numpy().astype(np.float64)
        label1 = labels[i].cpu().numpy().astype(np.float64)
        label2 = labels[(i + 1) % batch_size].cpu().numpy().astype(np.float64)

        # Superpixel segmentation for img1
        N_1 = random.randint(N_superpixels_min, N_superpixels_max)
        SuperP_map_1 = segmentation.slic(img1, n_segments=N_1, compactness=8, start_label=1)
        SuperP_map_1 = SuperP_map_1 + 10000  # to avoid overlap with second image superpixels
        SuperP_map_1_value = np.unique(SuperP_map_1)
        nb_SuperP_1 = len(SuperP_map_1_value)

        # Superpixel segmentation for img2
        N_2 = random.randint(N_superpixels_min, N_superpixels_max)
        SuperP_map_2 = segmentation.slic(img2, n_segments=N_2, compactness=8, start_label=1)
        SuperP_map_2_value = np.unique(SuperP_map_2)
        nb_SuperP_2 = len(SuperP_map_2_value)

        # Create binary mask M1 for img1 (vectorized)
        sel_region_idx_M1 = rand_bnl(p_binom=beta_cutmix, size=nb_SuperP_1)
        binary_mask_M1 = np.isin(SuperP_map_1, SuperP_map_1_value[sel_region_idx_M1]).astype(np.float64)

        # Create binary mask M2 for img2 (vectorized)
        sel_region_idx_M2 = rand_bnl(p_binom=beta_cutmix, size=nb_SuperP_2)
        binary_mask_M2 = np.isin(SuperP_map_2, SuperP_map_2_value[sel_region_idx_M2]).astype(np.float64)

        # Compute saliency maps
        saliency = cv2.saliency.StaticSaliencyFineGrained_create()
        _, SA_1 = saliency.computeSaliency(img1.astype(np.uint8))
        _, SA_2 = saliency.computeSaliency(img2.astype(np.uint8))

        epsilon = 1e-8
        SA_sum = SA_1 + SA_2 + epsilon
        SA_1_2 = SA_1 / SA_sum
        SA_2_1 = SA_2 / SA_sum

        # Average saliency per superpixel for img2 (vectorized)
        avg_SA_2 = np.zeros((H, W))
        for v in range(nb_SuperP_2):
            mask = (SuperP_map_2 == SuperP_map_2_value[v])
            if mask.any():
                avg_val = np.mean(SA_2_1[mask])
                avg_SA_2[mask] = avg_val
        normalized_avg_SA_2 = (avg_SA_2 - avg_SA_2.min()) / (avg_SA_2.max() - avg_SA_2.min() + epsilon)

        # VECTORIZED blending - replaces nested pixel loops
        # Expand dimensions for broadcasting: (H, W, 1) for images, (H, W) for labels
        SA_1_2_expanded = SA_1_2[:, :, np.newaxis]  # (H, W, 1)
        SA_2_1_expanded = SA_2_1[:, :, np.newaxis]  # (H, W, 1)
        binary_mask_M1_expanded = binary_mask_M1[:, :, np.newaxis]  # (H, W, 1)
        binary_mask_M2_expanded = binary_mask_M2[:, :, np.newaxis]  # (H, W, 1)
        normalized_avg_SA_2_expanded = normalized_avg_SA_2[:, :, np.newaxis]  # (H, W, 1)
        
        # Case masks
        both_zero = (binary_mask_M1 == 0) & (binary_mask_M2 == 0)  # (H, W)
        both_zero_expanded = both_zero[:, :, np.newaxis]  # (H, W, 1)
        saliency_zero = (SA_1_2 == 0) & (SA_2_1 == 0)  # (H, W)
        saliency_zero_expanded = saliency_zero[:, :, np.newaxis]  # (H, W, 1)
        
        m1_only = (binary_mask_M1 == 1) & (binary_mask_M2 == 0)  # (H, W)
        m1_only_expanded = m1_only[:, :, np.newaxis]  # (H, W, 1)
        
        m2_only = (binary_mask_M1 == 0) & (binary_mask_M2 == 1)  # (H, W)
        m2_only_expanded = m2_only[:, :, np.newaxis]  # (H, W, 1)
        
        both_one = (binary_mask_M1 == 1) & (binary_mask_M2 == 1)  # (H, W)
        both_one_expanded = both_one[:, :, np.newaxis]  # (H, W, 1)
        
        # Initialize output
        Augmented_image = np.zeros((H, W, C), dtype=np.float64)
        Augmented_label = np.zeros((H, W), dtype=np.float64)
        
        # Case 1: m1=0, m2=0, SA both zero -> 50/50 blend
        mask_case1 = both_zero_expanded & saliency_zero_expanded
        Augmented_image += mask_case1 * (0.5 * img1 + 0.5 * img2)
        Augmented_label += (both_zero & saliency_zero) * (0.5 * label1 + 0.5 * label2)
        
        # Case 2: m1=0, m2=0, SA not both zero -> saliency-weighted blend
        mask_case2 = both_zero_expanded & (~saliency_zero_expanded)
        Augmented_image += mask_case2 * (SA_1_2_expanded * img1 + SA_2_1_expanded * img2)
        Augmented_label += (both_zero & (~saliency_zero)) * (SA_1_2 * label1 + SA_2_1 * label2)
        
        # Case 3: m1=1, m2=0 -> use img1/label1
        Augmented_image += m1_only_expanded * img1
        Augmented_label += m1_only * label1
        
        # Case 4: m1=0, m2=1 -> use img2/label2
        Augmented_image += m2_only_expanded * img2
        Augmented_label += m2_only * label2
        
        # Case 5: m1=1, m2=1 -> weighted blend using normalized saliency
        Augmented_image += both_one_expanded * ((1 - normalized_avg_SA_2_expanded) * img1 + normalized_avg_SA_2_expanded * img2)
        Augmented_label += both_one * ((1 - normalized_avg_SA_2) * label1 + normalized_avg_SA_2 * label2)
        
        augmented_images[i] = torch.from_numpy(Augmented_image.transpose(2, 0, 1).astype(np.float32))
        augmented_labels[i] = torch.from_numpy(Augmented_label[np.newaxis, :, :].astype(np.float32))

    return augmented_images, augmented_labels



def validate(model, loader, device):
    model.eval()
    with torch.no_grad():
        iou, dice, hd95_sum, hd95_count, count = 0, 0, 0, 0, 0

        for i, (samples, _) in tqdm(enumerate(loader)):
            images = samples['image'].to(device, dtype=torch.float32)
            labels = samples['label'].to(device, dtype=torch.float32)  # Use float32 for comparison

            count += images.shape[0]

            outputs = model(images)

            binary_outputs = (outputs > 0.5).float()  # Binarizing outputs

            dice += dice_binary_class(outputs, labels)
            iou += IoU_binary_class(outputs, labels)

            # Compute HD95 only if both masks contain objects
            for j in range(binary_outputs.size(0)):
                if binary_outputs[j].sum() > 0 and labels[j].sum() > 0:
                    hd95_value = hd95Dan(binary_outputs[j].unsqueeze(0), labels[j].unsqueeze(0))
                    hd95_sum += hd95_value
                    hd95_count += 1

        dice = dice / count
        iou = iou / count
        hd95_avg = hd95_sum / hd95_count if hd95_count > 0 else float('inf')  # Average HD95

    return iou, dice, hd95_avg


results_out_dir = './Results_out/'
if not os.path.exists(results_out_dir):
    os.makedirs(results_out_dir)

def main():
    opts = get_argparser().parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device: %s" % device)

    # Setup random seed
    torch.manual_seed(opts.random_seed)
    np.random.seed(opts.random_seed)
    random.seed(opts.random_seed)

    if opts.dataset == "Synapse":
        filelists = os.listdir(opts.train_dataset)
    else:
        filelists = os.listdir(opts.train_dataset+"/img")
    filelists = np.array(filelists)
    kfold = opts.kfold
    kf = KFold(n_splits=kfold, shuffle=True, random_state=opts.random_seed)

    for fold, (train_index, val_index) in enumerate(kf.split(filelists)):
        train_filelists = filelists[train_index]
        val_filelists = filelists[val_index]
        print("Fold: {}, Total Nums: {}, train: {}, val: {}".format(fold, len(filelists), len(train_filelists),
                                                                    len(val_filelists)))

        train_tf = RandomGenerator(output_size=[opts.img_size, opts.img_size])
        val_tf = ValGenerator(output_size=[opts.img_size, opts.img_size])
        train_dataset = ImageToImage2D_kfold(opts.train_dataset,
                                             train_tf,
                                             image_size=opts.img_size,
                                             filelists=train_filelists,
                                             task_name=opts.dataset)
        val_dataset = ImageToImage2D_kfold(opts.train_dataset,
                                           val_tf,
                                           image_size=opts.img_size,
                                           filelists=val_filelists,
                                           task_name=opts.dataset)
        train_loader = DataLoader(train_dataset,
                                  batch_size=opts.batch_size,
                                  shuffle=True)
        val_loader = DataLoader(val_dataset,
                                batch_size=opts.val_batch_size,
                                shuffle=True)
    
        os.makedirs('./checkpoints', exist_ok=True)
        model_name = './checkpoints/Glas_TransUNet_new_aug.pth'
        
        config_vit = Configs_ViT_Seg['R50-ViT-B_16']
        config_vit.n_classes = 1
        config_vit.n_skip = 3
        config_vit.patches.grid = (int(224 / 16), int(224 / 16))

        if len(opts.gpu_ids) > 1:
            if opts.RESUME:
                model = ViT_seg(config_vit, img_size=224, num_classes=1).cuda()
                model.load_from(weights=np.load(config_vit.pretrained_path))
                model.load_state_dict(torch.load(model_name))
            else:
                model = ViT_seg(config_vit, img_size=224, num_classes=1).cuda()
                model.load_from(weights=np.load(config_vit.pretrained_path))
            model = torch.nn.DataParallel(model)
        else:
            if opts.RESUME:
                model = ViT_seg(config_vit, img_size=224, num_classes=1).cuda()
                model.load_from(weights=np.load(config_vit.pretrained_path))
                model.load_state_dict(torch.load(model_name))
            else:
                model = ViT_seg(config_vit, img_size=224, num_classes=1).cuda()
                model.load_from(weights=np.load(config_vit.pretrained_path))

        # Set up criterion
        # criterion = utils.get_loss(opts.loss_type)
        if opts.loss_type == 'focal_loss':
            criterion_seg = utils.FocalLoss(ignore_index=255, size_average=True)
        elif opts.loss_type == 'cross_entropy':
            criterion_seg = nn.CrossEntropyLoss(ignore_index=255, reduction='mean')
        elif opts.loss_type == 'BCE':
            criterion_seg = nn.BCELoss(reduction='mean')
        criterion_dice = BinaryDiceLoss()

        tm = datetime.datetime.now().strftime('T' + '%m%d%H%M')
        results_file_name = results_out_dir + tm + 'Glas_TransUNet_new_aug_results%sFold_results.txt'%  (fold)

        best_dice, best_iou = 0, 0
        for epoch in range(opts.START_EPOCH, opts.NB_EPOCH):
            if epoch <= 4:
                if opts.LR >= 1:
                    warmup_lr = opts.LR * ((epoch + 1) / 5)
                    lr = warmup_lr
                else:
                    lr = opts.LR
            elif 4 < epoch <= 149:
                lr = opts.LR
            elif 149 < epoch <= 199:  # 50
                lr = opts.LR / 2
            elif 199 < epoch <= 249:  # 40
                lr = opts.LR / 4
            elif 249 < epoch <= 279:  # 30
                lr = opts.LR / 8
            elif 279 < epoch <= 309:  # 40
                lr = opts.LR / 10
            elif 309 < epoch <= 329:  # 40
                lr = opts.LR / 20
            elif 329 < epoch <= 349:  # 40
                lr = opts.LR / 50
            elif 349 < epoch <= 369:  # 40
                lr = opts.LR / 80
            elif 369 < epoch <= 399:  # 40
                lr = opts.LR / 100
            elif 399 < epoch <= 420:  # 40
                lr = opts.LR / 1000
            #print("current epoch:", epoch, "current lr:", lr)

            optimizer = torch.optim.AdamW(params=model.parameters(), lr=lr, weight_decay=opts.weight_decay)

            list_loss, list_loss_seg, list_loss_dice, list_loss_local = [], [], [], []
            for i, (samples, _) in tqdm(enumerate(train_loader)):
                images = samples['image']
                labels = samples['label']
                r = np.random.rand(1)  

                if r < opts.cutmix_prob:
                    optimizer.zero_grad()
                    images_New, labels_New= augment_images_labels(images, labels, opts.N_min, opts.N_max,beta_cutmix=opts.beta_cutmix)

                    imgs_aug = images_New.to(device, dtype=torch.float32)
                    lbs_aug = labels_New.to(device, dtype=torch.float32)
                    model.train()
                    out_seg = model(imgs_aug)
                    loss_seg = criterion_seg(out_seg, lbs_aug)
                    loss_dice = criterion_dice(out_seg, lbs_aug)
                    loss = loss_seg + loss_dice

                    list_loss.append(loss)
                    list_loss_seg.append(loss_seg)
                    list_loss_dice.append(loss_dice)
                else:
                    optimizer.zero_grad()
                    model.train()
                    images = images.to(device, dtype=torch.float32)
                    labels = labels.to(device, dtype=torch.float32)
                    outputs = model(images)
                    loss_seg = criterion_seg(outputs, labels)
                    loss_dice = criterion_dice(outputs, labels)
                    # loss_dice, loss_MSE = torch.zeros(1).cuda(), torch.zeros(1).cuda()
                    loss = loss_seg + loss_dice

                    list_loss.append(loss)
                    list_loss_seg.append(loss_seg)
                    list_loss_dice.append(loss_dice)
                loss.backward()
                optimizer.step()

            iou, dice, hd = validate(model=model, loader=val_loader, device=device)
            if len(list_loss) > 0:
                list_loss = torch.stack(list_loss).mean()
            else:
                list_loss = 0

            if len(list_loss_seg) > 0:
                list_loss_seg = torch.stack(list_loss_seg).mean()
            else:
                list_loss_seg = 0

            if len(list_loss_dice) > 0:
                list_loss_dice = torch.stack(list_loss_dice).mean()
            else:
                list_loss_dice = 0

            if len(list_loss_local) > 0:
                list_loss_local = torch.stack(list_loss_local).mean()
            else:
                list_loss_local = 0


            if dice > best_dice:  # save best model
                best_dice, best_iou = dice, iou
                if len(opts.gpu_ids) > 1:
                    torch.save(model.module.state_dict(), model_name)
                else:
                    torch.save(model.state_dict(), model_name)
                print(
                    "Fold %d, Epoch %d, Loss=%f, Loss_seg=%f, Loss_dice=%f,Loss_LOCAL=%f, mIoU=%f, Dice=%f, hd95=%f" %
                    (fold, epoch, list_loss, list_loss_seg, list_loss_dice, list_loss_local, iou, dice, hd))
            with open(results_file_name, 'a') as file:
                file.write(
                    'Fold %d, Epoch %d, Loss=%f, Loss_seg=%f, Loss_dice=%f,Loss_LOCAL=%f, mIoU=%f, Dice=%f, hd95=%f\n ' % 
                    (fold, epoch, list_loss, list_loss_seg, list_loss_dice,list_loss_local, iou, dice, hd))

        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
