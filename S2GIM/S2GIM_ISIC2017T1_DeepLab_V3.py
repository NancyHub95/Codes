import sys
import os
sys.path.append(os.path.abspath('/data5/nkozah/my_project'))
import DeepLab_network
import utils
import random
import argparse
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from skimage import segmentation
from scipy import stats
from datasets.ISIC2017T1_dataset import RandomGenerator,ValGenerator,ImageToImage2D
from metrics.stream_metrics_hd95_fast2 import dice_binary_class, IoU_binary_class, hd95
import random
import cv2
import torch
import torch.nn as nn
import datetime 
from losses.DiceLoss import BinaryDiceLoss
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
    sys.stdout = Logger(fileName + 'ISIC2017T1_DeeplabV3Plus_new_aug.log', path=path)
make_print_to_file(path='./logs')

def get_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default='ISIC2017T1',
                        choices=['Glas', 'MoNuSeg', 'ISIC2017T1','ISIC2017T1_Small'], help='Name of dataset')
    parser.add_argument("--test_dataset", type=str, default='/data5/nkozah/my_project/Data/ISIC2017T1/Test',
                        help="path to Dataset")
    parser.add_argument("--train_dataset", type=str, default='/data5/nkozah/my_project/Data/ISIC2017T1/Train',
                        help="path to Dataset")
    parser.add_argument("--validation_dataset", type=str, default='/data5/nkozah/my_project/Data/ISIC2017T1/Val',
                        help="path to Dataset")

    # Train Options
    parser.add_argument("--RESUME", type=bool, default=False)
    parser.add_argument("--START_EPOCH", type=int, default=0,
                        help="epoch number (default: 30k)")
    parser.add_argument("--NB_EPOCH", type=int, default=230,
                        help="epoch number (default: 30k)")
    parser.add_argument("--warmup_itrs", type=int, default=5,
                        help="epoch number (default: 1k)")
    parser.add_argument("--LR", type=float, default=0.0001,
                        help="learning rate (default: 0.001)")
    parser.add_argument("--step_size", type=int, default=10000)
    parser.add_argument("--crop_val", action='store_true', default=True, 
                        help='crop validation (default: False)')
    parser.add_argument("--batch_size", type=int, default=4,
                        help='batch size (default: 4)')
    parser.add_argument("--val_batch_size", type=int, default=8,
                        help='batch size for validation (default: 4)')
    parser.add_argument("--img_size", type=int, default=224)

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
    parser.add_argument("--N_min", type=int, default=30)
    parser.add_argument("--N_max", type=int, default=80)
    ########################################
    parser.add_argument("--download", action='store_true', default=False,
                        help="download datasets")
    available_models = sorted(name for name in DeepLab_network.modeling_binary_base.__dict__ if name.islower() and \
                              not (name.startswith("__") or name.startswith('_')) and callable(
                              DeepLab_network.modeling_binary_base.__dict__[name])
                              )
    parser.add_argument("--model", type=str, default='deeplabv3plus_resnet101',
                        choices=available_models, help='model name')
    parser.add_argument("--separable_conv", action='store_true', default=False,
                        help="apply separable conv to decoder and aspp")
    parser.add_argument("--output_stride", type=int, default=16, choices=[8, 16])
    return parser


def rand_bnl(size, p_binom=0.3):
    brl = stats.bernoulli.rvs(p_binom, size=size, random_state=None) 
    (zero_idx,) = np.where(brl == int(1))
    return zero_idx


def augment_images_labels(images, labels, N_superpixels_min, N_superpixels_max, beta_cutmix):

    batch_size, C, H, W = images.shape
    augmented_images = torch.zeros_like(images, dtype=torch.float64)
    augmented_labels = torch.zeros_like(labels, dtype=torch.float64)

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

        # Create binary mask M1 for img1
        sel_region_idx_M1 = rand_bnl(p_binom=beta_cutmix, size=nb_SuperP_1)
        binary_mask_M1 = np.zeros((H, W), dtype=np.uint8)
        for v in range(nb_SuperP_1):
            if v in sel_region_idx_M1:
                binary_mask_M1[SuperP_map_1 == SuperP_map_1_value[v]] = 1

        # Create binary mask M2 for img2
        sel_region_idx_M2 = rand_bnl(p_binom=beta_cutmix, size=nb_SuperP_2)
        binary_mask_M2 = np.zeros((H, W), dtype=np.uint8)
        for v in range(nb_SuperP_2):
            if v in sel_region_idx_M2:
                binary_mask_M2[SuperP_map_2 == SuperP_map_2_value[v]] = 1

        # Compute saliency maps
        saliency = cv2.saliency.StaticSaliencyFineGrained_create()
        _, SA_1 = saliency.computeSaliency(img1.astype(np.uint8))
        _, SA_2 = saliency.computeSaliency(img2.astype(np.uint8))

        epsilon = 1e-8
        SA_sum = SA_1 + SA_2 + epsilon
        SA_1_2 = SA_1 / SA_sum
        SA_2_1 = SA_2 / SA_sum

        # Average saliency per superpixel for img2
        avg_SA_2 = np.zeros((H, W))
        for v in range(nb_SuperP_2):
            mask = (SuperP_map_2 == SuperP_map_2_value[v])
            avg_val = np.mean(SA_2_1[mask])
            avg_SA_2[mask] = avg_val
        normalized_avg_SA_2 = (avg_SA_2 - avg_SA_2.min()) / (avg_SA_2.max() - avg_SA_2.min() + epsilon)

        # Output buffers
        Augmented_image = np.zeros((H, W, C), dtype=np.float64)
        Augmented_label = np.zeros((H, W), dtype=np.float64)  # 2D label

        # Pixel-wise blending
        for y in range(H):
            for x in range(W):
                m1 = binary_mask_M1[y, x]
                m2 = binary_mask_M2[y, x]
                if m1 == 0 and m2 == 0:
                    if SA_1_2[y, x] == 0 and SA_2_1[y, x] == 0:
                        Augmented_image[y, x, :] = 0.5 * img1[y, x, :] + 0.5 * img2[y, x, :]
                        Augmented_label[y, x] = 0.5 * label1[y, x] + 0.5 * label2[y, x]
                    else:
                        Augmented_image[y, x, :] = SA_1_2[y, x] * img1[y, x, :] + SA_2_1[y, x] * img2[y, x, :]
                        Augmented_label[y, x] = SA_1_2[y, x] * label1[y, x] + SA_2_1[y, x] * label2[y, x]
                elif m1 == 1 and m2 == 0:
                    Augmented_image[y, x, :] = img1[y, x, :]
                    Augmented_label[y, x] = label1[y, x]
                elif m1 == 0 and m2 == 1:
                    Augmented_image[y, x, :] = img2[y, x, :]
                    Augmented_label[y, x] = label2[y, x]
                elif m1 == 1 and m2 == 1:
                    weight = normalized_avg_SA_2[y, x]
                    Augmented_image[y, x, :] = (1 - weight) * img1[y, x, :] + weight * img2[y, x, :]
                    Augmented_label[y, x] = (1 - weight) * label1[y, x] + weight * label2[y, x]
        
        augmented_images[i] = torch.from_numpy(Augmented_image.transpose(2, 0, 1))
        augmented_labels[i] = torch.from_numpy(Augmented_label[np.newaxis, :, :])

    return augmented_images, augmented_labels



def validate(model, loader, device):
    model.eval()
    total_iou, total_dice, total_hd, total_samples = 0, 0, 0, 0

    with torch.no_grad():
        for i, (samples, _) in tqdm(enumerate(loader), total=len(loader),, disable=True):
            images = samples['image'].to(device, dtype=torch.float32)
            labels = samples['label'].to(device, dtype=torch.long)

            batch_size = images.shape[0]
            total_samples += batch_size
            
            outputs = model(images)
            outputsh = torch.sigmoid(model(images))  # Apply sigmoid for binary class probs

            total_dice += dice_binary_class(outputs, labels)
            total_iou += IoU_binary_class(outputs, labels)
            total_hd += hd95(outputsh, labels)  # Now returns avg HD over batch

    avg_dice = total_dice / total_samples
    avg_iou = total_iou / total_samples
    avg_hd = total_hd / total_samples

    return avg_iou, avg_dice, avg_hd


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

    train_tf = RandomGenerator(output_size=[opts.img_size, opts.img_size])
    val_tf = ValGenerator(output_size=[opts.img_size, opts.img_size])
    test_tf = ValGenerator(output_size=[opts.img_size, opts.img_size])

    train_dataset = ImageToImage2D(opts.train_dataset,
                                   train_tf,
                                   image_size=opts.img_size)
    val_dataset = ImageToImage2D(opts.validation_dataset,
                                 val_tf,
                                 image_size=opts.img_size)
    test_dataset = ImageToImage2D(opts.test_dataset,
                                  test_tf,
                                  image_size=opts.img_size)

    
    train_loader = DataLoader(train_dataset,
                              batch_size=opts.batch_size,
                              shuffle=True)
    val_loader = DataLoader(val_dataset,
                            batch_size=opts.val_batch_size,
                            shuffle=True)
    test_loader = DataLoader(test_dataset,
                             batch_size=opts.val_batch_size,
                             shuffle=False)
    print("Train, Validation, Test: ", len(train_dataset), len(val_dataset), len(test_dataset))
    
    os.makedirs('./checkpoints', exist_ok=True)
    model_name = './checkpoints/ISIC2017T1_DeeplabV3Plus_new_aug.pth'
    if len(opts.gpu_ids) > 1:
        if opts.RESUME:
            model = DeepLab_network.modeling_binary_base.__dict__[opts.model](output_stride=opts.output_stride)
            if opts.separable_conv and 'plus' in opts.model:
                DeepLab_network.convert_to_separable_conv(model.classifier)
            model.load_state_dict(torch.load(model_name))
        else:
            model = DeepLab_network.modeling_binary_base.__dict__[opts.model](output_stride=opts.output_stride)
            if opts.separable_conv and 'plus' in opts.model:
                DeepLab_network.convert_to_separable_conv(model.classifier)
        model = torch.nn.DataParallel(model)
    else:
        if opts.RESUME:
            model = DeepLab_network.modeling_binary_base.__dict__[opts.model](output_stride=opts.output_stride)
            if opts.separable_conv and 'plus' in opts.model:
                DeepLab_network.convert_to_separable_conv(model.classifier)
            model.load_state_dict(torch.load(model_name))
        else:
            model = DeepLab_network.modeling_binary_base.__dict__[opts.model](output_stride=opts.output_stride)
            if opts.separable_conv and 'plus' in opts.model:
                DeepLab_network.convert_to_separable_conv(model.classifier)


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
    results_file_name = results_out_dir + tm + 'ISIC2017T1_DeeplabV3Plus_new_aug_results.txt'

    best_dice, best_iou = 0.0, 0.0
    for epoch in range(opts.START_EPOCH, opts.NB_EPOCH):
        if epoch <= 4:
            if opts.LR >= 0.00001:
                warmup_lr = opts.LR * ((epoch + 1) / 5)
                lr = warmup_lr
            else:
                lr = opts.LR
        elif 4 < epoch <= 149:
            lr = opts.LR
        elif 149 < epoch <= 169:  # 50
            lr = opts.LR / 2
        elif 169 < epoch <= 189:  # 40
            lr = opts.LR / 4
        elif 189 < epoch <= 209:  # 30
            lr = opts.LR / 8
        elif 209 < epoch <= 219:  # 40
            lr = opts.LR / 10
        elif 219 < epoch <= 230:  # 40
            lr = opts.LR / 100
        print("current epoch:", epoch, "current lr:", lr)

        optimizer = torch.optim.AdamW(params=model.parameters(), lr=lr, weight_decay=opts.weight_decay)

        list_loss, list_loss_seg, list_loss_dice, list_loss_local = [], [], [], []
        for i, (samples, _) in tqdm(enumerate(train_loader)):
            images = samples['image']
            labels = samples['label']
            r = np.random.rand(1)  

            if r < opts.cutmix_prob: #dan doesn't use cutmix prob in this model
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
                "Epoch %d, Loss=%f, Loss_seg=%f, Loss_dice=%f,Loss_LOCAL=%f, mIoU=%f, Dice=%f, hd95=%f" %
                (epoch, list_loss, list_loss_seg, list_loss_dice, list_loss_local, iou, dice, hd))
        with open(results_file_name, 'a') as file:
            file.write(
                'Epoch %d, Loss=%f, Loss_seg=%f, Loss_dice=%f,Loss_LOCAL=%f, mIoU=%f, Dice=%f, hd95=%f \n ' % (
                    epoch, list_loss, list_loss_seg, list_loss_dice,list_loss_local, iou, dice, hd))

    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
