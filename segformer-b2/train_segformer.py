import argparse
import logging
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision.transforms.functional import normalize
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation, get_cosine_schedule_with_warmup

from utils.data_loading import BasicDataset

dir_img = Path('/home/artur/Desktop/AI_2027_fall/project_related/Pytorch-UNet/xyz_draft/data_goose/imgs/')
dir_mask = Path('/home/artur/Desktop/AI_2027_fall/project_related/Pytorch-UNet/xyz_draft/data_goose/masks_12class/')
dir_checkpoint = Path('/home/artur/Desktop/AI_2027_fall/project_related/Pytorch-UNet/checkpoints_segformer/')

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def compute_miou(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 12):
    """Accumulates intersection and union per class across batches."""
    inter = torch.zeros(num_classes, dtype=torch.float64)
    union = torch.zeros(num_classes, dtype=torch.float64)
    for cls in range(num_classes):
        pred_c = (preds == cls)
        targ_c = (targets == cls)
        inter[cls] = (pred_c & targ_c).sum().item()
        union[cls] = (pred_c | targ_c).sum().item()
    return inter, union


def train_segformer(epochs: int, batch_size: int, lr: float, img_scale: float, val_percent: float = 0.1):
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dir_checkpoint.mkdir(parents=True, exist_ok=True)

    dataset = BasicDataset(dir_img, dir_mask, img_scale)
    n_val = int(len(dataset) * val_percent)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(0))

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = SegformerForSemanticSegmentation.from_pretrained(
        'nvidia/segformer-b2-finetuned-cityscapes-1024-1024',
        num_labels=12,
        ignore_mismatched_sizes=True,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.05 * total_steps), num_training_steps=total_steps)

    best_miou = 0.0
    logging.info(f'Training SegFormer-B2 | Train: {n_train} | Val: {n_val} | Scale: {img_scale} | Batch: {batch_size} | LR: {lr}')

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in tqdm(train_loader, desc=f'Epoch {epoch}/{epochs} [Train]'):
            images = normalize(batch['image'].to(device, dtype=torch.float32), IMAGENET_MEAN, IMAGENET_STD)
            masks = batch['mask'].to(device, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                outputs = model(pixel_values=images, labels=masks)
                loss = outputs.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()

        model.eval()
        total_inter = torch.zeros(12, dtype=torch.float64)
        total_union = torch.zeros(12, dtype=torch.float64)

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f'Epoch {epoch}/{epochs} [Val]'):
                images = normalize(batch['image'].to(device, dtype=torch.float32), IMAGENET_MEAN, IMAGENET_STD)
                masks = batch['mask'].cpu()

                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    logits = model(pixel_values=images).logits

                logits_up = F.interpolate(logits, size=masks.shape[-2:], mode='bilinear', align_corners=False)
                preds = logits_up.argmax(dim=1).cpu()
                inter, union = compute_miou(preds, masks, num_classes=12)
                total_inter += inter
                total_union += union

        valid_classes = total_union > 0
        per_class_iou = torch.where(valid_classes, total_inter / total_union, torch.nan)
        miou = torch.nanmean(per_class_iou).item() * 100

        logging.info(f'Epoch {epoch:02d} | Train Loss: {train_loss / len(train_loader):.4f} | Val mIoU: {miou:.2f}%')
        logging.info(f'Per-class IoU (%): {[round(x, 1) if not np.isnan(x) else None for x in (per_class_iou * 100).tolist()]}')

        if miou > best_miou:
            best_miou = miou
            model.save_pretrained(dir_checkpoint / 'best_segformer_b2')
            logging.info(f'  -> Saved new best checkpoint (Val mIoU: {best_miou:.2f}%)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=6e-5)
    parser.add_argument('--scale', type=float, default=0.75)
    args = parser.parse_args()

    train_segformer(args.epochs, args.batch_size, args.lr, args.scale)
