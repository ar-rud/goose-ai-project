"""SegFormer test evaluation, scored the SAME way as the U-Net notebook (test.ipynb).

U-Net protocol (reproduced here as protocol A):
  * prediction and ground truth compared at the ORIGINAL image resolution
    (predict.py upsamples its output back to the full image size)
  * IoU computed PER IMAGE and PER CLASS; images where the class is neither in
    the ground truth nor in the prediction (union == 0) are skipped
  * per-class score = mean of the per-image IoUs
  * overall mIoU = nanmean over all 12 classes, void included

Extra numbers printed for context:
  * protocol A, 11 classes (void excluded)   <- fair headline number for slides
  * protocol B, pooled IoU (the old SegFormer script's method), 12 and 11 classes

Predicted masks are also saved as <stem>_prediction.png (class ids 0..11, full size),
so the U-Net notebook cells 6-8 can be run on them unchanged as a cross-check.
"""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import normalize
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation

TEST_DIR = Path('/home/artur/Desktop/AI_2027_fall/project_related/Pytorch-UNet/xyz_draft/data_goose/test')
dir_img = TEST_DIR / 'imgs'
dir_mask = TEST_DIR / 'masks_12class' 

ckpt_dir = Path('/home/artur/Desktop/AI_2027_fall/project_related/Pytorch-UNet/checkpoints_segformer/best_segformer_b2')
out_dir = Path('./segformer_test_results')
pred_dir = out_dir / 'predictions' 

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

NUM_CLASSES = 12
VOID = 7
CLASS_NAMES = ['vegetation', 'terrain', 'sky', 'construction', 'vehicle', 'road',
               'object', 'void', 'sign', 'human', 'water', 'animal']

PALETTE = np.array([
    [127, 150, 143], [255, 20, 126], [220, 140, 126], [158, 122, 186],
    [0, 75, 73], [162, 0, 75], [209, 216, 0], [255, 212, 234],
    [182, 191, 84], [138, 168, 255], [148, 162, 185], [74, 62, 101],
], dtype=np.uint8)


def colorize(mask_np):
    return PALETTE[np.clip(mask_np, 0, NUM_CLASSES - 1)]


def find_mask_path(img_path: Path, mask_dir: Path) -> Path:
    direct = mask_dir / img_path.name
    if direct.exists():
        return direct
    goose_name = mask_dir / img_path.name.replace('_windshield_vis', '_labelids')
    if goose_name.exists():
        return goose_name
    matches = list(mask_dir.glob(f'{img_path.stem}*'))
    if matches:
        return matches[0]
    raise FileNotFoundError(f'No matching mask for {img_path.name} in {mask_dir}')


def main(num_visual_samples: int = 8, target_width: int = 768, save_predictions: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_predictions:
        pred_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = SegformerForSemanticSegmentation.from_pretrained(ckpt_dir).to(device).eval()

    img_paths = sorted(p for p in dir_img.iterdir() if p.is_file())
    if not img_paths:
        raise RuntimeError(f'No images found in {dir_img}')
    vis_indices = set(np.linspace(0, len(img_paths) - 1,
                                  num=min(num_visual_samples, len(img_paths)), dtype=int).tolist())

    per_image_iou = {c: [] for c in range(NUM_CLASSES)}  
    pooled_inter = np.zeros(NUM_CLASSES, dtype=np.float64)  
    pooled_union = np.zeros(NUM_CLASSES, dtype=np.float64)
    inference_times = []

    with torch.no_grad():
        for idx, img_path in enumerate(tqdm(img_paths, desc='Evaluating on test set')):
            mask_path = find_mask_path(img_path, dir_mask)
            pil_img = Image.open(img_path).convert('RGB')
            gt_mask = np.array(Image.open(mask_path), dtype=np.int64)  # ORIGINAL resolution
            gt_h, gt_w = gt_mask.shape[:2]

            w, h = pil_img.size
            new_w = target_width
            new_h = int(round(h * (new_w / w) / 32) * 32)
            pil_in = pil_img.resize((new_w, new_h), Image.BILINEAR)

            img_np = np.array(pil_in, dtype=np.float32) / 255.0
            img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device)
            img_norm = normalize(img_tensor, IMAGENET_MEAN, IMAGENET_STD)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                logits = model(pixel_values=img_norm).logits
            if device.type == 'cuda':
                torch.cuda.synchronize()
            inference_times.append((time.perf_counter() - t0) * 1000.0)

            logits_up = F.interpolate(logits.float(), size=(gt_h, gt_w), mode='bilinear', align_corners=False)
            pred_mask = logits_up.argmax(dim=1)[0].cpu().numpy()

            for c in range(NUM_CLASSES):
                pred_c = pred_mask == c
                gt_c = gt_mask == c
                inter = np.logical_and(pred_c, gt_c).sum()
                union = np.logical_or(pred_c, gt_c).sum()
                pooled_inter[c] += inter
                pooled_union[c] += union
                if union > 0:                      
                    per_image_iou[c].append(inter / union)

            if save_predictions:
                Image.fromarray(pred_mask.astype(np.uint8)).save(pred_dir / f'{img_path.stem}_prediction.png')
            if idx in vis_indices:
                rgb = np.array(pil_img.resize((gt_w, gt_h), Image.BILINEAR), dtype=np.uint8)
                strip = np.concatenate([rgb, colorize(gt_mask), colorize(pred_mask)], axis=1)
                Image.fromarray(strip).save(out_dir / f'{img_path.stem}_pred.png')

    a = np.array([np.mean(per_image_iou[c]) if per_image_iou[c] else np.nan for c in range(NUM_CLASSES)])
    b = np.array([pooled_inter[c] / pooled_union[c] if pooled_union[c] > 0 else np.nan for c in range(NUM_CLASSES)])
    keep11 = [c for c in range(NUM_CLASSES) if c != VOID]

    avg_ms = float(np.mean(inference_times[5:])) if len(inference_times) > 5 else float(np.mean(inference_times))

    print('\n' + '=' * 66)
    print(f'TEST SET EVALUATION ({len(img_paths)} images, full-resolution scoring)')
    print('=' * 66)
    print(f'{"class":<16}| {"A: mean per-image":>18} | {"B: pooled":>10}')
    print('-' * 66)
    for c in range(NUM_CLASSES):
        tag = ' (void)' if c == VOID else ''
        print(f'{c:>2}: {CLASS_NAMES[c] + tag:<12}| {a[c]:>18.4f} | {b[c]:>10.4f}')
    print('-' * 66)
    print(f'A  U-Net protocol, 12 classes incl. void : {np.nanmean(a):.4f}   <- compare with U-Net 0.3027')
    print(f'A  U-Net protocol, 11 classes excl. void : {np.nanmean(a[keep11]):.4f}   <- compare with U-Net 0.2469')
    print(f'B  pooled IoU,     12 classes incl. void : {np.nanmean(b):.4f}')
    print(f'B  pooled IoU,     11 classes excl. void : {np.nanmean(b[keep11]):.4f}   (old SegFormer number)')
    print(f'Avg inference latency: {avg_ms:.2f} ms/img ({1000.0 / avg_ms:.1f} FPS), input width {target_width}')
    print(f'Predictions saved to: {pred_dir.resolve()}')
    print('=' * 66)


if __name__ == '__main__':
    main(num_visual_samples=8, target_width=768, save_predictions=True)