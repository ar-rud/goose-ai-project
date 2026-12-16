import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import normalize
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation

# CHANGE PATHES
TEST_DIR = Path('/home/artur/Desktop/AI_2027_fall/project_related/Pytorch-UNet/xyz_draft/data_goose/test')
dir_img = TEST_DIR / 'imgs'
dir_mask = TEST_DIR / 'masks_12class'

ckpt_dir = Path('/home/artur/Desktop/AI_2027_fall/project_related/Pytorch-UNet/checkpoints_segformer/best_segformer_b2')
out_dir = Path('./segformer_test_results')

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASS_NAMES = [
    '0: vegetation',
    '1: terrain',
    '2: sky',
    '3: construction',
    '4: vehicle',
    '5: road',
    '6: object',
    '7: void (ignored)',
    '8: sign',
    '9: human',
    '10: water',
    '11: animal',
]

PALETTE = np.array([
    [127, 150, 143],
    [255, 20, 126], 
    [220, 140, 126], 
    [158, 122, 186],
    [0, 75, 73],  
    [162, 0, 75],  
    [209, 216, 0],   
    [255, 212, 234],
    [182, 191, 84],  
    [138, 168, 255], 
    [148, 162, 185],
    [74, 62, 101],  
], dtype=np.uint8)


def colorize(mask_np: np.ndarray) -> np.ndarray:
    return PALETTE[np.clip(mask_np, 0, len(PALETTE) - 1)]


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
    raise FileNotFoundError(f'No matching mask found for {img_path.name} in {mask_dir}')


def main(num_visual_samples: int = 8, target_width: int = 768, ignore_class: int = 7):
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = SegformerForSemanticSegmentation.from_pretrained(ckpt_dir).to(device).eval()

    img_paths = sorted([p for p in dir_img.iterdir() if p.is_file()])
    if not img_paths:
        raise RuntimeError(f'No images found in {dir_img}')

    vis_indices = set(np.linspace(0, len(img_paths) - 1, num=min(num_visual_samples, len(img_paths)), dtype=int).tolist())

    total_inter = np.zeros(12, dtype=np.float64)
    total_union = np.zeros(12, dtype=np.float64)
    inference_times = []

    with torch.no_grad():
        for idx, img_path in enumerate(tqdm(img_paths, desc='Evaluating on test set')):
            mask_path = find_mask_path(img_path, dir_mask)

            pil_img = Image.open(img_path).convert('RGB')
            pil_mask = Image.open(mask_path)

            w, h = pil_img.size
            new_w = target_width
            new_h = int(round(h * (new_w / w) / 32) * 32)

            pil_img_res = pil_img.resize((new_w, new_h), Image.BILINEAR)
            pil_mask_res = pil_mask.resize((new_w, new_h), Image.NEAREST)

            img_np = np.array(pil_img_res, dtype=np.float32) / 255.0
            gt_mask = np.array(pil_mask_res, dtype=np.int64)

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

            logits_up = F.interpolate(logits, size=(new_h, new_w), mode='bilinear', align_corners=False)
            pred_mask = logits_up.argmax(dim=1)[0].cpu().numpy()

            for cls in range(12):
                pred_c = (pred_mask == cls)
                gt_c = (gt_mask == cls)
                total_inter[cls] += np.logical_and(pred_c, gt_c).sum()
                total_union[cls] += np.logical_or(pred_c, gt_c).sum()

            if idx in vis_indices:
                rgb_vis = np.array(pil_img_res, dtype=np.uint8)
                combined = np.concatenate([rgb_vis, colorize(gt_mask), colorize(pred_mask)], axis=1)
                Image.fromarray(combined).save(out_dir / f'{img_path.stem}_pred.png')

    print('\n' + '=' * 52)
    print(f'TEST SET EVALUATION ({len(img_paths)} images @ {new_w}x{new_h})')
    print('=' * 52)

    valid_ious = []
    for cls in range(12):
        if total_union[cls] > 0:
            iou = (total_inter[cls] / total_union[cls]) * 100.0
            iou_str = f'{iou:6.2f}%'
            if cls != ignore_class:
                valid_ious.append(iou)
        else:
            iou_str = '   N/A (not present in test)'
        print(f'{CLASS_NAMES[cls]:<20} | IoU: {iou_str}')

    miou_11 = float(np.mean(valid_ious))
    avg_ms = float(np.mean(inference_times[5:])) if len(inference_times) > 5 else float(np.mean(inference_times))

    print('-' * 52)
    print(f'mIoU (11 classes, excluding void): {miou_11:.2f}%')
    print(f'Avg Inference Latency:             {avg_ms:.2f} ms/img ({1000.0 / avg_ms:.1f} FPS)')
    print(f'Visual comparisons saved to:       {out_dir.resolve()}')
    print('=' * 52)


if __name__ == '__main__':
    main(num_visual_samples=8, target_width=768, ignore_class=7)
