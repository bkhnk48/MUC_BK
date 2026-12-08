import argparse
import copy
import glob
import io
import os
import zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torchvision
from tqdm import tqdm

from common.pose_nets.config import cfg
from common.pose_nets.fuse import Fusion_Net
from common.pose_nets.smpler_x import get_model
from common.utils.human_models import smpl_x
from common.utils.preprocessing import gen_trans_from_patch_cv, process_bbox
from common.utils.transforms import rigid_align

# Map smpl_x.joints_name (137) -> Harmony4D COCO-17 order
COCO17_FROM_SMPLX137 = [24, 22, 23, 20, 21, 8, 9, 10, 11, 12, 13, 1, 2, 3, 4, 5, 6]


def detect_persons_batch(detector, frames_rgb, max_people=2, score_thr=0.5, det_width=960, chunk=10):
    """Downscale 4K -> det_width + uint8 PCIe transfer before Faster R-CNN (60x less CPU/PCIe)."""
    outs, scales = [], []
    for i in range(0, len(frames_rgb), chunk):
        batch = []
        for f in frames_rgb[i:i + chunk]:
            h, w = f.shape[:2]
            s = min(1.0, det_width / w)
            scales.append(s)
            small = cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR) if s < 1.0 else f
            batch.append(torch.from_numpy(small).to('cuda', non_blocking=True).permute(2, 0, 1).float() / 255.0)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            outs.extend(detector(batch))
    all_boxes = []
    for fr, out, s in zip(frames_rgb, outs, scales):
        keep = (out['labels'] == 1) & (out['scores'] >= score_thr)
        boxes = out['boxes'][keep].detach().float().cpu().numpy() / s
        scores = out['scores'][keep].detach().float().cpu().numpy()
        h, w = fr.shape[:2]
        xywh = []
        for x1, y1, x2, y2 in boxes[np.argsort(-scores)[:max_people]]:
            b = process_bbox(np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32), w, h, ratio=cfg.bbox_ratio)
            if b is not None:
                xywh.append(b)
        all_boxes.append(xywh)
    return all_boxes


def crop_to_tensor(frame_rgb, bbox):
    """Warp directly from uint8 without copying the full 4K float32 frame."""
    cx, cy = float(bbox[0] + 0.5 * bbox[2]), float(bbox[1] + 0.5 * bbox[3])
    h_out, w_out = cfg.input_img_shape
    trans = gen_trans_from_patch_cv(cx, cy, float(bbox[2]), float(bbox[3]), w_out, h_out, 1.0, 0.0)
    patch = cv2.warpAffine(frame_rgb, trans, (w_out, h_out), flags=cv2.INTER_LINEAR)
    return torch.from_numpy(patch).to('cuda', non_blocking=True).permute(2, 0, 1).unsqueeze(0).float() / 255.0


def match_two_people(ref_poses, cand_poses):
    """Match 1-2 detected people in a view to reference people via view-invariant 3D body_pose L2."""
    n_ref, n_cand = len(ref_poses), len(cand_poses)
    if n_ref == 0 or n_cand == 0:
        return {}
    if n_ref == 1:
        best = int(np.argmin([np.linalg.norm(ref_poses[0] - c) for c in cand_poses]))
        return {0: best}
    if n_cand == 1:
        best = int(np.argmin([np.linalg.norm(r - cand_poses[0]) for r in ref_poses]))
        return {best: 0}
    c01 = np.linalg.norm(ref_poses[0] - cand_poses[0]) + np.linalg.norm(ref_poses[1] - cand_poses[1])
    c10 = np.linalg.norm(ref_poses[0] - cand_poses[1]) + np.linalg.norm(ref_poses[1] - cand_poses[0])
    return {0: 0, 1: 1} if c01 <= c10 else {0: 1, 1: 0}


def smplx_to_coco17(smplx_layer, fused_pose, shape, expr):
    b = fused_pose.shape[0]
    zero = torch.zeros((b, 3), device=fused_pose.device)
    out = smplx_layer(
        betas=shape, body_pose=fused_pose[:, :63], global_orient=zero,
        left_hand_pose=fused_pose[:, 63:108], right_hand_pose=fused_pose[:, 108:153],
        jaw_pose=fused_pose[:, 153:156], leye_pose=zero, reye_pose=zero, expression=expr,
    )
    joints137 = out.joints[0, smpl_x.joint_idx, :].detach().cpu().numpy()
    return joints137[COCO17_FROM_SMPLX137]  # (17, 3) meters


def pa_mpjpe_mm(pred17, gt17_with_conf):
    valid = gt17_with_conf[:, 3] > 0
    if valid.sum() < 4:
        return None
    gt = gt17_with_conf[valid, :3]
    pr = rigid_align(pred17[valid], gt)
    return float(np.mean(np.sqrt(np.sum((pr - gt) ** 2, axis=1))) * 1000.0)


def load_gt_poses3d(gt_zip_path):
    gt = {}
    with zipfile.ZipFile(gt_zip_path) as zf:
        for name in zf.namelist():
            if name.endswith('.npy'):
                ts = int(os.path.splitext(os.path.basename(name))[0])
                gt[ts] = np.load(io.BytesIO(zf.read(name)), allow_pickle=True).item()
    return gt


def build_net(encoder_setting, muc_ckpt, srn_loss=False):
    cfg.set_args('0', '3e-5')
    cfg.set_additional_args(
        encoder_setting=encoder_setting, dataset='rich',
        froze=True, jrn_loss=True, srn_loss=srn_loss, full_test=False,
    )
    encoder = get_model('test')
    if os.path.isfile(cfg.pretrained_model_path):
        ckpt = torch.load(cfg.pretrained_model_path, map_location='cpu', weights_only=False)
        sd = OrderedDict()
        for k, v in ckpt['network'].items():
            k = k.replace('module.backbone', 'module.encoder') \
                 .replace('body_rotation_net', 'body_regressor') \
                 .replace('hand_rotation_net', 'hand_regressor') \
                 .replace('module.', '')
            sd[k] = v
        encoder.load_state_dict(sd, strict=False)

    net = Fusion_Net(encoder, 'rich')
    if muc_ckpt and os.path.isfile(muc_ckpt):
        net.load_state_dict(torch.load(muc_ckpt, map_location='cpu', weights_only=False), strict=False)
        print(f'Loaded MUC checkpoint: {muc_ckpt}')
    else:
        assert os.path.isfile(cfg.pretrained_model_path), 'Need either --ckpt (rich.pt/human36m.pt) or pretrained SMPLer-X!'
        print('Warning: no MUC fusion checkpoint loaded (using base SMPLer-X + init Fusion_Net)')
    return net.cuda().eval()


@torch.no_grad()
def infer_sequence(net, smplx_layer, detector, video_dir, gt_zip='', out_path='',
                   stride=1, max_frames=0, max_people=2):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    videos = sorted(glob.glob(os.path.join(video_dir, '*.mp4')))
    assert len(videos) >= 2, f'Need >= 2 .mp4 videos in {video_dir}, found {len(videos)}'
    gt_poses = load_gt_poses3d(gt_zip) if gt_zip and os.path.isfile(gt_zip) else {}

    caps = [cv2.VideoCapture(v) for v in videos]
    total_frames = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps)
    saved, errors, sampled = {}, [], 0

    def _read_rgb(c):
        ok, bgr = c.read()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None

    with ThreadPoolExecutor(max_workers=min(len(caps), 8)) as pool:
        for fidx in tqdm(range(total_frames), desc=os.path.basename(video_dir)):
            if fidx % stride != 0:
                list(pool.map(lambda c: c.grab(), caps))
                continue
            frames = [f for f in pool.map(_read_rgb, caps) if f is not None]
            if len(frames) < 2:
                break

            boxes_per_view = detect_persons_batch(detector, frames, max_people=max_people)
            flat_crops, counts = [], []
            for fr, boxes in zip(frames, boxes_per_view):
                counts.append(len(boxes))
                for b in boxes:
                    flat_crops.append(crop_to_tensor(fr, b))
            if not flat_crops:
                continue

            # Single batched encoder pass across all views & people for cross-view pose matching
            _, sout = net.encoder({'img': torch.cat(flat_crops, dim=0)}, {}, {}, 'test')
            flat_poses = sout['smplx_body_pose'].detach().cpu().numpy()

            view_crops, view_poses, offset = [], [], 0
            for cnt in counts:
                view_crops.append(flat_crops[offset:offset + cnt])
                view_poses.append(list(flat_poses[offset:offset + cnt]))
                offset += cnt

            ref_v = int(np.argmax([len(c) for c in view_crops]))
            n_people = len(view_crops[ref_v])
            if n_people == 0:
                continue

            frame_preds = []
            for pid in range(n_people):
                mv_inputs = {'0': {'img': view_crops[ref_v][pid]}}
                v_idx = 1
                for v in range(len(frames)):
                    if v == ref_v or not view_poses[v]:
                        continue
                    mapping = match_two_people(view_poses[ref_v], view_poses[v])
                    if pid in mapping:
                        mv_inputs[str(v_idx)] = {'img': view_crops[v][mapping[pid]]}
                        v_idx += 1
                if len(mv_inputs) < 2:
                    continue
                out = net(mv_inputs, {}, {}, 'test')
                j17 = smplx_to_coco17(smplx_layer, out['smplx_pose'], out['smplx_shape'], out['smplx_expr'])
                frame_preds.append({
                    'smplx_pose': out['smplx_pose'][0].detach().cpu().numpy(),
                    'smplx_shape': out['smplx_shape'][0].detach().cpu().numpy(),
                    'smplx_expr': out['smplx_expr'][0].detach().cpu().numpy(),
                    'joints_coco17': j17,
                    'num_views': len(mv_inputs),
                })

            ts = fidx + 1  # Harmony4D frames are 1-indexed (00001.npy)
            saved[str(ts)] = frame_preds

            if ts in gt_poses and frame_preds:
                gt_list = list(gt_poses[ts].values())
                if len(frame_preds) == 2 and len(gt_list) == 2:
                    e00, e11 = pa_mpjpe_mm(frame_preds[0]['joints_coco17'], gt_list[0]), pa_mpjpe_mm(frame_preds[1]['joints_coco17'], gt_list[1])
                    e01, e10 = pa_mpjpe_mm(frame_preds[0]['joints_coco17'], gt_list[1]), pa_mpjpe_mm(frame_preds[1]['joints_coco17'], gt_list[0])
                    pairs = [p for p in ([e00, e11], [e01, e10]) if None not in p]
                    if pairs:
                        errors.extend(min(pairs, key=sum))
                else:
                    for pr in frame_preds:
                        cand = [e for e in (pa_mpjpe_mm(pr['joints_coco17'], g) for g in gt_list) if e is not None]
                        if cand:
                            errors.append(min(cand))

            sampled += 1
            if max_frames > 0 and sampled >= max_frames:
                break

    for c in caps:
        c.release()

    if out_path:
        os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
        np.savez_compressed(out_path, **saved)

    mean_err = float(np.mean(errors)) if errors else float('nan')
    return len(saved), len(errors), mean_err


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description='Uncalibrated multi-view MUC inference on Harmony4D videos')
    p.add_argument('--video_dir', type=str, required=True, help='Folder containing cam*.mp4 videos')
    p.add_argument('--gt_zip', type=str, default='', help='Optional poses3d.zip from test index for PA-MPJPE')
    p.add_argument('--ckpt', type=str, default='', help='MUC checkpoint (e.g. rich.pt or human36m.pt)')
    p.add_argument('--encoder_setting', type=str, default='base', choices=['base', 'large', 'huge'])
    p.add_argument('--srn_loss', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--stride', type=int, default=1, help='Sample every Nth frame')
    p.add_argument('--max_frames', type=int, default=0, help='Stop after N sampled frames (0 = all)')
    p.add_argument('--max_people', type=int, default=2)
    p.add_argument('--out', type=str, default='results/harmony4d_infer.npz')
    args = p.parse_args()

    net = build_net(args.encoder_setting, args.ckpt, srn_loss=args.srn_loss)
    smplx_layer = copy.deepcopy(smpl_x.layer['neutral']).cuda()
    # ponytail: torchvision detector is pre-installed on Colab; swap for YOLO if speed matters
    detector = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights='DEFAULT').cuda().eval()

    n_frames, n_pf, mean_err = infer_sequence(
        net, smplx_layer, detector, args.video_dir,
        gt_zip=args.gt_zip, out_path=args.out,
        stride=args.stride, max_frames=args.max_frames, max_people=args.max_people,
    )
    print(f'Saved {n_frames} frames -> {args.out}')
    if n_pf:
        print(f'PA-MPJPE (COCO-17, {n_pf} person-frames): {mean_err:.2f} mm')


if __name__ == '__main__':
    main()
