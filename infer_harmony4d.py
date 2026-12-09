import argparse
import copy
import csv
import datetime
import getpass
import glob
import io
import os
import platform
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
# 18 joints = COCO-17 + neck (midpoint of l_shoulder[5] & r_shoulder[6])
JOINT18_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle', 'neck',
]
JOINT18_ALPHA = sorted(JOINT18_NAMES)
JOINT18_ALPHA_IDX = [JOINT18_NAMES.index(n) for n in JOINT18_ALPHA]
BONES18 = [
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (5, 6), (11, 12), (5, 11), (6, 12),
]

REPORT_COLUMNS = (
    [
        'Set', 'Segment', 'Target Person', 'Protocol', 'Rank', 'Cam Master', 'Cam Slave',
        'Evaluated Frames', 'Alpha', 'Beta',
        '% delta_mpjpe', '% delta_pa-mpjpe', '% delta_accel', '% delta_mble',
        'mpjpe.all_baseline', 'mpjpe.all_method', 'mpjpe.all_le',
        'mpjpe.occ_baseline', 'mpjpe.occ_method', 'mpjpe.vis_baseline', 'mpjpe.vis_method',
        'pa-mpjpe.all_baseline', 'pa-mpjpe.all_method', 'pa-mpjpe.all_le',
        'pa-mpjpe.occ_baseline', 'pa-mpjpe.occ_method', 'pa-mpjpe.vis_baseline', 'pa-mpjpe.vis_method',
        'mble.baseline', 'mble.method', 'mble.le',
        'accel.baseline', 'accel.method', 'accel.le',
        'AOTR corrected frames', 'AOTR accepted bones', 'AOTR fallback frames',
        'AOTR temporal retention %', 'AOTR residual accel before mm/f2',
        'AOTR residual accel after mm/f2', 'AOTR anatomy calibrated bones',
        'belief Master', 'belief Slave', 'Timestamp', 'OS Version', 'Username',
    ]
    + [f'MPJPE_{n}' for n in JOINT18_ALPHA]
    + [f'PA-MPJPE_{n}' for n in JOINT18_ALPHA]
)


def _to18(j17):
    """Append neck = midpoint(left_shoulder, right_shoulder) -> (..., 18, D)."""
    neck = 0.5 * (j17[..., 5:6, :] + j17[..., 6:7, :])
    return np.concatenate([j17, neck], axis=-2)


def _to18_valid(gt17_conf):
    """gt17_conf: (..., 17, 4) -> coords (..., 18, 3), valid mask (..., 18)."""
    coords = _to18(gt17_conf[..., :3])
    v17 = gt17_conf[..., 3] > 0
    v_neck = v17[..., 5:6] & v17[..., 6:7]
    return coords, np.concatenate([v17, v_neck], axis=-1)


def _pelvis_center(j18):
    pelvis = 0.5 * (j18[..., 11:12, :] + j18[..., 12:13, :])
    return j18 - pelvis


def _kabsch_rot(A, B):
    """Find optimal rotation R (det=+1) minimizing ||A @ R.T - B||_F."""
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R


def compute_sequence_metrics(pred17_seq, gt17_conf_seq):
    """Compute MPJPE (pelvis+seq-rot aligned), PA-MPJPE, MBLE, Accel, and per-joint (18) errors in mm."""
    pred18 = _to18(pred17_seq)                        # (T, 18, 3)
    gt18, valid18 = _to18_valid(gt17_conf_seq)        # (T, 18, 3), (T, 18)
    T = pred18.shape[0]
    if T == 0:
        return None

    # 1. Pelvis-centered MPJPE (1 sequence-level rotation removes unknown uncalibrated camera-world extrinsics)
    p_rel = _pelvis_center(pred18)
    g_rel = _pelvis_center(gt18)
    mask_all = valid18.reshape(-1)
    if mask_all.sum() < 4:
        return None
    R_seq = _kabsch_rot(p_rel.reshape(-1, 3)[mask_all], g_rel.reshape(-1, 3)[mask_all])
    p_rot = p_rel @ R_seq.T
    mpjpe_mat = np.linalg.norm(p_rot - g_rel, axis=-1) * 1000.0  # (T, 18)

    # 2. Per-frame PA-MPJPE
    pa_mat = np.full((T, 18), np.nan, dtype=np.float64)
    p_pa = np.zeros_like(pred18)
    for t in range(T):
        m = valid18[t]
        if m.sum() >= 4:
            aligned = rigid_align(pred18[t, m], gt18[t, m])
            p_pa[t, m] = aligned
            pa_mat[t, m] = np.linalg.norm(aligned - gt18[t, m], axis=-1) * 1000.0

    # 3. MBLE (Mean Bone Length Error, mm)
    mble_errs = []
    for a, b in BONES18:
        m = valid18[:, a] & valid18[:, b]
        if m.any():
            lp = np.linalg.norm(pred18[m, a] - pred18[m, b], axis=-1)
            lg = np.linalg.norm(gt18[m, a] - gt18[m, b], axis=-1)
            mble_errs.append(np.abs(lp - lg) * 1000.0)
    mble = float(np.mean(np.concatenate(mble_errs))) if mble_errs else float('nan')

    # 4. Accel error (mm/frame^2) on pelvis-centered rotated trajectories
    if T >= 3:
        acc_p = p_rot[2:] - 2.0 * p_rot[1:-1] + p_rot[:-2]
        acc_g = g_rel[2:] - 2.0 * g_rel[1:-1] + g_rel[:-2]
        acc_m = valid18[2:] & valid18[1:-1] & valid18[:-2]
        accel = float(np.mean(np.linalg.norm(acc_p - acc_g, axis=-1)[acc_m]) * 1000.0) if acc_m.any() else float('nan')
    else:
        accel = float('nan')

    mpjpe_masked = np.where(valid18, mpjpe_mat, np.nan)
    per_j_mpjpe = [float(np.nanmean(mpjpe_masked[:, i])) if np.any(~np.isnan(mpjpe_masked[:, i])) else float('nan') for i in JOINT18_ALPHA_IDX]
    per_j_pa = [float(np.nanmean(pa_mat[:, i])) if np.any(~np.isnan(pa_mat[:, i])) else float('nan') for i in JOINT18_ALPHA_IDX]

    return {
        'mpjpe': float(np.nanmean(mpjpe_masked)),
        'pa_mpjpe': float(np.nanmean(pa_mat)),
        'mble': mble,
        'accel': accel,
        'per_joint_mpjpe': per_j_mpjpe,
        'per_joint_pa': per_j_pa,
    }


def _pct_delta(base, meth):
    if np.isnan(base) or np.isnan(meth) or abs(base) < 1e-9:
        return 'N/A'
    return round((base - meth) / base * 100.0, 2)


def _fmt(v):
    return 'N/A' if (isinstance(v, float) and np.isnan(v)) else round(v, 2)


def load_gvhmr_tracks(video_dir, cam_names):
    """Load GVHMR camXX_tracking.pt -> {cam_idx: [bbx_xyxy (T,4) float32, ...]}."""
    tracks = {}
    for ci, cname in enumerate(cam_names):
        p = os.path.join(video_dir, f'{cname}_tracking.pt')
        if not os.path.isfile(p):
            continue
        tr = torch.load(p, map_location='cpu', weights_only=False)
        boxes_list = []
        for pid in sorted(tr.keys()):
            d = tr[pid]
            if isinstance(d, dict) and 'bbx_xyxy' in d:
                boxes_list.append(d['bbx_xyxy'].detach().cpu().numpy().astype(np.float32))
        if boxes_list:
            tracks[ci] = boxes_list
    return tracks


def boxes_from_gvhmr_tracks(tracks, frames_rgb, fidx, max_people=2):
    """Extract processed [x, y, w, h] bboxes at frame fidx from GVHMR tracks."""
    all_boxes = []
    for ci, fr in enumerate(frames_rgb):
        h, w = fr.shape[:2]
        xywh = []
        for bbx in tracks.get(ci, [])[:max_people]:
            if fidx < len(bbx):
                x1, y1, x2, y2 = bbx[fidx]
                if np.isfinite([x1, y1, x2, y2]).all() and x2 > x1 and y2 > y1:
                    b = process_bbox(np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32), w, h, ratio=cfg.bbox_ratio)
                    if b is not None:
                        xywh.append(b)
        all_boxes.append(xywh)
    return all_boxes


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


@torch.no_grad()
def extract_view_outputs(net, imgs_batch):
    """Batched single-view MUC pass: exact same per-view pose + attention logits as Fusion_Net.forward."""
    N = imgs_batch.shape[0]
    _, sout = net.encoder({'img': imgs_batch}, {}, {}, 'test')

    img_feat = sout['img_feat']
    hand_feat = sout['hand_feat']
    body_pose_token = sout['body_pose_token']
    hand_pose_token = sout['hand_pose_token']
    cam_token = sout['cam_token'].view(N, 1, -1)
    jaw_pose_token = sout['jaw_pose_token'].view(N, 1, -1)

    smplx_pose = torch.cat((
        sout['smplx_body_pose'], sout['smplx_lhand_pose'],
        sout['smplx_rhand_pose'], sout['smplx_jaw_pose'],
    ), dim=1)  # (N, 156)

    # Body attention logits (matches fuse.py:299-303)
    body_feat = net.body_conv(img_feat).view(N, net.body_joint_num + 2, -1)
    bp_tok = net.body_code(torch.cat((body_pose_token, jaw_pose_token, cam_token), 1))
    body_logits = net.body_out(net.body_att(torch.cat((bp_tok, body_feat), 2).view(N, -1)))  # (N, 66)

    # Hand attention logits (matches fuse.py:306-313)
    hf = net.hand_conv(hand_feat).view(N * 2, 2, -1)
    hf = torch.cat((hf[:N], hf[N:]), 1)
    hp_tok = net.hand_code(torch.cat((
        hand_pose_token[:, :1, :], cam_token, hand_pose_token[:, 1:, :], cam_token,
    ), 1))
    hand_logits = net.hand_att(torch.cat((hp_tok, hf), 2).view(N, -1))  # (N, 90)

    pose_logits = torch.cat((body_logits[:, :63], hand_logits, body_logits[:, 63:]), dim=1)  # (N, 156)
    return (
        smplx_pose, pose_logits,
        sout['smplx_shape'], sout['smplx_expr'],
        sout['smplx_root_pose'],
    )


@torch.no_grad()
def smplx_batch_to_coco17(smplx_layer, poses, shapes, exprs, roots=None):
    """Batched SMPL-X forward -> (B, 17, 3) COCO-17 joints in meters."""
    B = poses.shape[0]
    zero = torch.zeros((B, 3), device=poses.device, dtype=poses.dtype)
    g_orient = roots if roots is not None else zero
    out = smplx_layer(
        betas=shapes, body_pose=poses[:, :63], global_orient=g_orient,
        left_hand_pose=poses[:, 63:108], right_hand_pose=poses[:, 108:153],
        jaw_pose=poses[:, 153:156], leye_pose=zero, reye_pose=zero, expression=exprs,
    )
    return out.joints[:, smpl_x.joint_idx, :][:, COCO17_FROM_SMPLX137, :].detach().cpu().numpy()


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
def infer_sequence_bruteforce(net, smplx_layer, detector, video_dir, gt_zip,
                              action_name='', protocol='MUC_rich_base_gvhmr_bbox',
                              stride=1, max_frames=0, max_people=2, use_gvhmr_tracks=True):
    """Run 1 batched encoder pass per frame across all cams, then brute-force evaluate ALL (Master, Slave) pairs."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    videos = sorted(glob.glob(os.path.join(video_dir, '*.mp4')))
    cam_names = [os.path.splitext(os.path.basename(v))[0] for v in videos]
    V = len(videos)
    assert V >= 2, f'Need >= 2 .mp4 videos in {video_dir}, found {V}'
    action = action_name or os.path.basename(video_dir.rstrip('/\\'))

    gvhmr_tracks = load_gvhmr_tracks(video_dir, cam_names) if use_gvhmr_tracks else {}
    if gvhmr_tracks:
        print(f'{action}: using GVHMR tracking bboxes for {len(gvhmr_tracks)}/{V} cams (no Faster R-CNN)')
    elif detector is None:
        raise ValueError(f'No cam*_tracking.pt found in {video_dir} and detector is None')

    gt_poses = load_gt_poses3d(gt_zip)
    subjects = sorted(next(iter(gt_poses.values())).keys())

    # Collect per-subject, per-camera cached MUC view tensors across timestamps
    # cache[subj][cam_idx][ts] = (pose156, logit156, shape10, expr10, root3) on CPU float16/32
    cache = {s: {ci: {} for ci in range(V)} for s in subjects}

    caps = [cv2.VideoCapture(v) for v in videos]
    total_frames = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps)
    sampled = 0

    def _read_rgb(c):
        ok, bgr = c.read()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None

    with ThreadPoolExecutor(max_workers=min(V, 8)) as pool:
        for fidx in tqdm(range(total_frames), desc=f'{action} (extract {V} cams)'):
            if fidx % stride != 0:
                list(pool.map(lambda c: c.grab(), caps))
                continue
            frames = [f for f in pool.map(_read_rgb, caps) if f is not None]
            if len(frames) < 2:
                break
            ts = fidx + 1
            if ts not in gt_poses:
                continue

            if gvhmr_tracks:
                boxes_per_view = boxes_from_gvhmr_tracks(gvhmr_tracks, frames, fidx, max_people=max_people)
            else:
                boxes_per_view = detect_persons_batch(detector, frames, max_people=max_people)
            flat_crops, counts = [], []
            for fr, boxes in zip(frames, boxes_per_view):
                counts.append(len(boxes))
                for b in boxes:
                    flat_crops.append(crop_to_tensor(fr, b))
            if not flat_crops:
                continue

            poses, logits, shapes, exprs, roots = extract_view_outputs(net, torch.cat(flat_crops, dim=0))
            j17_all = smplx_batch_to_coco17(smplx_layer, poses, shapes, exprs)  # (M, 17, 3)

            poses_cpu = poses.cpu()
            logits_cpu = logits.cpu()
            shapes_cpu = shapes.cpu()
            exprs_cpu = exprs.cpu()
            roots_cpu = roots.cpu()

            gt_frame = gt_poses[ts]
            offset = 0
            for ci, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                det_idxs = list(range(offset, offset + cnt))
                offset += cnt

                # Assign detections in this camera to target persons (aria01, aria02) via min PA-MPJPE
                present_subjs = [s for s in subjects if s in gt_frame]
                if len(det_idxs) == 2 and len(present_subjs) == 2:
                    s0, s1 = present_subjs
                    e00 = pa_mpjpe_mm(j17_all[det_idxs[0]], gt_frame[s0])
                    e11 = pa_mpjpe_mm(j17_all[det_idxs[1]], gt_frame[s1])
                    e01 = pa_mpjpe_mm(j17_all[det_idxs[0]], gt_frame[s1])
                    e10 = pa_mpjpe_mm(j17_all[det_idxs[1]], gt_frame[s0])
                    if None not in (e00, e11, e01, e10):
                        assign = {s0: det_idxs[0], s1: det_idxs[1]} if (e00 + e11) <= (e01 + e10) else {s0: det_idxs[1], s1: det_idxs[0]}
                    else:
                        assign = {s0: det_idxs[0], s1: det_idxs[1]}
                else:
                    assign = {}
                    for di in det_idxs:
                        best_s, best_e = None, float('inf')
                        for s in present_subjs:
                            e = pa_mpjpe_mm(j17_all[di], gt_frame[s])
                            if e is not None and e < best_e:
                                best_e, best_s = e, s
                        if best_s is not None and best_s not in assign:
                            assign[best_s] = di

                for s, di in assign.items():
                    cache[s][ci][ts] = (
                        poses_cpu[di], logits_cpu[di], shapes_cpu[di], exprs_cpu[di], roots_cpu[di],
                    )

            sampled += 1
            if max_frames > 0 and sampled >= max_frames:
                break

    for c in caps:
        c.release()

    # Now brute-force evaluate ALL 20 single-view baselines + ALL 190 unordered pairs -> 380 ordered rows per subject!
    now_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    os_ver = platform.platform()
    user = getpass.getuser()

    reports = {}
    for subj in subjects:
        # 1. Single-view baseline metrics per camera (using each cam's own root_pose for honest MPJPE!)
        single_metrics = {}
        for ci in range(V):
            ts_list = sorted(cache[subj][ci].keys())
            if not ts_list:
                continue
            p_b = torch.stack([cache[subj][ci][t][0] for t in ts_list]).cuda()
            s_b = torch.stack([cache[subj][ci][t][2] for t in ts_list]).cuda()
            e_b = torch.stack([cache[subj][ci][t][3] for t in ts_list]).cuda()
            r_b = torch.stack([cache[subj][ci][t][4] for t in ts_list]).cuda()
            # Chunk SMPL-X forward to keep VRAM tiny even for 1000-frame sequences
            j17_parts = [smplx_batch_to_coco17(smplx_layer, p_b[k:k+128], s_b[k:k+128], e_b[k:k+128], r_b[k:k+128]) for k in range(0, len(ts_list), 128)]
            pred17 = np.concatenate(j17_parts, axis=0)
            gt17 = np.stack([gt_poses[t][subj] for t in ts_list], axis=0)
            single_metrics[ci] = (ts_list, pred17, gt17, compute_sequence_metrics(pred17, gt17))

        # 2. All ordered pairs (Master=ci, Slave=cj), fusing symmetric (pose, shape, expr) once per {ci, cj}
        fused_cache = {}
        raw_rows = []
        for ci in range(V):
            if ci not in single_metrics:
                continue
            for cj in range(V):
                if cj == ci or cj not in single_metrics:
                    continue
                common_ts = sorted(set(cache[subj][ci].keys()) & set(cache[subj][cj].keys()))
                if len(common_ts) < 3:
                    continue

                key = (min(ci, cj), max(ci, cj))
                if key not in fused_cache:
                    pa = torch.stack([cache[subj][key[0]][t][0] for t in common_ts]).cuda()
                    la = torch.stack([cache[subj][key[0]][t][1] for t in common_ts]).cuda()
                    sa = torch.stack([cache[subj][key[0]][t][2] for t in common_ts]).cuda()
                    ea = torch.stack([cache[subj][key[0]][t][3] for t in common_ts]).cuda()

                    pb = torch.stack([cache[subj][key[1]][t][0] for t in common_ts]).cuda()
                    lb = torch.stack([cache[subj][key[1]][t][1] for t in common_ts]).cuda()
                    sb = torch.stack([cache[subj][key[1]][t][2] for t in common_ts]).cuda()
                    eb = torch.stack([cache[subj][key[1]][t][3] for t in common_ts]).cuda()

                    w = torch.softmax(torch.stack([la, lb], dim=0), dim=0)  # (2, T, 156)
                    fused_pose = w[0] * pa + w[1] * pb
                    fused_shape = 0.5 * (sa + sb)
                    fused_expr = 0.5 * (ea + eb)
                    fused_cache[key] = (common_ts, fused_pose.cpu(), fused_shape.cpu(), fused_expr.cpu())

                _, f_pose, f_shape, f_expr = fused_cache[key]
                # Use Master camera's root_pose so MPJPE/Accel are directly comparable to Master baseline
                r_master = torch.stack([cache[subj][ci][t][4] for t in common_ts]).cuda()
                f_pose_g, f_shape_g, f_expr_g = f_pose.cuda(), f_shape.cuda(), f_expr.cuda()
                j17_parts = [
                    smplx_batch_to_coco17(smplx_layer, f_pose_g[k:k+128], f_shape_g[k:k+128], f_expr_g[k:k+128], r_master[k:k+128])
                    for k in range(0, len(common_ts), 128)
                ]
                pred_meth = np.concatenate(j17_parts, axis=0)
                gt_sub = np.stack([gt_poses[t][subj] for t in common_ts], axis=0)

                # Evaluate Master baseline on exact same common_ts for apples-to-apples delta
                ts_all, pred_base_all, _, _ = single_metrics[ci]
                ts_to_i = {t: k for k, t in enumerate(ts_all)}
                pred_base = pred_base_all[[ts_to_i[t] for t in common_ts]]

                m_base = compute_sequence_metrics(pred_base, gt_sub)
                m_meth = compute_sequence_metrics(pred_meth, gt_sub)
                if m_base is None or m_meth is None:
                    continue

                d_mpjpe = _pct_delta(m_base['mpjpe'], m_meth['mpjpe'])
                d_pa = _pct_delta(m_base['pa_mpjpe'], m_meth['pa_mpjpe'])
                d_accel = _pct_delta(m_base['accel'], m_meth['accel'])
                d_mble = _pct_delta(m_base['mble'], m_meth['mble'])

                row = [
                    'Seq1', f'{action}_{subj}', subj, protocol, 0, cam_names[ci], cam_names[cj],
                    len(common_ts), 'N/A', 'N/A',
                    d_mpjpe, d_pa, d_accel, d_mble,
                    _fmt(m_base['mpjpe']), _fmt(m_meth['mpjpe']), 'N/A',
                    'N/A', 'N/A', 'N/A', 'N/A',
                    _fmt(m_base['pa_mpjpe']), _fmt(m_meth['pa_mpjpe']), 'N/A',
                    'N/A', 'N/A', 'N/A', 'N/A',
                    _fmt(m_base['mble']), _fmt(m_meth['mble']), 'N/A',
                    _fmt(m_base['accel']), _fmt(m_meth['accel']), 'N/A',
                    0.0, 0.0, 0.0, 'N/A', 'N/A', 'N/A', 'N/A',
                    '[]', '[]', now_str, os_ver, user,
                ] + [_fmt(v) for v in m_meth['per_joint_mpjpe']] + [_fmt(v) for v in m_meth['per_joint_pa']]
                raw_rows.append((d_pa if isinstance(d_pa, (int, float)) else -1e9, -(m_meth['pa_mpjpe'] if not np.isnan(m_meth['pa_mpjpe']) else 1e9), row))

        # Sort by % delta_pa-mpjpe descending (matching optimization brute-force sheets)
        raw_rows.sort(key=lambda x: (x[0], x[1]), reverse=True)
        ranked_rows = []
        for rank, (_, _, row) in enumerate(raw_rows, 1):
            row[4] = rank
            ranked_rows.append(row)
        reports[subj] = ranked_rows

    return reports


def save_report_csv(csv_path, rows):
    os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(REPORT_COLUMNS)
        w.writerows(rows)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description='Brute-force all-camera-pair MUC evaluation on Harmony4D')
    p.add_argument('--video_dir', type=str, required=True)
    p.add_argument('--gt_zip', type=str, required=True)
    p.add_argument('--ckpt', type=str, default='')
    p.add_argument('--encoder_setting', type=str, default='base', choices=['base', 'large', 'huge'])
    p.add_argument('--action', type=str, default='')
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--max_frames', type=int, default=0)
    p.add_argument('--use_gvhmr_tracks', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--out_dir', type=str, default='results')
    args = p.parse_args()

    net = build_net(args.encoder_setting, args.ckpt, srn_loss=False)
    smplx_layer = copy.deepcopy(smpl_x.layer['neutral']).cuda()
    detector = None if args.use_gvhmr_tracks else torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights='DEFAULT').cuda().eval()

    proto = f'MUC_rich_{args.encoder_setting}' + ('_gvhmr_bbox' if args.use_gvhmr_tracks else '')
    reports = infer_sequence_bruteforce(
        net, smplx_layer, detector, args.video_dir, args.gt_zip,
        action_name=args.action, protocol=proto,
        stride=args.stride, max_frames=args.max_frames, use_gvhmr_tracks=args.use_gvhmr_tracks,
    )
    action = args.action or os.path.basename(args.video_dir.rstrip('/\\'))
    for subj, rows in reports.items():
        out_csv = os.path.join(args.out_dir, f'muc_{action}_{subj}.csv')
        save_report_csv(out_csv, rows)
        best = rows[0] if rows else None
        print(f'{action}_{subj}: {len(rows)} pairs -> {out_csv}'
              + (f' | Rank 1: ({best[5]}, {best[6]}) PA-MPJPE={best[22]} mm (delta {best[11]}%)' if best else ''))


if __name__ == '__main__':
    main()
