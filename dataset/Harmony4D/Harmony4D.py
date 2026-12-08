import os
import os.path as osp
import pickle
import numpy as np
import torch
from common.pose_nets.config import cfg
from common.utils.human_models import smpl_x
from common.utils.preprocessing import load_img, process_bbox, augmentation, process_human_model_output


def _qvec2rotmat(qw, qx, qy, qz):
    return np.array([
        [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
        [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
        [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
    ], dtype=np.float64)


def _parse_colmap_cameras(colmap_dir):
    """Parse COLMAP cameras.txt + images.txt + world transform without pycolmap."""
    cameras = {}
    with open(osp.join(colmap_dir, 'cameras.txt')) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            cam_id, model, w, h = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
            params = [float(x) for x in parts[4:]]
            cameras[cam_id] = (model, w, h, params)

    scale_path = osp.join(colmap_dir, 'scale.npy')
    if osp.isfile(scale_path):
        primary_transform = np.linalg.inv(np.load(scale_path))
    else:
        with open(osp.join(colmap_dir, 'colmap_from_aria_transforms.pkl'), 'rb') as f:
            primary_transform = pickle.load(f)['aria01']

    # Map exo cam_name -> {ts: cam_param_dict}
    exo_cams = {}
    with open(osp.join(colmap_dir, 'images.txt')) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]

    for line in lines[0::2]:
        parts = line.split()
        qw, qx, qy, qz = map(float, parts[1:5])
        tx, ty, tz = map(float, parts[5:8])
        cam_id, name = int(parts[8]), parts[9]
        if '/' not in name:
            continue
        cam_name, fname = name.split('/', 1)
        if not cam_name.startswith('cam') or cam_id not in cameras:
            continue
        try:
            ts = int(osp.splitext(fname)[0])
        except ValueError:
            continue

        E_raw = np.eye(4, dtype=np.float64)
        E_raw[:3, :3] = _qvec2rotmat(qw, qx, qy, qz)
        E_raw[:3, 3] = [tx, ty, tz]
        E = E_raw @ primary_transform

        # Normalize similarity scale from scale.npy so R is SO(3) and t is metric (meters)
        scale = float(np.linalg.norm(E[:3, 0]))
        R = (E[:3, :3] / scale).astype(np.float32)
        t = (E[:3, 3] / scale).astype(np.float32)

        model, w, h, params = cameras[cam_id]
        if len(params) >= 8 and 'FISHEYE' in model.upper():
            focal, princpt, fisheye = (params[0], params[1]), (params[2], params[3]), tuple(params[4:8])
        elif len(params) >= 4:
            focal, princpt, fisheye = (params[0], params[1]), (params[2], params[3]), None
        else:
            focal, princpt, fisheye = (params[0], params[0]), (params[1], params[2]), None

        exo_cams.setdefault(cam_name, {})[ts] = {
            'R': R, 't': t, 'focal': focal, 'princpt': princpt,
            'fisheye': fisheye, 'img_shape': (h, w),
        }

    return exo_cams


def _nearest_cam(ts_dict, ts):
    if ts in ts_dict:
        return ts_dict[ts]
    nearest_ts = min(ts_dict.keys(), key=lambda k: abs(k - ts))
    return ts_dict[nearest_ts]


class Harmony4D(torch.utils.data.Dataset):
    """Multi-view exocentric GoPro loader for Harmony4D (SMPL -> SMPL-X body)."""

    def __init__(self, transform, data_split, num_views=None, sample_interval=None):
        self.transform = transform
        self.data_split = data_split
        self.root_dir = osp.join(cfg.data_dir, 'Harmony4D', data_split)
        self.num_views = num_views or getattr(cfg, 'num_views', 4)
        default_interval = 5 if data_split == 'train' else 10
        self.sample_interval = sample_interval or getattr(cfg, 'sample_interval', default_interval)
        self.datalist = self._scan_sequences()
        print(f'[Harmony4D {data_split}] {len(self.datalist)} multi-view samples '
              f'(views={self.num_views}, interval={self.sample_interval})')

    def _scan_sequences(self):
        if not osp.isdir(self.root_dir):
            raise FileNotFoundError(f'Harmony4D split dir not found: {self.root_dir}')

        seq_dirs = []
        for root, dirs, _ in os.walk(self.root_dir):
            if osp.isdir(osp.join(root, 'exo')) and osp.isdir(osp.join(root, 'processed_data', 'smpl')):
                seq_dirs.append(root)
                dirs[:] = []  # don't recurse into frames
        seq_dirs.sort()

        datalist = []
        for seq_dir in seq_dirs:
            colmap_dir = osp.join(seq_dir, 'colmap', 'workplace')
            smpl_dir = osp.join(seq_dir, 'processed_data', 'smpl')
            bbox_root = osp.join(seq_dir, 'processed_data', 'bbox')
            exo_dir = osp.join(seq_dir, 'exo')
            if not osp.isfile(osp.join(colmap_dir, 'cameras.txt')) or not osp.isdir(bbox_root):
                continue

            exo_cams = _parse_colmap_cameras(colmap_dir)
            valid_cams = sorted(
                c for c in exo_cams
                if osp.isdir(osp.join(exo_dir, c, 'images')) and osp.isdir(osp.join(bbox_root, c))
            )
            if len(valid_cams) < self.num_views:
                continue

            smpl_files = sorted(f for f in os.listdir(smpl_dir) if f.endswith('.npy'))
            if not smpl_files:
                continue

            # ponytail: read subjects once per sequence; all Harmony4D clips have fixed subjects (aria01/aria02)
            first_smpl = np.load(osp.join(smpl_dir, smpl_files[0]), allow_pickle=True).item()
            subjects = sorted(first_smpl.keys())

            cam_imgs = {c: set(os.listdir(osp.join(exo_dir, c, 'images'))) for c in valid_cams}
            cam_bboxes = {c: set(os.listdir(osp.join(bbox_root, c))) for c in valid_cams}

            for idx, fname in enumerate(smpl_files):
                if idx % self.sample_interval != 0:
                    continue
                stem = osp.splitext(fname)[0]
                try:
                    ts = int(stem)
                except ValueError:
                    continue
                img_name, npy_name = f'{stem}.jpg', f'{stem}.npy'
                avail_cams = [c for c in valid_cams if img_name in cam_imgs[c] and npy_name in cam_bboxes[c]]
                if len(avail_cams) < self.num_views:
                    continue

                # Evenly spaced cameras around the GoPro ring
                pick = np.linspace(0, len(avail_cams) - 1, self.num_views, dtype=int)
                ordered_cams = [avail_cams[i] for i in pick] + [c for i, c in enumerate(avail_cams) if i not in set(pick)]
                cam_entries = [
                    (
                        osp.join(exo_dir, c, 'images', img_name),
                        osp.join(bbox_root, c, npy_name),
                        _nearest_cam(exo_cams[c], ts),
                    )
                    for c in ordered_cams
                ]
                smpl_path = osp.join(smpl_dir, fname)
                for subj in subjects:
                    datalist.append((smpl_path, subj, cam_entries))

        return datalist

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        smpl_path, subj, cam_entries = self.datalist[idx]
        smpl_all = np.load(smpl_path, allow_pickle=True).item()
        s = smpl_all.get(subj) or next(iter(smpl_all.values()))

        # Harmony4D provides SMPL (23 body joints + SMPL betas); map to SMPL-X (21 body joints, zero shape)
        smplx_param = {
            'root_pose': np.asarray(s['global_orient'], dtype=np.float32).reshape(3),
            'body_pose': np.asarray(s['body_pose'], dtype=np.float32).reshape(-1, 3)[:21],
            'shape': np.zeros(10, dtype=np.float32),
            'trans': np.asarray(s['transl'], dtype=np.float32).reshape(3),
            'lhand_valid': False,
            'rhand_valid': False,
            'face_valid': False,
        }

        chosen = []
        bbox_ratio = getattr(cfg, 'bbox_ratio', 1.25)
        for img_path, bbox_path, cam_param in cam_entries:
            h, w = cam_param['img_shape']
            bboxes = np.load(bbox_path, allow_pickle=True).item()
            if subj in bboxes:
                x1, y1, x2, y2 = bboxes[subj][:4]
                bbox = process_bbox(np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32), w, h, ratio=bbox_ratio)
                if bbox is not None:
                    chosen.append((img_path, bbox, cam_param))
            if len(chosen) == self.num_views:
                break

        # Fallback if a frame has fewer than num_views valid bboxes
        while len(chosen) < self.num_views:
            img_path, _, cam_param = cam_entries[len(chosen) % len(cam_entries)]
            h, w = cam_param['img_shape']
            chosen.append((img_path, process_bbox(np.array([0, 0, w - 1, h - 1], dtype=np.float32), w, h, ratio=1.0), cam_param))

        multi_view_inputs, multi_view_targets, multi_view_meta_info = {}, {}, {}
        dummy_2 = np.zeros(2, dtype=np.float32)

        for cam_index, (img_path, bbox, cam_param) in enumerate(chosen):
            img_shape = cam_param['img_shape']
            img = load_img(img_path)
            img, img2bb_trans, bb2img_trans, rot, do_flip = augmentation(img, bbox, self.data_split)
            img = self.transform(img.astype(np.float32)) / 255.0

            smplx_joint_img, smplx_joint_cam, smplx_joint_trunc, smplx_pose, smplx_shape, smplx_expr, \
                smplx_pose_valid, smplx_joint_valid, smplx_expr_valid, _ = process_human_model_output(
                    smplx_param, cam_param, do_flip, img_shape, img2bb_trans, rot, 'smplx'
                )

            smplx_joint_cam_wo_ra = smplx_joint_cam.copy()
            smplx_joint_cam_wo_ra[smpl_x.joint_part['lhand'], :] += smplx_joint_cam_wo_ra[smpl_x.lwrist_idx, None, :]
            smplx_joint_cam_wo_ra[smpl_x.joint_part['rhand'], :] += smplx_joint_cam_wo_ra[smpl_x.rwrist_idx, None, :]
            smplx_joint_cam_wo_ra[smpl_x.joint_part['face'], :] += smplx_joint_cam_wo_ra[smpl_x.neck_idx, None, :]

            smplx_pose_valid = np.tile(smplx_pose_valid[:, None], (1, 3)).reshape(-1)
            smplx_joint_valid = smplx_joint_valid[:, None]
            smplx_joint_trunc = smplx_joint_valid * smplx_joint_trunc

            multi_view_inputs[str(cam_index)] = {'img': img}
            multi_view_targets[str(cam_index)] = {
                'joint_img': smplx_joint_img,
                'smplx_joint_img': smplx_joint_img,
                'joint_cam': smplx_joint_cam_wo_ra,
                'smplx_joint_cam': smplx_joint_cam,
                'smplx_pose': smplx_pose,
                'smplx_shape': smplx_shape,
                'smplx_expr': smplx_expr,
                'lhand_bbox_center': dummy_2, 'lhand_bbox_size': dummy_2,
                'rhand_bbox_center': dummy_2, 'rhand_bbox_size': dummy_2,
                'face_bbox_center': dummy_2, 'face_bbox_size': dummy_2,
            }
            multi_view_meta_info[str(cam_index)] = {
                'joint_valid': smplx_joint_valid, 'joint_trunc': smplx_joint_trunc,
                'smplx_joint_valid': smplx_joint_valid, 'smplx_joint_trunc': smplx_joint_trunc,
                'smplx_pose_valid': smplx_pose_valid, 'smplx_shape_valid': 0.0,
                'smplx_expr_valid': float(smplx_expr_valid), 'is_3D': 1.0,
                'lhand_bbox_valid': 0.0, 'rhand_bbox_valid': 0.0, 'face_bbox_valid': 0.0,
            }

        return multi_view_inputs, multi_view_targets, multi_view_meta_info


if __name__ == '__main__':
    import tempfile
    from common.utils.transforms import cam2pixel

    # Self-check COLMAP parser, metric SO(3) normalization, and fisheye projection
    with tempfile.TemporaryDirectory() as tmp:
        with open(osp.join(tmp, 'cameras.txt'), 'w') as f:
            f.write('# header\n1 OPENCV_FISHEYE 3840 2160 1800 1800 1920 1080 -0.05 0.01 0.0 0.0\n')
        with open(osp.join(tmp, 'images.txt'), 'w') as f:
            f.write('# header\n1 1 0 0 0 0 0 6 1 cam01/00001.jpg\n0 0 -1\n')
        # Scale=2.0 similarity transform: world->colmap scales by 0.5, so normalized t_z must become 3.0 * 2 = 12.0? Wait:
        # X_colmap = E_raw @ inv(scale_T) @ X_world = (1/2) * X_world + [0,0,6] => X_cam_metric = X_world + [0,0,12]
        np.save(osp.join(tmp, 'scale.npy'), np.diag([2.0, 2.0, 2.0, 1.0]))
        cams = _parse_colmap_cameras(tmp)
        c = cams['cam01'][1]
        assert np.allclose(c['R'], np.eye(3), atol=1e-5), c['R']
        assert np.allclose(c['t'], [0.0, 0.0, 12.0], atol=1e-5), c['t']
        pt = cam2pixel(np.array([[0.0, 0.0, 3.0]], dtype=np.float32), c['focal'], c['princpt'], c['fisheye'])
        assert np.allclose(pt[0, :2], [1920.0, 1080.0], atol=1e-4), pt
    print('Harmony4D parser & fisheye self-check passed.')
