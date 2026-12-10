#
# Copyright (C) 2022 Apple Inc. All rights reserved.
#

'''
Alignment the estimated SMPL mesh(ROMP) to the reconstructed sparse scene(COLMAP).

Copia modificata dal nostro gruppo (progetto/neuman/export_alignment.py), da mettere al posto di
/neuman/preprocess/export_alignment.py nel container. Differenze dall'originale (vedi export_alignment.diff):
1. pavimento: l'originale prende il piano con piu' punti, che nella scena stanza e' una parete. Qui si
   estraggono piu' piani e si sceglie il piu' basso tra quelli orizzontali (trova_pavimento);
2. piu' persone in un fotogramma: l'originale si ferma; qui si tiene quella con piu' articolazioni 2D
   dentro la maschera di Detectron2 (scegli_persona).
'''
import sys
sys.path.append('..')

import argparse
import os
import copy

import torch
import imageio
import joblib
import numpy as np
import open3d as o3d
import cv2
from tqdm import tqdm

from data_io import colmap_helper
from utils import debug_utils, ray_utils
from cameras import camera_pose
from geometry.basics import Translation, Rotation
from geometry import transformations


def read_vibe_estimates(vibe_output_path):
    vibe_estimates = joblib.load(vibe_output_path)[1]
    return vibe_estimates


def dump_romp_estimates(romp_output_dir, dump_path, scene=None):
    if os.path.isfile(dump_path):
        return
    vibe_estimates = {
        'verts': [],
        'joints3d': [],
        'joints2d_img_coord': [],
        'pose': [],
        'betas': [],
    }

    for cur, dirs, files in os.walk(romp_output_dir):
        for file in sorted(files):
            if file.endswith('npz'):
                cur_res = np.load(os.path.join(cur, file), allow_pickle=True)['results']
                assert len(cur_res) >= 1
                cur_res = scegli_persona(cur_res, romp_output_dir, file)
                vibe_estimates['verts'].append(cur_res['verts'])
                vibe_estimates['joints3d'].append(cur_res['j3d_all54'])
                vibe_estimates['joints2d_img_coord'].append(cur_res['pj2d_org'])
                vibe_estimates['pose'].append(cur_res['poses'])
                vibe_estimates['betas'].append(cur_res['betas'])
        break

    for k, v in vibe_estimates.items():
        vibe_estimates[k] = np.array(v).astype(np.float32)

    vibe_results = {}
    vibe_results[1] = vibe_estimates

    joblib.dump(vibe_results, dump_path)
    print(f'dumped ROMP results to pkl at {dump_path}')


def scegli_persona(risultati, romp_output_dir, file):
    """Una sola persona per fotogramma: se ROMP ne trova piu' di una, quella con piu' articolazioni 2D
    (pj2d_org, in pixel) dentro la maschera di Detectron2 (output/segmentations, 0 = persona)."""
    if len(risultati) == 1:
        return risultati[0]
    nome = file.split('_')[-2] + '.png'                       # '..._images_00077_png.npz' -> '00077.png'
    maschera = imageio.imread(os.path.join(romp_output_dir, '../segmentations', nome + '.png')) == 0
    h, w = maschera.shape
    conteggi = []
    for r in risultati:
        u, v = np.round(r['pj2d_org'][:, :2]).astype(int).T
        dentro = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        conteggi.append(int(maschera[v[dentro], u[dentro]].sum()))
    scelta = int(np.argmax(conteggi))
    print(f'{nome}: {len(risultati)} persone da ROMP, articolazioni nella maschera {conteggi}, tengo la {scelta}')
    return risultati[scelta]


def trova_pavimento(scene, pcd, n_piani=12, max_gradi=15, min_punti=40):
    """Piano del pavimento: il piu' basso tra i piani orizzontali trovati da RANSAC.
    Si estraggono n_piani piani uno dopo l'altro (stessa chiamata dell'originale, togliendo ogni volta i punti
    del piano trovato); orizzontale = normale entro max_gradi dal "giu'", cioe' dalla direzione verso il basso
    delle immagini media su tutte le telecamere (telefono tenuto dritto); piu' basso = quota mediana dei suoi
    punti lungo il giu' piu' grande. Cosi' non si prende ne' una parete ne' il piano del tavolo."""
    giu = np.mean([cap.cam_pose.camera_to_world[:3, :3] @ np.array([0, 1, 0]) for cap in scene.captures], axis=0)
    giu /= np.linalg.norm(giu)
    punti = np.asarray(pcd.points)
    resto = np.arange(len(punti))
    migliore = None
    for k in range(n_piani):
        if len(resto) < min_punti:
            break
        parte = o3d.geometry.PointCloud()
        parte.points = o3d.utility.Vector3dVector(punti[resto])
        modello, inl = parte.segment_plane(0.02, 3, 1000)
        modello = np.array(modello)
        gradi = np.degrees(np.arccos(min(abs(modello[:3] @ giu) / np.linalg.norm(modello[:3]), 1.0)))
        quota = float(np.median(punti[resto][inl] @ giu))
        print(f'piano {k + 1}: {len(inl)} punti, {gradi:.1f} gradi dall\'orizzontale, quota {quota:.3f}')
        if gradi < max_gradi and len(inl) >= min_punti and (migliore is None or quota > migliore[0]):
            migliore = (quota, modello, k + 1)
        resto = np.delete(resto, inl)
    assert migliore is not None, 'nessun piano orizzontale trovato'
    print(f'pavimento: piano {migliore[2]}, modello {np.round(migliore[1], 4)}')
    return migliore[1]


def read_smpl(opt, scene=None):
    if opt.smpl_estimator == 'vibe':
        return read_vibe_estimates(opt.raw_smpl)
    elif opt.smpl_estimator == 'romp':
        assert os.path.isdir(opt.raw_smpl)
        dump_path = os.path.abspath(os.path.join(opt.raw_smpl, '../smpl_output_romp.pkl'))
        dump_romp_estimates(opt.raw_smpl, dump_path, scene)
        return read_vibe_estimates(dump_path)


def solve_translation(p3d, p2d, mvp):
    p3d = torch.from_numpy(p3d.copy()).float()
    p2d = torch.from_numpy(p2d.copy()).float()
    mvp = torch.from_numpy(mvp.copy()).float()
    translation = torch.zeros_like(p3d[0:1, 0:3], requires_grad=True)
    optim_list = [
        {"params": translation, "lr": 1e-3},
    ]
    optim = torch.optim.Adam(optim_list)

    total_iters = 1000
    for i in tqdm(range(total_iters), total=total_iters):
        xyzw = torch.cat([p3d[:, 0:3] + translation, torch.ones_like(p3d[:, 0:1])], axis=1)
        camera_points = torch.matmul(mvp, xyzw.T).T
        image_points = camera_points / camera_points[:, 2:3]
        image_points = image_points[:, :2]
        optim.zero_grad()
        loss = torch.nn.functional.mse_loss(image_points, p2d)
        loss.backward()
        optim.step()
    print('loss', loss, 'translation', translation)
    return translation.clone().detach().cpu().numpy()


def solve_scale(joints_world, cap, plane_model):
    cam_center = cap.cam_pose.camera_center_in_world
    a, b, c, d = plane_model
    scales = []
    for j in joints_world:
        jx, jy, jz = j
        # from open3d plane model is: a*x + b*y + c*z + d = 0
        # and a^2 + b^2 + c^2 = 1
        # We can convert the scale problem into a ray-plane intersection problem:
        # reference: https://education.siggraph.org/static/HyperGraph/raytrace/rayplane_intersection.htm
        # Shoting a ray from camera center, (c_x, c_y, c_z), passing through joint, (j_x, j_y, j_z), and
        # Intersecting the plane, a*x + b*y + c*z + d = 0, at some point (x, y, z)
        # Let R0 = (c_x, c_y, c_z)
        #     Rd = (j_x-c_x, j_y-c_y, j_z-c_z)
        # The ray can be written as: R(s) = R0 + s * Rd
        # with the plane equation:
        # a*(c_x + s*(j_x-c_x)) + b*(c_y + s*(j_y-c_y)) + c*(c_z + s*(j_z-c_z)) + d = 0
        # s = -(a*c_x + b*c_y + c*c_z + d) / (a*(j_x-c_x) + b*(j_y-c_y) + c*(j_z-c_z))
        # let right = -(a*c_x + b*c_y + c*c_z + d)
        #       coe = a*(j_x-c_x) + b*(j_y-c_y) + c*(j_z-c_z)
        right = -(a*cam_center[0] + b*cam_center[1] + c*cam_center[2] + d)
        coe = a*(jx-cam_center[0]) + b*(jy-cam_center[1]) + c*(jz-cam_center[2])
        s = right / coe
        if s > 0:
            scales.append(s)
    return min(scales)


def solve_transformation(verts, j3d, j2d, plane_model, colmap_cap, smpl_cap):
    mvp = np.matmul(smpl_cap.intrinsic_matrix, smpl_cap.extrinsic_matrix)
    trans = solve_translation(j3d, j2d, mvp)
    smpl_cap.cam_pose.camera_center_in_world -= trans[0]
    joints_world = (ray_utils.to_homogeneous(j3d) @ smpl_cap.cam_pose.world_to_camera.T @ colmap_cap.cam_pose.camera_to_world.T)[:, :3]
    scale = solve_scale(joints_world, colmap_cap, plane_model)
    print('scale', scale)
    transf = smpl_cap.cam_pose.world_to_camera.T * scale
    transf[3, 3] = 1
    transf = transf @ colmap_cap.cam_pose.camera_to_world_3x4.T
    verts_world = ray_utils.to_homogeneous(verts) @ transf
    return transf, verts_world


def main(opt):
    scene = colmap_helper.ColmapAsciiReader.read_scene(
        opt.scene_dir,
        opt.images_dir,
        order='video'
    )
    raw_smpl = read_smpl(opt, scene)

    assert len(raw_smpl['pose']) == len(scene.captures)

    # estimate the ground
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(scene.point_cloud[:, :3])
    pcd.colors = o3d.utility.Vector3dVector(scene.point_cloud[:, 3:] / 255)

    plane_model = trova_pavimento(scene, pcd)       # originale: plane_model, inliers = pcd.segment_plane(0.02, 3, 1000)
    pcd.points = o3d.utility.Vector3dVector(scene.point_cloud[:, :3])
    pcd.colors = o3d.utility.Vector3dVector(scene.point_cloud[:, 3:] / 255)
    inliers = np.abs(np.sum(np.multiply(scene.point_cloud[:, :3], plane_model[:3]), axis=1) + plane_model[3]) < 0.02
    inliers = list(np.where(inliers)[0])
    inlier_cloud = pcd.select_by_index(inliers)
    inlier_cloud.paint_uniform_color([1.0, 0, 0])

    # solve the alignment
    alignments = {}
    for i, cap in tqdm(enumerate(scene.captures), total=len(scene.captures)):
        pts_3d = raw_smpl['joints3d'][i]
        pts_2d = raw_smpl['joints2d_img_coord'][i]
        _, R_rod, t, inl = cv2.solvePnPRansac(pts_3d, pts_2d, cap.pinhole_cam.intrinsic_matrix, np.zeros(4), flags=cv2.SOLVEPNP_EPNP)
        t = t.astype(np.float32)[:, 0]
        R, _ = cv2.Rodrigues(R_rod)
        quat = transformations.quaternion_from_matrix(R).astype(np.float32)

        smpl_cap = copy.deepcopy(cap)
        smpl_cam_pose = camera_pose.CameraPose(Translation(t), Rotation(quat))
        smpl_cap.cam_pose = smpl_cam_pose

        # refine the translation and solve the scale
        transf, _ = solve_transformation(
            raw_smpl['verts'][i],
            raw_smpl['joints3d'][i],
            raw_smpl['joints2d_img_coord'][i],
            plane_model,
            cap,
            smpl_cap
        )
        alignments[os.path.basename(cap.image_path)] = transf
    save_path = os.path.abspath(os.path.join(opt.scene_dir, '../alignments.npy'))
    np.save(save_path, alignments)
    print(f'alignment matrix saved at: {save_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene_dir', type=str, default=None, required=True)
    parser.add_argument('--images_dir', type=str, default=None, required=True)
    parser.add_argument('--raw_smpl', type=str, default=None, required=True)
    parser.add_argument('--smpl_estimator', type=str, default=None, required=True)
    opt = parser.parse_args()
    main(opt)
