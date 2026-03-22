# Copyright (c) Zhao-Heng Yin
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Lygra Common
from lygra.robot import build_robot
from lygra.contact_set import get_dependency_matrix, get_link_dependency_matrix
from lygra.kinematics import build_kinematics_tree
from lygra.mesh import get_urdf_mesh, get_urdf_mesh_decomposed, get_urdf_mesh_for_projection, trimesh_to_open3d
from lygra.mesh_analyzer import get_support_point_mask
from lygra.utils.geom_utils import MeshObject
from lygra.memory import IKGPUBufferPool
from lygra.utils.robot_visualizer import RobotVisualizer
from lygra.utils.transform_utils import batch_object_transform

# Lygra Pipeline
from lygra.pipeline.module.object_placement import sample_object_pose, get_object_pose_sampling_args
from lygra.pipeline.module.contact_query import batch_object_all_contact_fields_interaction
from lygra.pipeline.module.contact_collection import sample_pose_and_contact_from_interaction
from lygra.pipeline.module.contact_optimization import search_contact_point
from lygra.pipeline.module.kinematics import batch_ik, batch_contact_adjustment
from lygra.pipeline.module.collision import batch_filter_collision
from lygra.pipeline.module.postprocess import batch_assign_free_finger_and_filter

# Common 
import copy
import torch 
import trimesh
from tqdm import tqdm 
import numpy as np 
import open3d as o3d
import argparse
import time 
import random
import sys
import os

# 导入保存工具与分数计算模块
from lygra.utils.save_utils import save_json, save_pickle
from lygra.batch_grasp_optimizer import compute_wrench_score_vectorized


def get_args():
    parser = argparse.ArgumentParser(description="Script configuration")
    parser.add_argument('--robot', type=str, default="ggt", help='Robot Name')
    parser.add_argument('--batch_size_outer', type=int, default=128, help='Outer batch size (Object Pose)')
    parser.add_argument('--batch_size_inner', type=int, default=256, help='Inner batch size (Contact Domain Variants)')
    parser.add_argument('--n_contact', type=int, default=4, help='Number of non-static contacts to optimize')
    parser.add_argument('--n_sample_point', type=int, default=2048, help='Number of sampled object points')
    parser.add_argument('--ik_finetune_iter', type=int, default=5, help='Number of IK finetune iterations')
    parser.add_argument('--zo_lr_sigma', type=float, default=5, help='Sigma of the Zeroth-order Optimizer')

    parser.add_argument('--cf_accel', type=str, default='lbvhs2', help='Contact Field Acceleration Structure')
    parser.add_argument('--object_pose_sampling_strategy', type=str, default='canonical', help='Object pose sampling strategy')
    parser.add_argument('--visualize', action='store_true', help='Enable visualization')
    parser.add_argument('--object_mesh_path', type=str, default="./assets/object/ycb/013_apple/textured.obj", help='Path to the object mesh')

    args = parser.parse_args()
    return args


def main(args):
    batch_size_outer = args.batch_size_outer
    batch_size_inner = args.batch_size_inner
    n_contact = args.n_contact
    n_sample_point = args.n_sample_point
    ik_finetune_iter = args.ik_finetune_iter
    cf_accel = args.cf_accel
    object_pose_sampling_strategy = args.object_pose_sampling_strategy
    visualize = args.visualize
    object_mesh_path = args.object_mesh_path
    zo_lr_sigma = args.zo_lr_sigma

    # -----------------
    # Preparation Stage 
    # -----------------
    robot = build_robot(args.robot)

    tree = build_kinematics_tree(
        urdf_path=robot.urdf_path,
        active_joint_names=robot.get_active_joints()
    )

    mesh_data = get_urdf_mesh(
        urdf_path=robot.urdf_path,
        tree=tree,
        mesh_scale=robot.get_mesh_scale()
    )

    mesh_data_for_ik = get_urdf_mesh_for_projection(
        urdf_path=robot.urdf_path,
        tree=tree,
        config=robot.get_contact_field_config(),
        mesh_scale=robot.get_mesh_scale()
    )

    decomposed_static_mesh_data = get_urdf_mesh_decomposed(
        urdf_path=robot.urdf_path,
        tree=tree,
        override_link_names=robot.get_static_links(),
        mesh_scale=robot.get_mesh_scale()
    )

    decomposed_mesh_data = get_urdf_mesh_decomposed(
        urdf_path=robot.urdf_path,
        tree=tree,
        mesh_scale=robot.get_mesh_scale()
    )

    self_collision_link_pairs = tree.get_self_collision_check_link_pairs(
        link_body_id=decomposed_mesh_data['link_body_id'],
        whitelist_link=["base_link"]
    )

    self_collision_link_pairs = torch.from_numpy(self_collision_link_pairs).cuda().int()

    contact_field = robot.get_contact_field()
    dependency_sets = tree.get_dependency_sets([robot.get_base_link()])

    contact_parent_links = contact_field.get_all_parent_link_names()
    contact_parent_ids = [tree.get_link_id(link) for link in contact_parent_links]
    contact_parent_ids = torch.tensor(contact_parent_ids).cuda()

    dependency_matrix = get_link_dependency_matrix(contact_field, dependency_sets)
    dependency_matrix = dependency_matrix.cuda()

    accel_structure = contact_field.generate_acceleration_structure(method=cf_accel)

    object = MeshObject(object_mesh_path)
    object_area = object.get_area()
    zo_lr = ((object_area / n_sample_point) ** 0.5) * zo_lr_sigma
    points, normals = object.sample_point_and_normal(count=n_sample_point)
    points_all = torch.from_numpy(points).cuda().float()
    normals_all = torch.from_numpy(normals).cuda().float()

    support_point_mask = get_support_point_mask(points_all, normals_all, [0.01])[0]
    points = points_all[torch.where(support_point_mask)]            
    normals = normals_all[torch.where(support_point_mask)]          

    gpu_memory_pool = IKGPUBufferPool(
        n_dof=tree.n_dof(), 
        n_link=tree.n_link(), 
        n_joint=len(tree.joints),
        max_batch=min([batch_size_outer * batch_size_inner, 65536]), 
        retry=10
    )

    # ---------------
    # Inference Stage 
    # ---------------
    print("Launch Inference")
    with torch.no_grad():
        object_poses, condition = sample_object_pose(
            n=batch_size_outer, 
            points=points, 
            normals=normals, 
            contact_field=contact_field, 
            tree=tree, 
            mesh_data=decomposed_static_mesh_data,
            sampling_args=get_object_pose_sampling_args(object_pose_sampling_strategy, robot)
        )

        interaction_matrix_hand_point_idx = batch_object_all_contact_fields_interaction(
            object_pos=points, 
            object_normal=normals, 
            object_pose=object_poses, 
            accel_structure=accel_structure
        )

        interaction_matrix = (interaction_matrix_hand_point_idx >= 0).int()
        link_interaction_matrix = contact_field.reduce_link_interaction(interaction_matrix)

        contact_domain_pos, contact_domain_normal, contact_domain_point_idx, \
        object_poses, contact_link_ids, condition, valid_outer_idx = \
        sample_pose_and_contact_from_interaction(
            n_contact=n_contact,
            interaction_matrix=link_interaction_matrix, 
            dependency_matrix=dependency_matrix, 
            object_points=points, 
            object_normals=normals, 
            object_poses=object_poses,
            condition=condition
        )

        target_contact_pos, target_contact_normal, target_contact_point_idx, \
        object_poses, target_contact_link_ids, target_batch_outer_ids = \
        search_contact_point(
            contact_domain_pos=contact_domain_pos, 
            contact_domain_normal=contact_domain_normal, 
            contact_domain_point_idx=contact_domain_point_idx,
            object_poses=object_poses, 
            contact_ids=contact_link_ids,
            batch_size=batch_size_inner,
            return_hand_frame=True,
            condition=condition,
            zo_lr=zo_lr
        )

        contact_ids, local_contact_ids = contact_field.sample_contact_ids(
            interaction_matrix=interaction_matrix[valid_outer_idx], 
            interaction_matrix_hand_point_idx=interaction_matrix_hand_point_idx[valid_outer_idx],
            target_batch_outer_ids=target_batch_outer_ids, 
            target_contact_link_ids=target_contact_link_ids, 
            target_contact_point_idx=target_contact_point_idx
        )

        contact_pos_in_linkf, contact_normal_in_linkf = contact_field.sample_contact_geometry(contact_ids, local_contact_ids)

        result = batch_ik(
            tree=tree,
            contact_ids=contact_ids,
            contact_parent_ids=contact_parent_ids,
            contact_pos_in_linkf=contact_pos_in_linkf.float(),
            contact_normal_in_linkf=contact_normal_in_linkf.float(),
            target_contact_pos=target_contact_pos.float(),
            target_contact_normal=target_contact_normal.float(),
            object_pose=object_poses.float(),
            gpu_memory_pool=gpu_memory_pool
        )
        
        result = batch_contact_adjustment(
            tree=tree,
            mesh=mesh_data_for_ik,
            q_init=result["q"],
            q_mask=result["q_mask"],
            contact_ids=contact_ids,
            contact_link_ids=result["contact_link_id"],
            contact_pos_in_linkf=result["contact_pos"],
            contact_normal_in_linkf=result["contact_normal"],
            target_contact_pos=result["target_pos"],
            target_contact_normal=result["target_normal"],
            object_pose=result["object_pose"],
            n_iter=ik_finetune_iter,
            gpu_memory_pool=gpu_memory_pool,
            ret_mesh_buffer=True
        )

        result = batch_assign_free_finger_and_filter(
            tree=tree,
            result=result,
            object_point=points_all,
            self_collision_link_pairs=self_collision_link_pairs,
            decomposed_mesh_data=decomposed_mesh_data
        )

    n_result = len(result['q'])
    print("Number of Solutions:", n_result)
   
    # ==========================================
    # 硕士论文系统模块：标准化封装与输出
    # ==========================================
    if n_result > 0:
        print("Packaging and saving grasp poses...")

        if "fswo_score" not in result:
            try:
                scores, _ = compute_wrench_score_vectorized(result["target_pos"], result["target_normal"])
                result["fswo_score"] = scores
            except Exception as e:
                print(f"Warning: Could not compute FSWO score. Error: {e}")
                result["fswo_score"] = torch.zeros(n_result, device=result["q"].device)

        object_category = os.path.basename(os.path.dirname(args.object_mesh_path))
        grasp_mode = f"{args.n_contact}_finger_grasp"

        save_data_np = {
            "metadata": {
                "object_category": object_category,
                "grasp_mode": grasp_mode
            },
            "grasps": {}
        }

        core_keys = [
            "q", "q_mask", "object_pose", "target_pos", "target_normal",
            "contact_link_id", "contact_pos", "contact_normal", "fswo_score"
        ]
        for key in core_keys:
            if key in result:
                val = result[key]
                save_data_np["grasps"][key] = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else val

        output_dir = "output_grasps"
        os.makedirs(output_dir, exist_ok=True)
        pkl_path = os.path.join(output_dir, f"grasps_{object_category}.pkl")
        save_pickle(save_data_np, pkl_path)
        print(f"[Save] PKL data successfully saved to: {pkl_path}")

        save_data_json = {
            "metadata": save_data_np["metadata"],
            "grasps": []
        }

        for i in range(n_result):
            grasp_item = {
                "q": save_data_np["grasps"]["q"][i].tolist() if "q" in save_data_np["grasps"] else [],
                "q_mask": save_data_np["grasps"]["q_mask"][i].tolist() if "q_mask" in save_data_np["grasps"] else [],
                "object_pose": save_data_np["grasps"]["object_pose"][i].tolist() if "object_pose" in save_data_np["grasps"] else [],
                "target_pos": save_data_np["grasps"]["target_pos"][i].tolist() if "target_pos" in save_data_np["grasps"] else [],
                "target_normal": save_data_np["grasps"]["target_normal"][i].tolist() if "target_normal" in save_data_np["grasps"] else [],
                "contact_link_id": save_data_np["grasps"]["contact_link_id"][i].tolist() if "contact_link_id" in save_data_np["grasps"] else [],
                "contact_pos": save_data_np["grasps"]["contact_pos"][i].tolist() if "contact_pos" in save_data_np["grasps"] else [],
                "contact_normal": save_data_np["grasps"]["contact_normal"][i].tolist() if "contact_normal" in save_data_np["grasps"] else [],
                "fswo_score": float(save_data_np["grasps"]["fswo_score"][i]) if "fswo_score" in save_data_np["grasps"] else 0.0,
                "object_category": object_category,
                "grasp_mode": grasp_mode
            }
            save_data_json["grasps"].append(grasp_item)

        json_path = os.path.join(output_dir, f"grasps_{object_category}.json")
        save_json(save_data_json, json_path)
        print(f"[Save] JSON data successfully saved to: {json_path}")

# -----------------
    # Visualize Results
    # -----------------
    if not visualize:
        sys.exit(0)

    viewer = RobotVisualizer(robot)

    print("\n[Visualizer] 传统经典渲染器 (学术出图模式 - 双拼色灵巧手):")
    print(" - 按 'S' 键：保存当前高清无损截图 (用于论文)。")
    print(" - 按 'D' 键：切换到下一个随机抓取姿态 (视角死锁模式)。")
    print(" - 按 'Q' 键 或 关闭窗口：彻底退出程序。\n")

    # 定义一个状态容器，用于在回调函数中存储当前的几何体和索引
    class VisState:
        def __init__(self):
            self.idx = random.randint(0, n_result - 1)
            self.robot_geoms = []
            self.object_geom = None

    state = VisState()

    # 只创建一次窗口，彻底解决循环建窗导致的 OpenGL 崩溃和黑影问题
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(width=1920, height=1080, window_name="Lightning Grasp - Classic Render (GGT-Hand)")
    
    # 设置白底背景和背面剔除
    opt = vis.get_render_option()
    opt.background_color = np.asarray([1.0, 1.0, 1.0])
    opt.mesh_show_back_face = True

    # 核心函数：动态加载当前姿态的网格
    def load_grasp(vis, state, first_init=False):
        # 1. 移除旧的几何体 (设为 False 保持当前相机视角不动)
        for geom in state.robot_geoms:
            vis.remove_geometry(geom, reset_bounding_box=False)
        if state.object_geom is not None:
            vis.remove_geometry(state.object_geom, reset_bounding_box=False)
        state.robot_geoms.clear()

        # 2. 获取新的机器人姿态网格
        robot_mesh_dicts = viewer.get_mesh_fk(result['q'][state.idx:state.idx+1].detach().cpu().numpy(), visual=True)
        
        for i, mesh_dict in enumerate(robot_mesh_dicts):
            # 使用 copy.deepcopy 进行深拷贝
            geom = copy.deepcopy(mesh_dict["geometry"])
            
            # 【双拼色渲染逻辑】
            # 在 URDF 解析时，base_link 通常是第一个被解析的连杆 (索引 0)
            if i == 0:
                geom.paint_uniform_color([0.35, 0.35, 0.35]) # base_link：深灰色
            else:
                geom.paint_uniform_color([0.6, 0.6, 0.6]) # 手指连杆：浅灰色
            
            geom.compute_vertex_normals()
            state.robot_geoms.append(geom)
            vis.add_geometry(geom, reset_bounding_box=first_init)

        # 3. 获取新的物体网格
        object_mesh = object.mesh.copy()
        object_mesh.apply_transform(result['object_pose'][state.idx].cpu().numpy())
        object_mesh_o3d = trimesh_to_open3d(object_mesh)
        object_mesh_o3d.paint_uniform_color([245 / 256, 162 / 256, 98 / 256]) # 橙色物体
        object_mesh_o3d.compute_vertex_normals()
        
        state.object_geom = object_mesh_o3d
        vis.add_geometry(state.object_geom, reset_bounding_box=first_init)

    # 快捷键回调：按 'D' 切换下一个抓取
    def next_grasp(vis):
        state.idx = random.randint(0, n_result - 1)
        load_grasp(vis, state, first_init=False)
        return False

    # 快捷键回调：按 'S' 高清截图
    def save_high_res_image(vis):
        image = vis.capture_screen_float_buffer(False)
        image = np.asarray(image) * 255
        image = image.astype(np.uint8)
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"high_res_grasp_{timestamp}.png"
        
        cv2.imwrite(filename, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f"\n[Save] Success! High-resolution image saved to {filename}")
        return False

    # 初始化加载第一个抓取 (此时允许重置相机视角)
    load_grasp(vis, state, first_init=True)

    # 注册快捷键
    vis.register_key_callback(ord('D'), next_grasp)   # D键切换
    vis.register_key_callback(ord('S'), save_high_res_image)  # S键截图

    # 启动单窗口主循环
    vis.run()
    vis.destroy_window()

if __name__ == '__main__':
    args = get_args()
    main(args)