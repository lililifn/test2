# visualize_initial_pose.py
import sys
import random
import torch
import numpy as np
import open3d as o3d
import trimesh
import argparse
from pathlib import Path

# 核心修正：修正导入路径（严格匹配代码库实际结构）
from lygra.robot import build_robot
from lygra.kinematics import build_kinematics_tree, batch_fk
from lygra.mesh import RobotMesh, trimesh_to_open3d, get_urdf_mesh_decomposed
from lygra.utils.robot_visualizer import RobotVisualizer
from lygra.utils.vis_utils import (
    get_frame_visual, get_box_lineset_visual, show_visualization, trimesh_to_open3d
)
from lygra.utils.geom_utils import MeshObject  # 仅导入MeshObject
from lygra.mesh_analyzer import get_support_point_mask  # 从mesh_analyzer导入get_support_point_mask
from lygra.pipeline.module.object_placement import sample_object_pose, get_object_pose_sampling_args


def load_robot_and_object(args):
    """加载机器人和物体数据"""
    # 构建机器人
    robot = build_robot(args.robot)
    tree = build_kinematics_tree(
        urdf_path=robot.urdf_path,
        active_joint_names=robot.get_active_joints()
    )

    # 加载物体（修正MeshObject导入）
    object = MeshObject(args.object_mesh_path)
    # 采样物体点云和法向量（用于位姿采样）
    points, normals = object.sample_point_and_normal(count=args.n_sample_point)
    points_all = torch.from_numpy(points).cuda().float()
    normals_all = torch.from_numpy(normals).cuda().float()

    # 过滤有效抓取点（修正get_support_point_mask导入）
    support_point_mask = get_support_point_mask(points_all, normals_all, [0.01])[0]
    points = points_all[torch.where(support_point_mask)]
    normals = normals_all[torch.where(support_point_mask)]

    # 加载机器人静态网格数据（用于碰撞检测）
    decomposed_static_mesh_data = get_urdf_mesh_decomposed(
        urdf_path=robot.urdf_path,
        tree=tree,
        override_link_names=robot.get_static_links(),
        mesh_scale=robot.get_mesh_scale()
    )

    return robot, tree, object, points, normals, decomposed_static_mesh_data


def get_object_initial_mesh(object, initial_pose):
    """获取物体初始位姿的网格数据"""
    # 复制物体网格并应用初始位姿变换
    object_mesh = object.mesh.copy()
    object_mesh.apply_transform(initial_pose.cpu().numpy())
    object_mesh_o3d = trimesh_to_open3d(object_mesh)

    # 给物体添加橙色半透明材质
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultLitTransparency"
    material.base_color = [245/256, 162/256, 98/256, 0.8]  # 橙色
    material.base_metallic = 0.0
    material.base_roughness = 1.0

    object_visual = {
        "name": "object_initial",
        "geometry": object_mesh_o3d,
        "material": material
    }
    return object_visual


def visualize_initial_pose(robot, tree, object, initial_object_pose):
    """核心可视化函数：渲染手和物体的初始位姿"""
    # 1. 使用官方RobotVisualizer获取手的初始位姿（休息位）
    viewer = RobotVisualizer(robot)
    # 获取机器人休息位关节角
    rest_q = tree.get_resting_q()
    hand_visuals = viewer.get_mesh_fk(rest_q, mode='o3d', visual=True)

    # 2. 获取物体的初始位姿网格
    object_visual = get_object_initial_mesh(object, initial_object_pose)

    # 3. 添加坐标系（辅助观察位姿）
    # 世界坐标系（原点）
    world_frame = get_frame_visual(rotation=np.eye(3), translation=np.zeros(3))
    # 物体坐标系（物体初始位姿原点）
    object_frame = get_frame_visual(
        rotation=initial_object_pose[:3, :3].cpu().numpy(),
        translation=initial_object_pose[:3, 3].cpu().numpy()
    )
    # 机器人工作空间框
    box_min, box_max = robot.get_canonical_space()
    canonical_box = get_box_lineset_visual(box_min, box_max)

    # 4. 组合所有可视化元素并渲染
    print("=== 初始位姿信息 ===")
    print(f"物体初始位姿矩阵:\n{initial_object_pose.cpu().numpy()}")
    print(f"物体平移 (x,y,z): {initial_object_pose[:3, 3].cpu().numpy()}")
    print(f"机器人工作空间: min={box_min}, max={box_max}")
    print("\n可视化窗口操作说明：")
    print(" - 鼠标左键：旋转视角")
    print(" - 鼠标右键：平移视角")
    print(" - 鼠标滚轮：缩放视角")
    print(" - 关闭窗口退出程序")

    # 使用官方show函数渲染
    viewer.show(hand_visuals + [object_visual, world_frame, object_frame, canonical_box])


def main(args):
    # 0. 设备检查（确保CUDA可用）
    if not torch.cuda.is_available():
        print("警告：未检测到CUDA，部分功能可能无法运行！")
        sys.exit(1)

    # 1. 检查物体文件是否存在
    if not Path(args.object_mesh_path).exists():
        print(f"错误：物体文件不存在 -> {args.object_mesh_path}")
        print("请替换为实际的物体mesh路径（如 ./assets/object/ycb/042_adjustable_wrench/textured.obj）")
        sys.exit(1)

    # 2. 加载机器人和物体数据
    robot, tree, object, points, normals, decomposed_static_mesh_data = load_robot_and_object(args)

    # 3. 固定物体初始位姿（核心修正：定义initial_object_pose变量）
    print("使用固定物体初始位姿...")
    with torch.no_grad():
        device = torch.device("cuda")
        n = args.batch_size_outer
        
        # 初始化固定位姿矩阵（单位矩阵，无旋转）
        object_poses = torch.eye(4, device=device).repeat(n, 1, 1)
        
        # 固定平移：机器人工作空间中心（示例）
        box_min, box_max = robot.get_canonical_space()
        center = (box_min + box_max) / 2
        object_poses[:, :3, 3] = torch.tensor(center, device=device, dtype=torch.float32)
        
        # 可选：自定义旋转（比如绕Z轴旋转90°）
        # angle = torch.pi / 2
        # rot_z = torch.tensor([
        #     [torch.cos(angle), -torch.sin(angle), 0],
        #     [torch.sin(angle), torch.cos(angle), 0],
        #     [0, 0, 1]
        # ], device=device, dtype=torch.float32)
        # object_poses[:, :3, :3] = rot_z
        
        # 关键：定义initial_object_pose变量（取第一个固定位姿）
        initial_object_pose = object_poses[0]

    # 4. 可视化初始位姿
    visualize_initial_pose(robot, tree, object, initial_object_pose)


if __name__ == "__main__":
    # 参数解析
    parser = argparse.ArgumentParser(description="Lightning Grasp 初始位姿可视化工具")
    parser.add_argument('--robot', default='ggt', type=str, help='机器人类型（allegro/shadow/leap/dclaw）')
    parser.add_argument('--object_mesh_path', 
                        default='./assets/object/ycb/013_apple/textured.obj', 
                        type=str, help='物体mesh文件路径')
    parser.add_argument('--batch_size_outer', default=10, type=int, help='位姿采样批次大小')
    parser.add_argument('--n_sample_point', default=10000, type=int, help='物体点云采样数量')
    parser.add_argument('--object_pose_sampling_strategy', default='canonical', type=str, help='物体位姿采样策略')
    
    args = parser.parse_args()

    # 运行主程序
    main(args)