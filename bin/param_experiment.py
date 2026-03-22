import argparse
import torch
import time
import numpy as np
from tqdm import tqdm
from lygra.contact_set import get_link_dependency_matrix
import sys
sys.path.append(".")

# 导入项目核心模块
from demo import (
    build_robot, build_kinematics_tree, get_urdf_mesh, get_urdf_mesh_for_projection,
    get_urdf_mesh_decomposed, IKGPUBufferPool, sample_object_pose,
    batch_object_all_contact_fields_interaction, sample_pose_and_contact_from_interaction,
    search_contact_point, batch_ik, batch_contact_adjustment, batch_assign_free_finger_and_filter,
    get_support_point_mask
)
from lygra.batch_grasp_optimizer import batched_nnls, compute_wrench_score_vectorized
from lygra.robot.base import RobotInterface
from lygra.utils.geom_utils import MeshObject

# 重写带参数的NNLS函数（覆盖默认迭代次数/学习率）
def batched_nnls_custom(A, b, num_iters=15, lr=1.5e-1, init_sol=None):
    B, m, n = A.shape
    if init_sol is None:
        x = torch.zeros(B, n, device=A.device)
    else:
        x = init_sol

    At = A.transpose(1, 2)
    AtA = torch.bmm(At, A)
    Atb = torch.bmm(At, b.unsqueeze(2))

    x = x.unsqueeze(2)
    # 核心：使用传入的迭代次数和学习率
    for i in range(num_iters):
        tmp = torch.bmm(AtA, x)
        tmp.sub_(Atb)
        tmp.mul_(lr)
        x.sub_(tmp)
        x.clamp_(min=0)

    val = torch.sqrt(((torch.bmm(A, x).squeeze(2) - b) ** 2).sum(dim=-1))
    return x.squeeze(2), val

# 重写wrench score计算（覆盖wrench_alpha）
def compute_wrench_score_vectorized_custom(
    contact_pos, 
    contact_normal, 
    valid_mask=None, 
    init_sol=None, 
    wrench_alpha=10  # 可配置的力矩权重（阻尼相关）
):
    leading_shape = contact_pos.shape[:-2]
    n = contact_pos.shape[-2]
    contact_pos = contact_pos.reshape(-1, n, 3)
    contact_normal = contact_normal.reshape(-1, n, 3)

    all_A = []
    all_b = []

    for i in range(n):
        b_nf = - contact_normal[:, 0, :]
        A_nf = contact_normal[:, 1:, :].permute(0, 2, 1)
        
        x = contact_pos[:, 1:, :] - contact_pos[:, 0:1, :]
        f_unit = contact_normal[:, 1:, :]
        wrench = torch.cross(x, f_unit, dim=-1).permute(0, 2, 1)

        b_nw = torch.zeros_like(b_nf)
        A_nw = wrench * wrench_alpha  # 覆盖alpha

        A = torch.cat((A_nf, A_nw), dim=1)
        b = torch.cat((b_nf, b_nw), dim=1)

        all_A.append(A.unsqueeze(1))
        all_b.append(b.unsqueeze(1))

        contact_normal = torch.cat((contact_normal[:, 1:], contact_normal[:, 0:1]), dim=1)
        contact_pos = torch.cat((contact_pos[:, 1:], contact_pos[:, 0:1]), dim=1)

    all_A = torch.cat(all_A, dim=1)
    all_A = all_A.view(-1, *all_A.shape[2:])
    all_b = torch.cat(all_b, dim=1)
    all_b = all_b.view(-1, *all_b.shape[2:])

    if init_sol is not None:
        nnls_num_iters = 4
    else:
        nnls_num_iters = 15  # 这个会被外部传入的参数覆盖

    # 使用自定义NNLS函数
    sol, score = batched_nnls_custom(all_A, all_b, num_iters=nnls_num_iters, init_sol=init_sol)
    score = score.view(-1, n)

    if valid_mask is not None:
        valid_mask = valid_mask.view(-1, n)
        score = score * valid_mask + 1e10 * torch.ones_like(score) * (1 - valid_mask)
    
    best_score = torch.min(score, dim=-1).values
    return best_score.view(*leading_shape), sol

# 核心实验函数
def run_experiment(args):
    # ----------------------
    # 1. 定义待测试的参数组合
    # ----------------------
    param_grid = {
        "nnls_num_iters": [5, 10, 15, 20],    # NNLS迭代次数
        "nnls_lr": [0.1, 0.15, 0.2, 0.25],    # NNLS学习率（阻尼）
        "wrench_alpha": [5, 10, 15, 20],      # 力矩权重
        "ik_finetune_iter": [0, 5, 10, 15]    # IK微调迭代次数
    }
    # 结果存储
    results = []

    # ----------------------
    # 2. 初始化固定配置（复用demo.py逻辑）
    # ----------------------
    robot = build_robot(args.robot)
    tree = build_kinematics_tree(
        urdf_path=robot.urdf_path,
        active_joint_names=robot.get_active_joints()
    )
    mesh_data = get_urdf_mesh(urdf_path=robot.urdf_path, tree=tree, mesh_scale=robot.get_mesh_scale())
    mesh_data_for_ik = get_urdf_mesh_for_projection(
        urdf_path=robot.urdf_path, tree=tree,
        config=robot.get_contact_field_config(), mesh_scale=robot.get_mesh_scale()
    )
    decomposed_static_mesh_data = get_urdf_mesh_decomposed(
        urdf_path=robot.urdf_path, tree=tree,
        override_link_names=robot.get_static_links(), mesh_scale=robot.get_mesh_scale()
    )
    decomposed_mesh_data = get_urdf_mesh_decomposed(
        urdf_path=robot.urdf_path, tree=tree, mesh_scale=robot.get_mesh_scale()
    )
    self_collision_link_pairs = tree.get_self_collision_check_link_pairs(
        link_body_id=decomposed_mesh_data['link_body_id'], whitelist_link=[]
    )
    self_collision_link_pairs = torch.from_numpy(self_collision_link_pairs).cuda().int()
    contact_field = robot.get_contact_field()
    dependency_sets = tree.get_dependency_sets([robot.get_base_link()])
    contact_parent_links = contact_field.get_all_parent_link_names()
    contact_parent_ids = [tree.get_link_id(link) for link in contact_parent_links]
    contact_parent_ids = torch.tensor(contact_parent_ids).cuda()
    dependency_matrix = get_link_dependency_matrix(contact_field, dependency_sets)
    dependency_matrix = dependency_matrix.cuda()
    accel_structure = contact_field.generate_acceleration_structure(method=args.cf_accel)

    # 物体加载
    object = MeshObject(args.object_mesh_path)
    object_area = object.get_area()
    zo_lr = ((object_area / args.n_sample_point) ** 0.5) * args.zo_lr_sigma
    points, normals = object.sample_point_and_normal(count=args.n_sample_point)
    points_all = torch.from_numpy(points).cuda().float()
    normals_all = torch.from_numpy(normals).cuda().float()
    support_point_mask = get_support_point_mask(points_all, normals_all, [0.01])[0]
    points = points_all[torch.where(support_point_mask)]
    normals = normals_all[torch.where(support_point_mask)]

    # GPU缓冲池
    gpu_memory_pool = IKGPUBufferPool(
        n_dof=tree.n_dof(), n_link=tree.n_link(),
        max_batch=min([args.batch_size_outer * args.batch_size_inner, 65536]), retry=10
    )

    # ----------------------
    # 3. 遍历参数组合运行实验
    # ----------------------
    for nnls_iter in tqdm(param_grid["nnls_num_iters"], desc="NNLS Iter"):
        for nnls_lr in param_grid["nnls_lr"]:
            for wrench_alpha in param_grid["wrench_alpha"]:
                for ik_iter in param_grid["ik_finetune_iter"]:
                    try:
                        start_time = time.time()
                        # ----------------------
                        # 4. 推理过程（复用demo.py，替换自定义参数）
                        # ----------------------
                        with torch.no_grad():
                            # 物体位姿采样
                            object_poses, condition = sample_object_pose(
                                n=args.batch_size_outer, points=points, normals=normals,
                                contact_field=contact_field, tree=tree,
                                mesh_data=decomposed_static_mesh_data,
                                sampling_args=get_object_pose_sampling_args(args.object_pose_sampling_strategy, robot)
                            )
                            # 接触场BVH遍历
                            interaction_matrix_hand_point_idx = batch_object_all_contact_fields_interaction(
                                object_pos=points, object_normal=normals, object_pose=object_poses,
                                accel_structure=accel_structure
                            )
                            interaction_matrix = (interaction_matrix_hand_point_idx >= 0).int()
                            link_interaction_matrix = contact_field.reduce_link_interaction(interaction_matrix)

                            # 接触域采样
                            contact_domain_pos, contact_domain_normal, contact_domain_point_idx, \
                            object_poses, contact_link_ids, condition, valid_outer_idx = \
                            sample_pose_and_contact_from_interaction(
                                n_contact=args.n_contact, interaction_matrix=link_interaction_matrix,
                                dependency_matrix=dependency_matrix, object_points=points,
                                object_normals=normals, object_poses=object_poses, condition=condition
                            )

                            # 接触点搜索
                            target_contact_pos, target_contact_normal, target_contact_point_idx, \
                            object_poses, target_contact_link_ids, target_batch_outer_ids = \
                            search_contact_point(
                                contact_domain_pos=contact_domain_pos, contact_domain_normal=contact_domain_normal,
                                contact_domain_point_idx=contact_domain_point_idx, object_poses=object_poses,
                                contact_ids=contact_link_ids, batch_size=args.batch_size_inner,
                                return_hand_frame=True, condition=condition, zo_lr=zo_lr
                            )

                            contact_ids, local_contact_ids = contact_field.sample_contact_ids(
                                interaction_matrix=interaction_matrix[valid_outer_idx],
                                interaction_matrix_hand_point_idx=interaction_matrix_hand_point_idx[valid_outer_idx],
                                target_batch_outer_ids=target_batch_outer_ids,
                                target_contact_link_ids=target_contact_link_ids,
                                target_contact_point_idx=target_contact_point_idx
                            )

                            contact_pos_in_linkf, contact_normal_in_linkf = contact_field.sample_contact_geometry(
                                contact_ids, local_contact_ids
                            )

                            # IK粗优化
                            result = batch_ik(
                                tree=tree, contact_ids=contact_ids, contact_parent_ids=contact_parent_ids,
                                contact_pos_in_linkf=contact_pos_in_linkf.float(),
                                contact_normal_in_linkf=contact_normal_in_linkf.float(),
                                target_contact_pos=target_contact_pos.float(),
                                target_contact_normal=target_contact_normal.float(),
                                object_pose=object_poses.float(), gpu_memory_pool=gpu_memory_pool
                            )
                            
                            # IK细优化（使用自定义迭代次数）
                            result = batch_contact_adjustment(
                                tree=tree, mesh=mesh_data_for_ik, q_init=result["q"], q_mask=result["q_mask"],
                                contact_ids=contact_ids, contact_link_ids=result["contact_link_id"],
                                contact_pos_in_linkf=result["contact_pos"],
                                contact_normal_in_linkf=result["contact_normal"],
                                target_contact_pos=result["target_pos"],
                                target_contact_normal=result["target_normal"],
                                object_pose=result["object_pose"], n_iter=ik_iter,  # 替换IK迭代次数
                                gpu_memory_pool=gpu_memory_pool, ret_mesh_buffer=True
                            )

                            # 后处理（过滤无效抓握）
                            result = batch_assign_free_finger_and_filter(
                                tree=tree, result=result, object_point=points_all,
                                self_collision_link_pairs=self_collision_link_pairs,
                                decomposed_mesh_data=decomposed_mesh_data
                            )

                        # ----------------------
                        # 5. 计算关键指标
                        # ----------------------
                        run_time = time.time() - start_time
                        n_valid_grasps = len(result['q'])  # 有效抓握数
                        
                        # 计算平均wrench score（使用自定义参数）
                        if n_valid_grasps > 0:
                            contact_pos = result['contact_pos'][:n_valid_grasps]
                            contact_normal = result['contact_normal'][:n_valid_grasps]
                            avg_wrench_score, _ = compute_wrench_score_vectorized_custom(
                                contact_pos, contact_normal, wrench_alpha=wrench_alpha
                            )
                            avg_wrench_score = avg_wrench_score.mean().cpu().numpy()
                        else:
                            avg_wrench_score = np.nan

                        # 存储结果
                        results.append({
                            "nnls_num_iters": nnls_iter,
                            "nnls_lr": nnls_lr,
                            "wrench_alpha": wrench_alpha,
                            "ik_finetune_iter": ik_iter,
                            "n_valid_grasps": n_valid_grasps,
                            "avg_wrench_score": avg_wrench_score,
                            "run_time": run_time
                        })

                        # 打印单组结果
                        print(f"\n=== 参数组合 ===")
                        print(f"NNLS迭代次数: {nnls_iter}, NNLS学习率: {nnls_lr}")
                        print(f"Wrench Alpha: {wrench_alpha}, IK微调迭代: {ik_iter}")
                        print(f"有效抓握数: {n_valid_grasps}, 平均Wrench Score: {avg_wrench_score:.4f}")
                        print(f"运行时间: {run_time:.2f}s")

                    except Exception as e:
                        print(f"\n参数组合出错 (nnls_iter={nnls_iter}, nnls_lr={nnls_lr}, wrench_alpha={wrench_alpha}, ik_iter={ik_iter}): {e}")
                        continue

    # ----------------------
    # 6. 保存结果到CSV
    # ----------------------
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv("grasp_param_experiment_results.csv", index=False)
    print("\n实验结果已保存到 grasp_param_experiment_results.csv")

    # ----------------------
    # 7. 可选：可视化最优参数组合的抓握效果
    # ----------------------
    if args.visualize_best:
        # 找到有效抓握数最多、score最小的参数组合
        df_valid = df.dropna(subset=["avg_wrench_score"])
        best_idx = df_valid.loc[
            (df_valid["n_valid_grasps"] == df_valid["n_valid_grasps"].max()) &
            (df_valid["avg_wrench_score"] == df_valid["avg_wrench_score"].min())
        ].index[0]
        best_params = df_valid.iloc[best_idx]
        print(f"\n最优参数组合: {best_params.to_dict()}")

        # 重新运行最优参数并可视化
        from demo import RobotVisualizer
        import open3d as o3d
        import trimesh
        import random

        viewer = RobotVisualizer(robot)
        # 复用上述推理逻辑，使用最优参数运行一次
        # （此处省略重复代码，可直接复制上述推理逻辑并替换最优参数）
        while True:
            idx = random.randint(0, n_valid_grasps - 1)
            robot_mesh = viewer.get_mesh_fk(result['q'][idx:idx+1].detach().cpu().numpy(), visual=True)
            object_mesh = object.mesh.copy()
            object_mesh.apply_transform(result['object_pose'][idx].cpu().numpy())
            object_mesh_o3d = trimesh.Trimesh(vertices=object_mesh.vertices, faces=object_mesh.faces)
            object_mesh_o3d = trimesh_to_open3d(object_mesh_o3d)
            
            material = o3d.visualization.rendering.MaterialRecord()
            material.shader = "defaultLitTransparency"
            material.base_color = [245 / 256, 162 / 256, 98 / 256, 0.8]
            object_mesh = {"name": 'object', "geometry": object_mesh_o3d, "material": material}
            viewer.show(robot_mesh + [object_mesh])

            if input("Continue? (Y/n)") in ['n', 'N']:
                break

# 工具函数：trimesh转open3d
def trimesh_to_open3d(trimesh_mesh):
    import open3d as o3d
    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(trimesh_mesh.vertices)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(trimesh_mesh.faces)
    o3d_mesh.compute_vertex_normals()
    return o3d_mesh

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 基础参数（复用demo.py）
    parser.add_argument("--robot", type=str, default="allegro", help="Robot type (allegro/shadow/leap)")
    parser.add_argument("--object_mesh_path", type=str, default="./assets/object/ycb/021_bleach_cleanser/textured.obj")
    parser.add_argument("--batch_size_outer", type=int, default=128)
    parser.add_argument("--batch_size_inner", type=int, default=256)
    parser.add_argument("--n_contact", type=int, default=4)
    parser.add_argument("--n_sample_point", type=int, default=10000)
    parser.add_argument("--ik_finetune_iter", type=int, default=10)
    parser.add_argument("--cf_accel", type=str, default="lbvh_s2bundle")
    parser.add_argument("--object_pose_sampling_strategy", type=str, default="uniform")
    parser.add_argument("--zo_lr_sigma", type=float, default=0.1)
    # 实验参数
    parser.add_argument("--visualize_best", action="store_true", help="Visualize best parameter result")
    args = parser.parse_args()

    run_experiment(args)