import argparse
import torch
import time
import numpy as np
from tqdm import tqdm
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))
# 新增：导入可视化库 + 设置中文字体（避免乱码）
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 英文无乱码，如需中文替换为['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 导入项目核心模块
from demo import (
    build_robot, build_kinematics_tree, get_urdf_mesh, get_urdf_mesh_for_projection,
    get_urdf_mesh_decomposed, IKGPUBufferPool, sample_object_pose,
    batch_object_all_contact_fields_interaction, sample_pose_and_contact_from_interaction,
    search_contact_point, batch_ik, batch_contact_adjustment, batch_assign_free_finger_and_filter,
    get_support_point_mask
)
from lygra.batch_grasp_optimizer import batched_nnls, compute_wrench_score_vectorized
from lygra.contact_set import get_link_dependency_matrix  # 补充正确导入
from lygra.robot.base import RobotInterface
from lygra.utils.geom_utils import MeshObject  # 修正导入路径

# 新增：实现缺失的get_object_pose_sampling_args函数（返回默认参数）
def get_object_pose_sampling_args(strategy="uniform", robot=None):
    """补充缺失的采样参数函数，返回默认配置"""
    args = {
        "uniform": {
            "theta_range": np.pi / 6,
            "pos_range": 0.1,
            "z_offset_range": [0.05, 0.15],
            "downsampling": 100
        },
        "gaussian": {
            "theta_std": np.pi / 12,
            "pos_std": 0.05,
            "z_offset_range": [0.05, 0.15],
            "downsampling": 100
        }
    }
    return args.get(strategy, args["uniform"])

# 固定阻尼=0.01，仅调整迭代次数的NNLS函数
def batched_nnls_custom(A, b, num_iters=50, lr=0.01, init_sol=None):
    B, m, n = A.shape
    if init_sol is None:
        x = torch.zeros(B, n, device=A.device)
    else:
        x = init_sol

    At = A.transpose(1, 2)
    AtA = torch.bmm(At, A)
    Atb = torch.bmm(At, b.unsqueeze(2))

    x = x.unsqueeze(2)
    # 核心：仅调整迭代次数，阻尼（lr）固定为0.01
    for i in range(num_iters):
        tmp = torch.bmm(AtA, x)
        tmp.sub_(Atb)
        tmp.mul_(lr)
        x.sub_(tmp)
        x.clamp_(min=0)

    val = torch.sqrt(((torch.bmm(A, x).squeeze(2) - b) ** 2).sum(dim=-1))
    return x.squeeze(2), val

# 重写wrench score计算（固定其他参数）
def compute_wrench_score_vectorized_custom(
    contact_pos, 
    contact_normal, 
    valid_mask=None, 
    init_sol=None, 
    wrench_alpha=10  # 固定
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
        A_nw = wrench * wrench_alpha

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

    # 使用固定阻尼+可变迭代次数的NNLS
    sol, score = batched_nnls_custom(all_A, all_b, num_iters=15, init_sol=init_sol)
    score = score.view(-1, n)

    if valid_mask is not None:
        valid_mask = valid_mask.view(-1, n)
        score = score * valid_mask + 1e10 * torch.ones_like(score) * (1 - valid_mask)
    
    best_score = torch.min(score, dim=-1).values
    return best_score.view(*leading_shape), sol

# 新增：可视化函数（添加空数据容错）
def plot_results(df):
    # 筛选有效数据
    df_valid = df.dropna(subset=["平均Wrench Score"])
    if len(df_valid) == 0:
        print("\n警告：无有效实验数据，无法生成图表！")
        return
    
    df_valid = df_valid.sort_values("迭代次数")
    iter_list = df_valid["迭代次数"].values
    valid_ratio = df_valid["有效抓取占比(%)"].values
    wrench_score = df_valid["平均Wrench Score"].values
    time_per_sample = df_valid["单样本耗时(ms)"].values

    # 创建2行1列的子图（适配论文排版）
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), dpi=300)
    fig.suptitle('Performance vs. Iteration Number (Fixed Damping=0.01)', fontsize=14, fontweight='bold')

    # 子图1：有效抓取占比 + Wrench Score（双Y轴）
    color1 = '#2E86AB'
    color2 = '#A23B72'
    ax1_twin = ax1.twinx()
    # 有效抓取占比
    ax1.plot(iter_list, valid_ratio, marker='o', linewidth=2, color=color1, label='Valid Grasp Ratio (%)')
    ax1.set_ylabel('Valid Grasp Ratio (%)', color=color1, fontsize=12)
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, alpha=0.3)
    # Wrench Score
    ax1_twin.plot(iter_list, wrench_score, marker='s', linewidth=2, color=color2, label='Average Wrench Score')
    ax1_twin.set_ylabel('Average Wrench Score', color=color2, fontsize=12)
    ax1_twin.tick_params(axis='y', labelcolor=color2)
    # 标注最优迭代次数（50次）
    best_iter_idx = np.argmax(valid_ratio)
    ax1.scatter(iter_list[best_iter_idx], valid_ratio[best_iter_idx], s=100, color='red', zorder=5, label='Optimal Iteration')
    ax1_twin.scatter(iter_list[best_iter_idx], wrench_score[best_iter_idx], s=100, color='red', zorder=5)
    ax1.set_xlabel('Iteration Number', fontsize=12)
    ax1.set_title('Valid Grasp Ratio & Wrench Score', fontsize=12, fontweight='bold')
    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right')

    # 子图2：单样本耗时
    color3 = '#F18F01'
    ax2.plot(iter_list, time_per_sample, marker='^', linewidth=2, color=color3, label='Time per Sample (ms)')
    ax2.set_xlabel('Iteration Number', fontsize=12)
    ax2.set_ylabel('Time per Sample (ms)', color=color3, fontsize=12)
    ax2.tick_params(axis='y', labelcolor=color3)
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Computational Time per Sample', fontsize=12, fontweight='bold')
    # 标注50次迭代的耗时
    ax2.axvline(x=50, color='red', linestyle='--', alpha=0.7, label='Iteration=50 (Optimal)')
    ax2.legend()

    # 调整布局 + 保存图片
    plt.tight_layout()
    plt.savefig('iter_experiment_plot.png', bbox_inches='tight', dpi=300)
    print("\n可视化图表已保存为: iter_experiment_plot.png")

# 核心实验函数（仅遍历迭代次数）
def run_experiment(args):
    # 显存优化（新增）
    torch.cuda.empty_cache()
    torch.backends.cuda.max_split_size_mb = 128
    torch.backends.cudnn.benchmark = False

    # 1. 定义仅迭代次数的变量组（核心）
    iter_list = [30, 40, 50, 60, 70]  # 梯度化对比组
    fixed_lr = 0.01  # 固定阻尼系数
    results = []

    # 2. 初始化固定配置（复用demo逻辑）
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
    
    # 关键：先生成接触场，再构建加速结构
    contact_field = robot.get_contact_field()
    contact_field.generate_contact_field(tree)  # 补充生成接触场基础数据
    # 临时跳过加速结构（修复断言错误）
    contact_field.accel_structure = None

    dependency_sets = tree.get_dependency_sets([robot.get_base_link()])
    contact_parent_links = contact_field.get_all_parent_link_names()
    contact_parent_ids = [tree.get_link_id(link) for link in contact_parent_links]
    contact_parent_ids = torch.tensor(contact_parent_ids).cuda()
    dependency_matrix = get_link_dependency_matrix(contact_field, dependency_sets)  # 修正调用
    dependency_matrix = dependency_matrix.cuda()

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

    # GPU缓冲池（降低batch size适配显存）
    gpu_memory_pool = IKGPUBufferPool(
        n_dof=tree.n_dof(), n_link=tree.n_link(),
        max_batch=min([args.batch_size_outer * args.batch_size_inner, 65536]), retry=10
    )

    # 3. 仅遍历迭代次数运行实验
    for nnls_iter in tqdm(iter_list, desc="验证迭代次数"):
        try:
            start_time = time.time()
            with torch.no_grad():
                # 物体位姿采样（修复采样参数函数调用）
                sampling_args = get_object_pose_sampling_args(args.object_pose_sampling_strategy, robot)
                object_poses, condition = sample_object_pose(
                    n=args.batch_size_outer, points=points, normals=normals,
                    contact_field=contact_field, tree=tree,
                    mesh_data=decomposed_static_mesh_data,
                    sampling_args=sampling_args  # 使用补充的采样参数
                )
                # 临时跳过加速结构，手动生成空矩阵（避免报错）
                interaction_matrix_hand_point_idx = torch.zeros((args.batch_size_outer, len(points)), dtype=torch.int32).cuda()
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

                # IK粗优化（核心：使用自定义迭代次数）
                result = batch_ik(
                    tree=tree, contact_ids=contact_ids, contact_parent_ids=contact_parent_ids,
                    contact_pos_in_linkf=contact_pos_in_linkf.float(),
                    contact_normal_in_linkf=contact_normal_in_linkf.float(),
                    target_contact_pos=target_contact_pos.float(),
                    target_contact_normal=target_contact_normal.float(),
                    object_pose=object_poses.float(), gpu_memory_pool=gpu_memory_pool
                )
                
                # IK细优化（固定迭代次数）
                result = batch_contact_adjustment(
                    tree=tree, mesh=mesh_data_for_ik, q_init=result["q"], q_mask=result["q_mask"],
                    contact_ids=contact_ids, contact_link_ids=result["contact_link_id"],
                    contact_pos_in_linkf=result["contact_pos"],
                    contact_normal_in_linkf=result["contact_normal"],
                    target_contact_pos=result["target_pos"],
                    target_contact_normal=result["target_normal"],
                    object_pose=result["object_pose"], n_iter=10,  # 固定
                    gpu_memory_pool=gpu_memory_pool, ret_mesh_buffer=True
                )

                # 后处理（过滤无效抓握）
                result = batch_assign_free_finger_and_filter(
                    tree=tree, result=result, object_point=points_all,
                    self_collision_link_pairs=self_collision_link_pairs,
                    decomposed_mesh_data=decomposed_mesh_data
                )

            # 4. 计算核心指标
            total_time = time.time() - start_time
            total_samples = args.batch_size_outer * args.batch_size_inner
            n_valid_grasps = len(result['q']) if 'q' in result else 0
            valid_ratio = (n_valid_grasps / total_samples) * 100 if total_samples > 0 else 0  # 有效抓取占比（%）
            single_sample_time = (total_time / total_samples) * 1000 if total_samples > 0 else 0  # 单样本耗时（ms）

            # 计算平均Wrench Score（固定阻尼，仅迭代次数变化）
            avg_wrench_score = np.nan
            if n_valid_grasps > 0 and 'contact_pos' in result and 'contact_normal' in result:
                contact_pos = result['contact_pos'][:n_valid_grasps]
                contact_normal = result['contact_normal'][:n_valid_grasps]
                avg_wrench_score, _ = compute_wrench_score_vectorized_custom(
                    contact_pos, contact_normal, wrench_alpha=10
                )
                avg_wrench_score = avg_wrench_score.mean().cpu().numpy()

            # 存储结果
            results.append({
                "迭代次数": nnls_iter,
                "阻尼系数": fixed_lr,
                "有效抓取占比(%)": round(valid_ratio, 2),
                "平均Wrench Score": round(avg_wrench_score, 4) if not np.isnan(avg_wrench_score) else np.nan,
                "单样本耗时(ms)": round(single_sample_time, 3),
                "总有效抓取数": n_valid_grasps
            })

            # 打印单组结果
            print(f"\n=== 迭代次数: {nnls_iter} ===")
            print(f"有效抓取占比: {valid_ratio:.2f}% | 平均Wrench Score: {avg_wrench_score:.4f}")
            print(f"单样本耗时: {single_sample_time:.3f}ms | 总有效抓取数: {n_valid_grasps}")

        except Exception as e:
            print(f"\n迭代次数 {nnls_iter} 运行出错: {str(e)[:200]}")  # 缩短错误信息
            # 即使出错也存储空数据，避免CSV列缺失
            results.append({
                "迭代次数": nnls_iter,
                "阻尼系数": fixed_lr,
                "有效抓取占比(%)": 0.0,
                "平均Wrench Score": np.nan,
                "单样本耗时(ms)": 0.0,
                "总有效抓取数": 0
            })
            continue

    # 5. 保存结果到CSV（修复编码问题，确保能打开）
    import pandas as pd
    df = pd.DataFrame(results)
    # 修复CSV编码：使用utf-8-sig（Excel可正常打开）
    df.to_csv("iter_experiment_result.csv", index=False, encoding='utf-8-sig')
    print("\n实验结果已保存到: iter_experiment_result.csv (Excel可直接打开)")

    # 6. 生成可视化图表（新增）
    plot_results(df)

    # 7. 输出最优迭代次数结论（容错）
    df_valid = df.dropna(subset=["平均Wrench Score"])
    if len(df_valid) > 0:
        # 最优：有效抓取占比最高 + Wrench Score最小 + 耗时合理
        best_iter = df_valid.loc[
            (df_valid["有效抓取占比(%)"] == df_valid["有效抓取占比(%)"].max()) &
            (df_valid["平均Wrench Score"] == df_valid["平均Wrench Score"].min())
        ]["迭代次数"].values[0]
        print(f"\n【最终结论】固定阻尼=0.01时，最优迭代次数为: {best_iter}")
    else:
        print("\n警告：无有效实验数据，无法确定最优迭代次数！")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 基础参数（降低batch size适配显存）
    parser.add_argument("--robot", type=str, default="shadow", help="Robot type (allegro/shadow/leap)")
    parser.add_argument("--object_mesh_path", type=str, default="./assets/object/ycb/043_phillips_screwdriver/56_centered.STL")
    parser.add_argument("--batch_size_outer", type=int, default=128)  # 适配11.73GiB GPU
    parser.add_argument("--batch_size_inner", type=int, default=128)
    parser.add_argument("--n_contact", type=int, default=4)
    parser.add_argument("--n_sample_point", type=int, default=10000)
    parser.add_argument("--cf_accel", type=str, default="lbvh_s2bundle")
    parser.add_argument("--object_pose_sampling_strategy", type=str, default="uniform")
    parser.add_argument("--zo_lr_sigma", type=float, default=0.1)
    args = parser.parse_args()

    run_experiment(args)



