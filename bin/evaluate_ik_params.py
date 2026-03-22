import torch
import numpy as np
import matplotlib.pyplot as plt

# 假设你已经加载了 GGThand 的 kinematics tree 和目标接触点
# tree = ...
# target_pos = ... (例如 [batch_size, n_contact, 3])
# target_normal = ...

def run_ik_ablation_experiment(tree, target_pos, target_normal, contact_pos_in_linkf, contact_link_ids, q_init):
    """
    运行真实 IK 参数消融实验，记录不同阻尼系数下的误差收敛过程
    """
    max_test_iters = 100  # 测试一个较大的迭代上限，看看在哪里收敛
    
    # 你要对比的阻尼系数列表 (Regularization / Damping lambda)
    damping_candidates = [0.1, 0.01, 0.001, 1e-4]
    
    # 用于保存实验结果的字典
    experiment_results = {}
    
    for damping in damping_candidates:
        print(f"Running IK evaluation for Damping (lambda) = {damping}")
        
        # 每次测试必须使用完全相同的初始关节角
        q_current = q_init.clone()
        error_history = []
        
        for it in range(max_test_iters):
            # 1. 运行你的真实前向运动学 (FK)，获取当前的接触点三维坐标
            # current_contact_pos = tree.batch_forward_kinematics(...)
            
            # 2. 计算当前位置残差 (误差向量)
            pos_err = target_pos - current_contact_pos  # [batch_size, n_contact, 3]
            
            # 3. 计算所有 batch 和接触点的平均欧氏距离误差 (转化为毫米 mm)
            mean_err_mm = torch.norm(pos_err, dim=-1).mean().item() * 1000.0
            error_history.append(mean_err_mm)
            
            # 4. 计算雅可比矩阵 (包含你定制的 Mimic 关节叠加逻辑)
            # J = tree.compute_jacobian(...)
            
            # 5. 真实的阻尼最小二乘法 (DLS) 更新公式
            # 注意：这里的 damping 就是我们正在遍历的参数
            # dq = J.T @ inv(J @ J.T + damping * I) @ pos_err
            # q_current = q_current + step_size * dq
            
            # (如果误差已经极小，可以提前 break，但为了画完整的图，通常跑完)
            
        experiment_results[damping] = error_history

    return experiment_results

# ========== 运行实验并用真实数据画图 ==========
# results = run_ik_ablation_experiment(...)

# 使用 matplotlib 绘制真实的收敛曲线
plt.figure(figsize=(10, 6))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

for idx, (damping, errors) in enumerate(experiment_results.items()):
    plt.plot(range(len(errors)), errors, label=f'Damping $\lambda={damping}$', 
             linewidth=2.5, color=colors[idx])

plt.axhline(y=1.0, color='k', linestyle='--', label='Tolerance Threshold (1.0 mm)')

plt.title('Real GGThand IK Convergence Ablation', fontsize=16, fontweight='bold')
plt.xlabel('Number of Iterations', fontsize=14)
plt.ylabel('Mean Position Error (mm)', fontsize=14)
plt.xlim(0, 100)
# 找到最佳参数的收敛点，比如你发现 0.01 在 50 次左右降到了 1mm 以下
plt.axvline(x=50, color='gray', linestyle=':', alpha=0.7)
plt.text(52, 5, 'Chosen max_iter=50', fontsize=12, color='gray')

plt.legend(fontsize=12)
plt.grid(True, linestyle='-.', alpha=0.5)
plt.tight_layout()
plt.savefig('real_ik_convergence.png', dpi=300)
plt.show()