import os
import torch
import numpy as np
import matplotlib.pyplot as plt

# 开启刚才我们在 lygra/kinematics.py 里埋下的“误差打点探针”开关
os.environ['RECORD_IK_ERROR'] = '1'

# 导入 Lightning Grasp 核心库正确的加载方法
from lygra.kinematics import batch_contact_ik
from lygra.robot import build_robot
from lygra.kinematics import build_kinematics_tree

def run_damping_sweep():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # ================= 1. 正确实例化你的机械手模型 =================
    robot_name = "allegro" # 【重要】：如果你给你的手命名为 "ggthand"，请在这里改成 "ggthand"
    robot = build_robot(robot_name)
    
    # 建立运动学树
    tree = build_kinematics_tree(
        urdf_path=robot.urdf_path,
        active_joint_names=robot.get_active_joints()
    ).to(device)
    
    batch_size = 1
    n_contact = 4 # 假设测试四指抓取
    
    # ================= 2. 伪造一组测试目标数据 =================
    target_pos = torch.rand(batch_size, n_contact, 3, device=device) * 0.1
    target_normal = torch.zeros(batch_size, n_contact, 3, device=device)
    target_normal[..., 2] = 1.0 # 假设法线朝上
    
    contact_pos_in_linkf = torch.zeros(batch_size, n_contact, 3, device=device)
    contact_normal_in_linkf = torch.zeros(batch_size, n_contact, 3, device=device)
    contact_normal_in_linkf[..., 2] = 1.0
    
    # 设置接触手指的 Link ID（随便取几个合法的末端指节索引）
    contact_link_ids = torch.tensor([[4, 9, 14, 19]], device=device) 
    
    # ================= 3. 锁定同一起跑线 (固定初始关节角) =================
    # 获取关节限位，并在限位内随机生成一个初始姿态，供所有测试共同使用
    joint_limit_lower, joint_limit_upper = tree.get_active_joint_limit()
    lower = torch.from_numpy(joint_limit_lower).to(device)
    upper = torch.from_numpy(joint_limit_upper).to(device)
    # 生成 [1, n_dof] 的随机合法姿态
    q_init = torch.rand(batch_size, tree.n_dof(), device=device) * (upper - lower) + lower

    # ================= 4. 核心：阻尼系数消融比赛 =================
    damping_candidates = [0.05, 0.02, 0.01, 0.005, 0.002]
    max_test_iters = 100 # 给定绝对充足的迭代步数
    
    for damping in damping_candidates:
        print(f"正在测试阻尼系数: lambda = {damping}")
        # 调用底层 IK 进行赛跑
        _ = batch_contact_ik(
            tree=tree,
            target_pos=target_pos,
            target_normal=target_normal,
            contact_pos_in_linkf=contact_pos_in_linkf,
            contact_normal_in_linkf=contact_normal_in_linkf,
            contact_link_ids=contact_link_ids,
            n_retry=1,
            max_iter=max_test_iters,
            regularization=damping, # 注入当前的阻尼系数
            q_init=q_init.clone(),  # 强制使用完全相同的起点
            single_update_mode=False,
            verbose=False # 关闭 IK 内部多余的进度条输出，以免刷屏
        )
    
    print("所有测试完成，.npy 数据文件已生成！")

if __name__ == '__main__':
    run_damping_sweep()