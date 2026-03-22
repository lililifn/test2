import os
import time
import torch
import numpy as np
import trimesh
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

from lygra.robot.ggt import GGT
from lygra.contact_field import build_contact_field
from lygra.kinematics import batch_fk

def visualize_ggt_contact_hq_final():
    # 1. 机器人与数据初始化 (严格保留密度参数)
    robot = GGT()
    MESH_DIR = "./assets/hand/ggt_hand/meshes" 
    urdf_path = robot.get_default_urdf_path()
    config = robot.get_contact_field_config()
    
    print("正在构建高密度接触场...")
    # 🌟 关键修复：补全 patch_pos_dist_tol 和 patch_rot_dist_tol 确保点云不被削减
    cf = build_contact_field(
        urdf_path, 
        config, 
        mesh_scale=robot.get_mesh_scale(),
        patch_pos_dist_tol=0.005,  # 保持原始高密度
        patch_rot_dist_tol=0.1     # 保持原始采样精度
    )

    tree = robot.get_kinematics_tree()
    lower, upper = tree.get_active_joint_limit()
    q_default = (lower + upper) / 2  
    
    # FK 计算位姿
    q_tensor = torch.from_numpy(q_default).float().unsqueeze(0).cuda()
    fk_result = batch_fk(tree, q_tensor)
    link_poses = fk_result["link"][0].cpu().numpy()
    link_names = tree.links

    # 计算绿色点云 (Global Space)
    allowed_points = []
    # Movable Links
    for i, patch_vecs in enumerate(cf.all_patch_keyvectors):
        link_id = tree.get_link_id(cf.all_patch_parent_link_names[i])
        pose = link_poses[link_id]
        local_pos_h = np.hstack([patch_vecs[:, :3], np.ones((patch_vecs.shape[0], 1))])
        allowed_points.append((pose @ local_pos_h.T).T[:, :3])
    
    # Static Links (Base)
    if len(cf.all_static_patch_keyvectors) > 0:
        base_id = tree.get_link_id(tree.get_base_link())
        base_pose = link_poses[base_id]
        static_local_pos = np.concatenate(cf.all_static_patch_keyvectors)[:, :3]
        static_local_pos_h = np.hstack([static_local_pos, np.ones((static_local_pos.shape[0], 1))])
        allowed_points.append((base_pose @ static_local_pos_h.T).T[:, :3])
    
    all_contact_pts = np.concatenate(allowed_points, axis=0) if allowed_points else np.empty((0, 3))

    # 2. GUI 环境初始化
    app = gui.Application.instance
    app.initialize()

    w = app.create_window(title="GGT Contact Field - High Density HQ", width=1920, height=1080)
    w_scene = gui.SceneWidget()
    w_scene.scene = rendering.Open3DScene(w.renderer)
    w.add_child(w_scene)
    
    scene = w_scene.scene
    scene.set_background([1.0, 1.0, 1.0, 1.0]) 
    
    try:
        w_scene.scene.set_lighting(w_scene.scene.LightingProfile.MED_SHADOWS, (1.0, 1.0, 1.0))
        w_scene.enable_scene_caching(True)
    except: pass

    # =========================================================================
    # 3. 材质定义 (Base实心深灰，手指0.8透明中灰)
    # =========================================================================
    mat_base_link = rendering.MaterialRecord()
    mat_base_link.shader = "defaultLit"
    mat_base_link.base_color = np.asarray([0.35, 0.35, 0.35, 1.0])
    
    mat_finger_link = rendering.MaterialRecord()
    mat_finger_link.shader = "defaultLitTransparency"
    mat_finger_link.base_color = np.asarray([0.6, 0.6, 0.6, 0.8])

    mat_pcd = rendering.MaterialRecord()
    mat_pcd.shader = "defaultUnlit"
    mat_pcd.base_color = np.asarray([0.0, 1.0, 0.0, 1.0])
    mat_pcd.point_size = 3.0 # 点的大小

    # =========================================================================
    # 4. 组装场景
    # =========================================================================
    bounds = o3d.geometry.AxisAlignedBoundingBox()

    for link_name, pose in zip(link_names, link_poses):
        mesh_path = os.path.join(MESH_DIR, f"{link_name}.STL")
        if not os.path.exists(mesh_path):
            mesh_path = os.path.join(MESH_DIR, f"{link_name}.stl")
        if not os.path.exists(mesh_path): continue
            
        mesh_trimesh = trimesh.load(mesh_path)
        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh_trimesh.vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh_trimesh.faces)
        
        o3d_mesh.compute_vertex_normals()
        o3d_mesh.transform(pose)
        
        # 🌟 材质分配：严格根据名称区分
        if link_name == "base_link":
            current_mat = mat_base_link
        else:
            current_mat = mat_finger_link
        
        scene.add_geometry(link_name, o3d_mesh, current_mat)
        bounds += o3d_mesh.get_axis_aligned_bounding_box()

    # 添加高密度点云
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_contact_pts)
    scene.add_geometry("contact_pcd", pcd, mat_pcd)

    w_scene.setup_camera(60.0, bounds, bounds.get_center())

    # =========================================================================
    # 5. UI 按钮保存截图系统
    # =========================================================================
    em = w.theme.font_size
    panel = gui.Vert(0, gui.Margins(em, em, em, em))
    btn_save = gui.Button("📷 Save HQ Image")
    
    def on_save_clicked():
        filename = os.path.join(os.path.abspath(os.getcwd()), "ggt_contact_field_dense.png")
        print(f"\n📸 [系统] 提取画面...")
        try:
            panel.visible = False
            image = app.render_to_image(w_scene.scene, w.size.width, w.size.height)
            o3d.io.write_image(filename, image)
            time.sleep(0.5)
            if os.path.exists(filename):
                print(f"✅ [成功] 路径: {filename}")
            def restore():
                time.sleep(0.5)
                panel.visible = True
            import threading
            threading.Thread(target=restore).start()
        except Exception as e:
            print(f"❌ 错误: {e}")
            panel.visible = True

    btn_save.set_on_clicked(on_save_clicked)
    panel.add_child(btn_save)
    w.add_child(panel)

    def on_layout(layout_context):
        r = w.content_rect
        w_scene.frame = r
        pref = panel.calc_preferred_size(layout_context, gui.Widget.Constraints())
        panel.frame = gui.Rect(r.x + 20, r.y + 20, pref.width, pref.height)
    w.set_on_layout(on_layout)

    print("\n[Visualizer] 准备就绪！")
    print(f" - 当前接触点总数: {len(all_contact_pts)}")
    print(" - Base Link: 实体深灰 | 手指: 0.8 透明")
    app.run()

if __name__ == "__main__":
    visualize_ggt_contact_hq_final()