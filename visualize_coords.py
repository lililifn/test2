import os
import time
import numpy as np
import torch
import trimesh
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

from lygra.robot import build_robot
from lygra.kinematics import batch_fk

def visualize_robot_open3d_transparent_hq(robot_name="ggt", mesh_dir="./assets/hand/ggt_hand/meshes", joint_q=None):
    app = gui.Application.instance
    app.initialize()

    print("正在计算机械手正运动学 (FK)...")
    robot = build_robot(robot_name)
    tree = robot.get_kinematics_tree()

    if joint_q is None:
        lower, upper = tree.get_active_joint_limit()
        joint_q = (lower + upper) / 2  
        
    q = torch.from_numpy(joint_q).float().cuda().view(1, -1)
    link_poses = batch_fk(tree, q)["link"].detach().cpu().numpy()[0]
    link_names = tree.links

    print("正在加载网格并配置材质 (Base实心，其余半透)...")
    
    w = app.create_window(
        title="Lightning Grasp - HQ Render (Solid Base + Transparent Fingers)", 
        width=1920, 
        height=1080
    )
    
    w_scene = gui.SceneWidget()
    w_scene.scene = rendering.Open3DScene(w.renderer)
    w.add_child(w_scene)
    
    scene = w_scene.scene
    scene.set_background([1.0, 1.0, 1.0, 1.0]) 
    
    try:
        w_scene.scene.set_lighting(w_scene.scene.LightingProfile.MED_SHADOWS, (1.0, 1.0, 1.0))
        w_scene.enable_scene_caching(True)
    except Exception:
        pass 

    # =========================================================================
    # 3. 🌟 材质定义：精确区分实体与半透 🌟
    # =========================================================================
    # A. base_link (深灰色，完全不透明实体)
    mat_base_link = rendering.MaterialRecord()
    mat_base_link.shader = "defaultLit"  # 使用实体光照着色器
    mat_base_link.base_color = np.asarray([0.35, 0.35, 0.35, 1.0]) # Alpha = 1.0
    
    # B. 手指连杆 (浅灰色，半透明 65%)
    alpha_val = 0.8  
    mat_finger_link = rendering.MaterialRecord()
    mat_finger_link.shader = "defaultLitTransparency" # 使用透明着色器
    mat_finger_link.base_color = np.asarray([0.6, 0.6, 0.6, alpha_val])

    # C. 坐标轴材质 (保持实心、无光照)
    mat_axis = rendering.MaterialRecord()
    mat_axis.shader = "defaultUnlit" 

    bounds = None 

    for link_name, pose in zip(link_names, link_poses):
        
        # 隐藏 base_link 的坐标系
        if link_name != "base_link":
            axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.025)
            axis.transform(pose)
            scene.add_geometry(f"{link_name}_axis", axis, mat_axis)

        mesh_path = os.path.join(mesh_dir, f"{link_name}.STL")
        if not os.path.exists(mesh_path):
            mesh_path = os.path.join(mesh_dir, f"{link_name}.stl")
        if not os.path.exists(mesh_path):
            continue
            
        mesh_trimesh = trimesh.load(mesh_path)
        
        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh_trimesh.vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh_trimesh.faces)
        
        o3d_mesh.compute_vertex_normals()
        o3d_mesh.transform(pose)
        
        mesh_box = o3d_mesh.get_axis_aligned_bounding_box()
        if bounds is None:
            bounds = mesh_box
        else:
            bounds += mesh_box

        # 根据连杆名称应用对应的材质
        if link_name == "base_link":
            current_mat = mat_base_link
        else:
            current_mat = mat_finger_link
        
        scene.add_geometry(link_name, o3d_mesh, current_mat)

    if bounds is not None:
        w_scene.setup_camera(60.0, bounds, bounds.get_center())

    # =========================================================================
    # 5. 可视化 UI 按钮截图系统
    # =========================================================================
    em = w.theme.font_size
    panel = gui.Vert(0, gui.Margins(em, em, em, em))
    btn_save = gui.Button("📷 Save HQ Image")
    
    def on_save_clicked():
        save_dir = os.path.abspath(os.getcwd())
        filename = os.path.join(save_dir, "ggt_hand_hq_render.png")
        print(f"\n📸 [系统] 按钮被点击！正在提取画面...")
        
        try:
            panel.visible = False
            
            # 同步渲染提取图片
            image = app.render_to_image(w_scene.scene, w.size.width, w.size.height)
            o3d.io.write_image(filename, image)
            
            time.sleep(0.5)
            if os.path.exists(filename):
                print(f"✅ [大功告成] 图片成功写入硬盘！")
                print(f"👉 绝对路径: {filename}")
            else:
                print(f"❌ [错误] 你的服务器不支持离屏渲染，请使用系统截图工具！")

            def restore_panel():
                time.sleep(0.5)
                panel.visible = True
            import threading
            threading.Thread(target=restore_panel).start()
            
        except Exception as e:
            print(f"❌ API 异常: {e}")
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

    # =========================================================================
    # 6. 启动渲染
    # =========================================================================
    print("\n[Visualizer] 准备就绪！")
    print(" - 🌟 调整好视角后，点击左上角的【📷 Save HQ Image】按钮即可截图。")
    print(" - 关闭窗口即可退出。\n")

    app.run()

if __name__ == "__main__":
    MESH_DIR = "./assets/hand/ggt_hand/meshes" 

    visualize_robot_open3d_transparent_hq(
        robot_name="ggt", 
        mesh_dir=MESH_DIR
    )