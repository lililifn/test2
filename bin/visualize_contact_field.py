import trimesh
import numpy as np
import os

def check_normal(normal, ref_vector, angle):
    ref_vector = np.array(ref_vector).flatten()
    ref_vector = ref_vector / np.linalg.norm(ref_vector)
    cos_theta = np.clip(np.dot(normal, ref_vector), -1.0, 1.0)
    return cos_theta > np.cos(angle)

def visualize_link(mesh_path, config, is_static=False):
    print(f"\n[{'Static' if is_static else 'Movable'} Link] Loading: {mesh_path}")
    if not os.path.exists(mesh_path):
        print(f"Error: 找不到模型文件: {mesh_path}")
        return

    mesh = trimesh.load(mesh_path)
    
    if not is_static:
        valid_mask = np.ones(len(mesh.faces), dtype=bool)
        if "disabled_normal" in config:
            for disable_v, angle in config["disabled_normal"]:
                for i, normal in enumerate(mesh.face_normals):
                    if check_normal(normal, disable_v, angle):
                        valid_mask[i] = False
    else:
        valid_mask = np.zeros(len(mesh.faces), dtype=bool)
        if "allowed_normal" in config:
            for allow_v, angle in config["allowed_normal"]:
                for i, normal in enumerate(mesh.face_normals):
                    if check_normal(normal, allow_v, angle):
                        valid_mask[i] = True

    # 涂色: 红色为屏蔽，绿色为合法
    mesh.visual.face_colors = [255, 0, 0, 255]
    valid_count = 0
    for i in range(len(mesh.faces)):
        if valid_mask[i]:
            mesh.visual.face_colors[i] = [0, 255, 0, 255]
            valid_count += 1

    print(f"-> 总面数: {len(mesh.faces)} | 允许抓取(绿色): {valid_count} | 屏蔽区域(红色): {len(mesh.faces) - valid_count}")
    
    # 移除原有的 mesh.show() 弹窗，改为保存文件
    base_name = os.path.basename(mesh_path).replace('.STL', '').replace('.stl', '')
    save_filename = f"{base_name}_colored.ply"
    mesh.export(save_filename)
    print(f"-> 已导出着色模型: {save_filename}")

if __name__ == "__main__":
    MESH_DIR = "./assets/hand/ggt_hand/meshes" 

    my_contact_config = {
        "movable_link": {
            "f1_p3_link": {
                "disabled_normal": [
                    (np.array([0.0, -1.0, 0.0]), 3.1415926 / 2)
                ]
            },
            "f4_p2_link": {
                "disabled_normal": [
                    (np.array([0.0, 1.0, 0.0]), 3.1415926 / 2)
                ]
            }
        },
        "static_link": {
            "base_link": {
                "allowed_normal": [
                    (np.array([1.0, 0.0, 0.0]), 3.1415926 * 0.25)
                ]
            }
        }
    }

    visualize_link(os.path.join(MESH_DIR, "f1_p3_link.STL"), my_contact_config["movable_link"].get("f1_p3_link", {}), False)
    visualize_link(os.path.join(MESH_DIR, "f4_p2_link.STL"), my_contact_config["movable_link"].get("f4_p2_link", {}), False)
    visualize_link(os.path.join(MESH_DIR, "base_link.STL"), my_contact_config["static_link"].get("base_link", {}), True)