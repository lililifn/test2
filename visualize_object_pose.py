import open3d as o3d
import numpy as np

def view_stl_with_coordinates(file_path):
    # 1. 读取 STL 文件
    mesh = o3d.io.read_triangle_mesh(file_path)
    
    if mesh.is_empty():
        print(f"读取失败：文件不存在或为空 -> {file_path}")
        return

    # 2. 获取模型的大小和位置信息，帮你排查问题
    bbox = mesh.get_axis_aligned_bounding_box()
    min_bound = bbox.get_min_bound()
    max_bound = bbox.get_max_bound()
    extent = bbox.get_extent() # 物体长宽高
    max_size = max(extent)     # 物体最大边的长度
    
    print(f"--- 模型信息 ---")
    print(f"X 轴范围: {min_bound[0]:.4f} 到 {max_bound[0]:.4f}")
    print(f"Y 轴范围: {min_bound[1]:.4f} 到 {max_bound[1]:.4f}")
    print(f"Z 轴范围: {min_bound[2]:.4f} 到 {max_bound[2]:.4f}")
    print(f"物体最大尺寸: {max_size:.4f}")
    print(f"----------------")

    mesh.compute_vertex_normals()

    # 3. 动态生成坐标系（尺寸设为物体最大边的 1.5 倍，这样绝对能看清比例）
    # 稍微给个保底大小，防止物体太小导致报错
    frame_size = max(max_size * 1.5, 0.01) 
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=frame_size, 
        origin=[0, 0, 0]
    )

    # 4. 可视化
    print("正在打开可视化窗口...")
    o3d.visualization.draw_geometries(
        [mesh, coordinate_frame], 
        window_name="Open3D STL Viewer",
        width=1024, 
        height=768,
        mesh_show_back_face=True
    )

if __name__ == "__main__":
    stl_path = "./assets/object/ycb/043_phillips_screwdriver/56_centered.STL" 
    view_stl_with_coordinates(stl_path)