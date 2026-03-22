import open3d as o3d
import numpy as np

def center_and_save_stl(input_path, output_path):
    print(f"正在读取: {input_path}")
    mesh = o3d.io.read_triangle_mesh(input_path)
    
    if mesh.is_empty():
        print("读取失败，请检查路径。")
        return

    # 1. 获取模型当前的几何中心
    current_center = mesh.get_center()
    print(f"当前几何中心在: {current_center}")

    # 2. 将模型平移，使其对齐到原点
    mesh.translate(-current_center)
    print("已将模型平移至原点 [0, 0, 0]。")

    # 3. 重新计算法线（解决 Write STL failed 报错）
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()

    # 4. 保存文件
    o3d.io.write_triangle_mesh(output_path, mesh)
    print(f"已保存居中后的模型至: {output_path}")

if __name__ == "__main__":
    input_stl = "./assets/object/ycb/043_phillips_screwdriver/56.STL"
    output_stl = "./assets/object/ycb/043_phillips_screwdriver/56_centered.STL"
    
    center_and_save_stl(input_stl, output_stl)