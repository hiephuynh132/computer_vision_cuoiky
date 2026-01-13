import open3d as o3d

# Đọc file PLY
ply_path = "79_8257_17428_noK.ply"
obj_path = "79_8257_17428_noK.obj"

geometry = o3d.io.read_triangle_mesh(ply_path)

# Nếu là point cloud (không có face)
if geometry.is_empty():
    pcd = o3d.io.read_point_cloud(ply_path)
    o3d.io.write_point_cloud(obj_path, pcd)
else:
    geometry.compute_vertex_normals()
    o3d.io.write_triangle_mesh(obj_path, geometry)

print("Done!")
