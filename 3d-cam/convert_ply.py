
from plyfile import PlyData

input_path = "pointcloud.ply"
output_path = "pointcloud_ascii.ply"

# Read the binary PLY
ply = PlyData.read(input_path)

# Write it back in ASCII format
ply.text = True
ply.write(output_path)

print(f"Converted {input_path} -> {output_path}")
print(f"Vertices: {len(ply['vertex'].data)}")
