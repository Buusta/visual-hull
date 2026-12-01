
import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 6)

try:
    pipeline.start(config)

    # Allow the depth stream to settle
    for _ in range(30):
        frames = pipeline.wait_for_frames()

    depth_frame = frames.get_depth_frame()
    if not depth_frame:
        raise RuntimeError("No depth frame received")

    # Generate the point cloud and export it
    pointcloud = rs.pointcloud()
    points = pointcloud.calculate(depth_frame)

    points.export_to_ply("pointcloud.ply", depth_frame)

    print("Saved pointcloud.ply")

finally:
    pipeline.stop()
