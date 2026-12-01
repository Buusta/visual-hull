import pyrealsense2 as rs

ctx = rs.context()

for device in ctx.query_devices():
    print(device.get_info(rs.camera_info.name))

    sensor = device.first_depth_sensor()
    for profile in sensor.get_stream_profiles():
        video = profile.as_video_stream_profile()
        print(
            video.width(),
            "x",
            video.height(),
            profile.fps(),
            profile.format()
        )

print("Hi")
