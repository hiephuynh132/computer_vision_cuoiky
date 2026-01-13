import cv2
import os
from glob import glob

for src_path in glob("./dtu/*"):
    vid = src_path.split("/")[-1]

    # ===== CONFIG =====
    image_folder = f"/root/ai/hiep/cnn/SuperGluePretrainedNetwork/dtu/{vid}/images"        # thư mục chứa ảnh jpg
    output_video = f"{vid}.mp4"    # video đầu ra
    fps = 25                       # frame per second
    # ==================

    # Lấy danh sách ảnh .jpg và sort theo tên
    images = sorted([
        img for img in os.listdir(image_folder)
        if img.lower().endswith(".jpg")
    ])

    if not images:
        raise ValueError("Không tìm thấy ảnh .jpg trong folder")

    # Đọc frame đầu để lấy size
    first_frame = cv2.imread(os.path.join(image_folder, images[0]))
    height, width, _ = first_frame.shape

    # Khởi tạo VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    # Ghi từng frame
    for image in images:
        img_path = os.path.join(image_folder, image)
        frame = cv2.imread(img_path)

        if frame is None:
            print(f"Skip {image} (không đọc được)")
            continue

        video.write(frame)

    video.release()
    print("Done! Video đã được tạo:", output_video)
