# -*- coding: utf-8 -*-
"""
preprocessing.py

Tiền xử lý video: tách frame từ video test và lưu vào thư mục frames.
Script này chạy độc lập, không phụ thuộc vào predict.py

Cách sử dụng:
python preprocessing.py \
    --test_json /data/public_test/public_test.json \
    --video_root /data/public_test/videos \
    --frames_root /tmp/frames \
    --num_extract_frames 4 \
    --short_side 336
"""

import os
import cv2
import json
import glob
import argparse
from typing import List, Dict
from PIL import Image
from tqdm import tqdm


def ensure_dir(p: str):
    """Tạo thư mục nếu chưa tồn tại."""
    os.makedirs(p, exist_ok=True)


def video_to_frames_uniform(
    video_path: str,
    out_dir: str,
    num_frames: int = 4,
    short_side: int = 448
) -> int:
    """
    Tách num_frames khung hình theo vị trí đều (uniform), resize theo short_side,
    lưu f00.jpg, f01.jpg, ...

    Args:
        video_path: Đường dẫn tới file video
        out_dir: Thư mục lưu frame
        num_frames: Số frame cần tách
        short_side: Kích thước cạnh ngắn sau khi resize

    Returns:
        Số frame đã lưu thành công
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return 0

    # Chọn frame đều nhau trong video
    idxs = [int(total * (i + 1) / (num_frames + 1)) for i in range(num_frames)]
    saved = 0

    for i, fi in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue

        # BGR -> RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(frame)

        # Resize theo short_side, giữ tỉ lệ
        w, h = im.size
        if short_side > 0 and min(w, h) != short_side:
            if w < h:
                nw, nh = short_side, int(h * (short_side / w))
            else:
                nh, nw = short_side, int(w * (short_side / h))
            im = im.resize((nw, nh), Image.BICUBIC)

        im.save(os.path.join(out_dir, f"f{i:02d}.jpg"), quality=90)
        saved += 1

    cap.release()
    return saved


def read_test_items(test_json_path: str) -> List[Dict]:
    """Đọc danh sách test items từ file JSON."""
    with open(test_json_path, "r", encoding="utf-8") as f:
        js = json.load(f)
    return js["data"] if isinstance(js, dict) and "data" in js else js


def preprocess_videos(
    test_json: str,
    video_root: str,
    frames_root: str,
    num_extract_frames: int = 4,
    short_side: int = 448,
    skip_existing: bool = True
):
    """
    Tiền xử lý tất cả video: tách frame và lưu vào thư mục.

    Args:
        test_json: Đường dẫn tới file JSON chứa danh sách video
        video_root: Thư mục chứa các file video
        frames_root: Thư mục lưu frame
        num_extract_frames: Số frame tách cho mỗi video
        short_side: Kích thước cạnh ngắn sau resize
        skip_existing: Bỏ qua video đã có frame
    """
    ensure_dir(frames_root)

    # Đọc danh sách test items
    test_items = read_test_items(test_json)
    print(f"Tìm thấy {len(test_items)} video cần xử lý")

    processed = 0
    skipped = 0
    failed = 0

    for ex in tqdm(test_items, desc="Extracting frames"):
        vid_rel = ex["video_path"]
        vid_name = os.path.splitext(os.path.basename(vid_rel))[0]
        out_dir = os.path.join(frames_root, vid_name)

        # Kiểm tra xem đã có frame chưa
        if skip_existing:
            have_frames = (
                os.path.isdir(out_dir) and
                len(glob.glob(os.path.join(out_dir, "f*.jpg"))) >= 1
            )
            if have_frames:
                skipped += 1
                continue

        ensure_dir(out_dir)

        # Tìm đường dẫn video
        vpath = os.path.join(video_root, f"{vid_name}.mp4")
        if not os.path.exists(vpath):
            # Thử fallback với relative path
            alt = os.path.join("data", vid_rel) if not os.path.isabs(vid_rel) else vid_rel
            vpath = alt

        if not os.path.exists(vpath):
            print(f"⚠ Không tìm thấy video: {vpath}")
            # Tạo frame trắng làm fallback
            Image.new("RGB", (short_side, short_side), "white").save(
                os.path.join(out_dir, "f00.jpg"), quality=90
            )
            failed += 1
            continue

        # Tách frame
        saved = video_to_frames_uniform(
            vpath,
            out_dir,
            num_frames=num_extract_frames,
            short_side=short_side,
        )

        if saved == 0:
            # Tạo frame trắng nếu không tách được
            Image.new("RGB", (short_side, short_side), "white").save(
                os.path.join(out_dir, "f00.jpg"), quality=90
            )
            failed += 1
        else:
            processed += 1

    print(f"\n✓ Hoàn tất tiền xử lý:")
    print(f"  - Đã xử lý: {processed} video")
    print(f"  - Bỏ qua: {skipped} video (đã có frame)")
    print(f"  - Thất bại: {failed} video")
    print(f"  - Tổng: {len(test_items)} video")


def main():
    # Hardcoded parameters for automatic execution
    test_json = "/data/public_test/public_test.json"
    video_root = "/data/public_test/videos"
    frames_root = "/tmp/frames"
    num_extract_frames = 4
    short_side = 336
    skip_existing = True

    print("=" * 60)
    print("BẮT ĐẦU TIỀN XỬ LÝ VIDEO")
    print("=" * 60)
    print(f"Test JSON: {test_json}")
    print(f"Video Root: {video_root}")
    print(f"Frames Root: {frames_root}")
    print(f"Num Extract Frames: {num_extract_frames}")
    print(f"Short Side: {short_side}")
    print("=" * 60)

    preprocess_videos(
        test_json=test_json,
        video_root=video_root,
        frames_root=frames_root,
        num_extract_frames=num_extract_frames,
        short_side=short_side,
        skip_existing=skip_existing
    )

    print("\n" + "=" * 60)
    print("HOÀN TẤT TIỀN XỬ LÝ")
    print("=" * 60)


if __name__ == "__main__":
    main()
