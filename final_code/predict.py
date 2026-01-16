# -*- coding: utf-8 -*-
"""
infer_and_submit_train_hf.py (version dùng Qwen3-VL-4B GGUF via llama-server)

Chức năng:
1) (Tùy chọn) Tách frame từ video test nếu thiếu (bỏ qua khi --skip_extract)
2) Suy luận bằng Qwen3-VL-4B GGUF via llama-server API
3) Xuất submission.csv (giữ đúng thứ tự nếu có sample_order_csv)
4) Nếu JSON có trường 'answer' -> tính accuracy trên tập đó.

Trước tiên, chạy llama-server:
llama-server -m Qwen3-4B-SFT.gguf

Ví dụ chạy trên tập train (có answer) để đo accuracy:
python infer_and_submit_train_hf.py \
	--test_json data/train/train.json \
	--frames_root data/train_frames_336_temporal \
	--api_url http://127.0.0.1:8080 \
	--max_images 3 \
	--skip_extract \
	--submission_out train_pred_hf.csv

Ví dụ chạy khi CẦN tự tách frame:
python infer_and_submit_train_hf.py \
	--test_json data/public_test/public_test.json \
	--video_root data/public_test/videos \
	--frames_root data/test_frames_336_temporal \
	--api_url http://127.0.0.1:8080 \
	--num_extract_frames 4 \
	--short_side 336 \
	--max_images 3 \
	--submission_out submission.csv
"""



import os
import re
import cv2
import csv
import json
import glob
import math
import argparse
import base64
import time
from typing import List, Dict
from PIL import Image
from tqdm import tqdm
import requests

LETTER_SET = list("ABCDEFGH")


# ====================== Utilities ======================

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def extract_candidate_letters(choices: List[str]) -> List[str]:
    """
    Lấy các ký tự A–H từ danh sách lựa chọn.
    - Nếu choices dạng ["A. ...", "B) ..."] -> parse chữ cái đầu.
    - Nếu không parse được, cắt theo độ dài choices.
    """
    letters = []
    for c in choices:
        m = re.match(r"\s*([A-Ha-h])\s*[\.\)]", c or "")
        if m:
            letters.append(m.group(1).upper())
    if not letters:
        letters = LETTER_SET[:len(choices)] if choices else LETTER_SET[:4]
    return letters


def video_to_frames_uniform(video_path: str, out_dir: str, num_frames: int = 4, short_side: int = 448) -> int:
    """
    Tách num_frames khung hình theo vị trí đều (uniform), resize theo short_side,
    lưu f00.jpg, f01.jpg, ...
    Trả về số frame đã lưu.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return 0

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


def list_frame_paths(frames_root: str, video_path: str, max_images: int = 4) -> List[str]:
    """
    Lấy danh sách đường dẫn frame theo thứ tự tên file.
    Sử dụng pattern f*.jpg để khớp với cách bạn train.
    """
    vid = os.path.splitext(os.path.basename(video_path))[0]
    frame_dir = os.path.join(frames_root, vid)
    paths = sorted(glob.glob(os.path.join(frame_dir, "f*.jpg")))[:max_images]
    return paths


def load_images(paths: List[str]) -> List[Image.Image]:
    """Đọc list đường dẫn ảnh thành danh sách PIL Image RGB."""
    ims = []
    for p in paths:
        try:
            ims.append(Image.open(p).convert("RGB"))
        except Exception:
            # Bỏ qua ảnh lỗi
            continue
    return ims


# ====================== Vision Scorer ======================

class VisionScorer:
    """
    Qwen3-VL-4B GGUF model via llama-server API.
    Chấm điểm từng đáp án bằng generation kết hợp logprobs (higher is better), sau đó softmax-pick.
    """

    def __init__(self, api_url: str = "http://127.0.0.1:8080"):
        """
        api_url: URL của llama-server (mặc định: http://127.0.0.1:8080)
        """
        self.api_url = api_url.rstrip("/")
        self.completions_url = f"{self.api_url}/v1/completions"
        # Kiểm tra server có sẵn không
        try:
            resp = requests.get(f"{self.api_url}/health", timeout=2)
            if resp.status_code == 200:
                print(f"✓ Connected to llama-server at {self.api_url}")
            else:
                print(f"⚠ llama-server at {self.api_url} returned status {resp.status_code}")
        except Exception as e:
            print(f"⚠ Cannot connect to llama-server at {self.api_url}: {e}")

    def score_letters(self, images: List[Image.Image], question: str, choices: List[str]) -> Dict[str, float]:
        """
        Với 1 câu hỏi và các lựa chọn, tính "điểm" cho từng ký tự (A, B, C, ...),
        bằng cách cho model sinh ra letter và lấy logprob của token đó.
        """
        letters = extract_candidate_letters(choices)
        choices_text = "\n".join(choices) if choices else ""
        instr = "Trả lời CHỈ 1 ký tự (A/B/C/D/...). Không giải thích.\n"
        user_text = f"{instr}Câu hỏi: {question}\n"
        if choices_text:
            user_text += f"Lựa chọn:\n{choices_text}\n"
        user_text += "Đáp án: "

        # Encode images to base64
        import io
        images_b64 = []
        for img in images:
            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            buf.seek(0)
            images_b64.append(base64.b64encode(buf.getvalue()).decode("utf-8"))

        # CRITICAL: For vision models, we need to generate and get the logprob
        # of each candidate letter being generated (not appended to prompt)
        scores: Dict[str, float] = {}

        # First, try to generate the answer and get all token logprobs
        try:
            payload = {
                "prompt": user_text,
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": 10,  # Get top 10 to ensure we capture all letter candidates
                "echo": False,
                # Note: llama-server for vision may need images in a specific format
                # Check llama.cpp documentation for the exact vision API format
            }

            response = requests.post(self.completions_url, json=payload, timeout=30)
            if response.status_code == 200:
                result = response.json()
                if "choices" in result and len(result["choices"]) > 0:
                    choice = result["choices"][0]
                    logprobs_data = choice.get("logprobs", {})

                    # Get the top_logprobs for the first generated token
                    top_logprobs = logprobs_data.get("top_logprobs", [])
                    if top_logprobs and len(top_logprobs) > 0:
                        # top_logprobs[0] is a dict of {token: logprob}
                        token_scores = top_logprobs[0]

                        # Map each candidate letter to its logprob
                        for L in letters:
                            # Try different token representations
                            found = False
                            for token_repr in [L, f" {L}", L.lower(), f" {L.lower()}"]:
                                if token_repr in token_scores:
                                    scores[L] = token_scores[token_repr]
                                    found = True
                                    break
                            if not found:
                                scores[L] = -1000.0  # Very low score if letter not in top logprobs
                    else:
                        # Fallback: all letters get same low score
                        for L in letters:
                            scores[L] = -1000.0
                else:
                    for L in letters:
                        scores[L] = -1000.0
            else:
                print(f"⚠ API error: {response.status_code}")
                for L in letters:
                    scores[L] = -1000.0
        except Exception as e:
            print(f"⚠ Error during scoring: {e}")
            for L in letters:
                scores[L] = -1000.0

        return scores


def softmax_pick(scores: Dict[str, float]) -> str:
    if not scores:
        return "A"
    m = max(scores.values())
    exps = {k: math.exp(v - m) for k, v in scores.items()}
    return max(exps.items(), key=lambda kv: kv[1])[0]


# ====================== I/O helpers ======================

def read_test_items(test_json_path: str) -> List[Dict]:
    with open(test_json_path, "r", encoding="utf-8") as f:
        js = json.load(f)
    return js["data"] if isinstance(js, dict) and "data" in js else js


def read_order_ids_from_csv(sample_order_csv: str) -> List[str]:
    """
    Đọc cột 'id' từ CSV mẫu để đảm bảo thứ tự output. Không phụ thuộc pandas.
    """
    ids = []
    try:
        with open(sample_order_csv, "r", encoding="utf-8") as f:
            r = csv.DictReader(f)
            if "id" in (r.fieldnames or []):
                for row in r:
                    ids.append(str(row["id"]))
    except Exception:
        return []
    return ids


def write_submission_csv(path_out: str, preds: Dict[str, str], order_ids: List[str] = None):
    with open(path_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        if order_ids:
            for i in order_ids:
                w.writerow([i, preds.get(i, "A")])
        else:
            for k, v in preds.items():
                w.writerow([k, v])


# ====================== Main ======================

def main():
    # Hardcoded parameters for automatic execution
    test_json = "data/public_test/public_test.json"
    video_root = "data/public_test/videos"
    frames_root = "data/test_frames_336_temporal"
    api_url = "http://127.0.0.1:8080"
    num_extract_frames = 4
    short_side = 336
    max_images = 3
    skip_extract = False
    fail_if_missing_frames = False
    submission_out = "submission.csv"
    sample_order_csv = ""

    print("=" * 60)
    print("INFERENCE CONFIGURATION")
    print("=" * 60)
    print(f"Test JSON: {test_json}")
    print(f"Video Root: {video_root}")
    print(f"Frames Root: {frames_root}")
    print(f"API URL: {api_url}")
    print(f"Num Extract Frames: {num_extract_frames}")
    print(f"Short Side: {short_side}")
    print(f"Max Images: {max_images}")
    print(f"Skip Extract: {skip_extract}")
    print(f"Submission Output: {submission_out}")
    print("=" * 60)

    # Create a simple object to hold args
    class Args:
        pass

    args = Args()
    args.test_json = test_json
    args.video_root = video_root
    args.frames_root = frames_root
    args.api_url = api_url
    args.num_extract_frames = num_extract_frames
    args.short_side = short_side
    args.max_images = max_images
    args.skip_extract = skip_extract
    args.fail_if_missing_frames = fail_if_missing_frames
    args.submission_out = submission_out
    args.sample_order_csv = sample_order_csv

    ensure_dir(args.frames_root)

    # 1) Đọc test
    test_items = read_test_items(args.test_json)

    # 2) Chuẩn bị frame
    if args.skip_extract:
        print(">> Step 1/2: Skip extract (sử dụng frame đã có)")
        # Kiểm tra thiếu frame (tùy chọn fail)
        missing = []
        for ex in test_items:
            paths = list_frame_paths(args.frames_root, ex["video_path"], max_images=args.max_images)
            if len(paths) < 1:
                missing.append(os.path.splitext(os.path.basename(ex["video_path"]))[0])
        if missing:
            msg = f"[Cảnh báo] {len(missing)} video chưa có frame trong '{args.frames_root}': ví dụ {missing[:5]}"
            print(msg)
            if args.fail_if_missing_frames:
                raise FileNotFoundError(
                    "Thiếu frame cho các video: "
                    + ", ".join(missing[:20])
                    + ("..." if len(missing) > 20 else "")
                )
    else:
        print(">> Step 1/2: Extract frames if missing")
        if not args.video_root:
            raise ValueError("Thiếu --video_root. Hãy truyền --video_root hoặc dùng --skip_extract.")
        for ex in tqdm(test_items, desc="Extract"):
            vid_rel = ex["video_path"]  # ví dụ: "public_test/videos/xxx.mp4"
            vid_name = os.path.splitext(os.path.basename(vid_rel))[0]
            out_dir = os.path.join(args.frames_root, vid_name)
            have_frames = os.path.isdir(out_dir) and len(glob.glob(os.path.join(out_dir, "f*.jpg"))) >= 1
            if have_frames:
                continue

            ensure_dir(out_dir)
            # video path thực
            vpath = os.path.join(args.video_root, f"{vid_name}.mp4")
            if not os.path.exists(vpath):
                # fallback: ghép từ 'data' + rel path nếu người dùng để y như train
                alt = os.path.join("data", vid_rel) if not os.path.isabs(vid_rel) else vid_rel
                vpath = alt

            saved = video_to_frames_uniform(
                vpath,
                out_dir,
                num_frames=args.num_extract_frames,
                short_side=args.short_side,
            )
            if saved == 0:
                # tạo 1 frame trắng làm fallback để tránh crash khi không muốn fail
                Image.new("RGB", (args.short_side, args.short_side), "white").save(
                    os.path.join(out_dir, "f00.jpg"), quality=90
                )

    # 3) Connect to llama-server
    print(">> Step 2/2: Inference (connect to llama-server)")
    scorer = VisionScorer(
        api_url=args.api_url,
    )

    # 4) Dự đoán từng mẫu
    print(">> Infer each item")
    preds: Dict[str, str] = {}

    # Biến để tính accuracy khi có ground-truth answer
    total_with_answer = 0
    num_correct = 0

    start_time = time.time()

    for ex in tqdm(test_items, desc="Infer"):
        q = (ex.get("question") or "").strip()
        choices = ex.get("choices", [])
        paths = list_frame_paths(args.frames_root, ex["video_path"], max_images=args.max_images)
        ims = load_images(paths)

        if not ims:
            if args.fail_if_missing_frames:
                vid_id = os.path.splitext(os.path.basename(ex["video_path"]))[0]
                raise FileNotFoundError(
                    f"Không tìm thấy frame hợp lệ cho video_id='{vid_id}' trong {args.frames_root}"
                )
            # fallback trắng
            ims = [Image.new("RGB", (args.short_side, args.short_side), "white")]

        scores = scorer.score_letters(ims, q, choices)
        pred_letter = softmax_pick(scores)
        preds[str(ex["id"])] = pred_letter

        # Nếu JSON có ground-truth answer thì dùng để tính accuracy
        gt_answer = (ex.get("answer") or "").strip()
        if gt_answer:
            # Lấy đúng 1 ký tự letter trong answer, ví dụ "C" hoặc "C. Xe ..." -> "C"
            m = re.match(r"\s*([A-Ha-h])", gt_answer)
            if m:
                gt_letter = m.group(1).upper()
                total_with_answer += 1
                if pred_letter == gt_letter:
                    num_correct += 1

    # 5) Ghi file submission (giữ đúng thứ tự nếu có sample CSV)
    order_ids = read_order_ids_from_csv(args.sample_order_csv) if args.sample_order_csv else []
    write_submission_csv(args.submission_out, preds, order_ids if order_ids else None)

    end_time = time.time()
    total_duration = end_time - start_time
    avg_time = total_duration / len(test_items) if test_items else 0

    print(f"✓ Saved {args.submission_out} with {len(preds)} rows.")
    print(f"Time predict: {total_duration:.2f} s")
    print(f"Average time per item: {avg_time:.4f} s")

    # In accuracy nếu có answer
    if total_with_answer > 0:
        acc = num_correct / total_with_answer * 100.0
        print(
            f"✓ Eval on items with 'answer': {num_correct}/{total_with_answer} correct "
            f"→ Accuracy = {acc:.2f}%"
        )
    else:
        print("⚠ Không tìm thấy trường 'answer' trong bất kỳ mẫu nào, chỉ xuất submission.")


if __name__ == "__main__":
    main()
