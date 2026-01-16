# -*- coding: utf-8 -*-
"""
Qwen3-VL LoRA finetune on multi-frame VQA (2-stage training in one run)
- Stage 1: train LoRA cho language (và phần không phải vision)
- Stage 2: train LoRA cho vision (domain adaptation VN traffic)
- Input data: Zalo traffic VQA, JSON + extracted frames

Run (example):
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train_qwen3vl_2stage.py \
	--dataset_json data/train/train.json \
	--frames_root data/train_frames_336_temporal \
	--output_dir outputs/qwen3vl4b_2stage \
	--epochs_stage1 3 --epochs_stage2 1 \
	--bsz 1 --grad_acc 16 \
	--max_images 3 --short_side 336 --num_workers 2 \
	--frame_picker random \
	--evaluation_strategy epoch

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/kle-home-lab/miniconda3/envs/gpu_rerank/bin/python training.py \
	--dataset_json traffic_buddy_train+public_test/train/train.json \
	--frames_root data/train_frames_336_temporal \
	--output_dir outputs/qwen3vl4b_2stage \
	--epochs_stage1 3 \
	--epochs_stage2 1 \
	--bsz 1 \
	--grad_acc 16 \
	--max_images 3 \
	--short_side 336 \
	--num_workers 2 \
	--frame_picker random \
	--evaluation_strategy epoch
"""

# --- Import order matters: import unsloth BEFORE transformers/peft ---
from unsloth import FastVisionModel, unsloth_train  # noqa: E402

import os, json, glob, random
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np
import torch
from torch.utils.data import Dataset

from PIL import Image

from transformers import (
    Trainer, TrainingArguments, set_seed,
)
from peft import LoraConfig, get_peft_model

# ------------------------- Config constants -------------------------
LETTER_SET = list("ABCDEFGH")
# Đổi sang Qwen3-VL
DEFAULT_MODEL = "unsloth/Qwen3-VL-4B-Instruct"  # hoặc 8B nếu GPU khỏe

# ------------------------- Utils -------------------------
def extract_letter(ans: str) -> str:
    s = (ans or "").strip()
    if s and s[0] in LETTER_SET:
        return s[0]
    if s in LETTER_SET:
        return s
    return s[:1] if s else "A"


def resize_short_side(im: Image.Image, short_side: int = 448) -> Image.Image:
    if short_side <= 0:
        return im
    w, h = im.size
    if min(w, h) == short_side:
        return im
    if w < h:
        nw, nh = short_side, int(h * (short_side / w))
    else:
        nh, nw = short_side, int(w * (short_side / h))
    return im.resize((nw, nh), Image.BICUBIC)


def pick_first_k(paths: List[str], k: int) -> List[str]:
    return paths[:k]


def pick_uniform(paths: List[str], k: int) -> List[str]:
    if len(paths) <= k:
        return paths
    idxs = [round(i * (len(paths) - 1) / (k - 1)) for i in range(k)]
    return [paths[i] for i in idxs]


def pick_random(paths: List[str], k: int, rng: random.Random) -> List[str]:
    if len(paths) <= k:
        return paths
    return rng.sample(paths, k)


def is_lora_param(name: str) -> bool:
    # Tên LoRA thường chứa "lora_" hoặc "lora_A"/"lora_B"
    return ("lora_" in name) or ("lora_A" in name) or ("lora_B" in name)


def is_vision_name(name: str) -> bool:
    # Điều chỉnh cho đúng với Qwen3-VL nếu cần (in thử một lần để confirm)
    return any(k in name for k in ["vision", "visual", "vision_tower", "vision_model"])


# ------------------------- Dataset -------------------------
class FramesVQADataset(Dataset):
    def __init__(
        self,
        json_path: str,
        frames_root: str,
        processor,
        max_images: int = 4,
        short_side: int = 448,
        indices: List[int] | None = None,
        frame_picker: str = "uniform",
        seed: int = 42,
        mode: str = "train",  # "train" or "eval"
    ):
        with open(json_path, "r", encoding="utf-8") as f:
            js = json.load(f)
        all_items = js["data"]

        self.items = [all_items[i] for i in indices] if indices else all_items
        self.frames_root = frames_root
        self.processor = processor
        self.max_images = max_images
        self.short_side = short_side
        self.frame_picker = frame_picker
        self.rng = random.Random(seed)
        self.mode = mode

    def __len__(self):
        return len(self.items)

    def _load_images(self, video_path: str):
        vid_base = os.path.splitext(os.path.basename(video_path))[0]
        folder = os.path.join(self.frames_root, vid_base)
        paths_all = sorted(glob.glob(os.path.join(folder, "f*.jpg")))
        # choose subset
        if self.max_images <= 0:
            chosen = []
        else:
            # Train có thể dùng random, eval luôn dùng uniform
            if self.mode == "eval":
                chosen = pick_uniform(paths_all, self.max_images)
            else:
                if self.frame_picker == "uniform":
                    chosen = pick_uniform(paths_all, self.max_images)
                elif self.frame_picker == "random":
                    chosen = pick_random(paths_all, self.max_images, self.rng)
                else:  # "first_k"
                    chosen = pick_first_k(paths_all, self.max_images)

        imgs = []
        for p in chosen:
            try:
                im = Image.open(p).convert("RGB")
                im = resize_short_side(im, self.short_side)
                imgs.append(im)
            except Exception:
                continue

        if not imgs:
            imgs = [Image.new("RGB", (self.short_side, self.short_side), "white")]
        return imgs

    def __getitem__(self, idx):
        ex = self.items[idx]
        images = self._load_images(ex["video_path"])  # List[PIL.Image]

        q = (ex["question"] or "").strip()
        choices = "\n".join(ex.get("choices", []))

        instruction = (
            "Bạn là trợ lý hiểu luật giao thông Việt Nam.\n"
            "Nhiệm vụ: CHỈ trả lời 1 ký tự (A/B/C/D/...). Không giải thích.\n"
            "Đáp án đúng là 1 trong các lựa chọn bên dưới.\n"
        )

        user_text = (
            f"{instruction}"
            f"Câu hỏi: {q}\n"
            f"Các lựa chọn:\n{choices}\n"
            "Hãy trả lời đúng dạng: 'Đáp án: X'\n"
            "Đáp án: "
        )

        messages = [
            {
                "role": "user",
                "content": [
                    *({"type": "image", "image": img} for img in images),
                    {"type": "text", "text": user_text},
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        label_letter = extract_letter(ex.get("answer", "A"))
        return {"prompt": prompt, "images": images, "label_text": label_letter}


# ------------------------- Collator -------------------------
@dataclass
class Collator:
    processor: Any
    max_length: int = 1024

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts = [f["prompt"] for f in features]
        img_batch = [f["images"] for f in features]  # List[List[Image]]
        labels_txt = [f["label_text"] for f in features]

        # Append labels to the text so target tokens are at the end
        full_texts = [t + l for t, l in zip(texts, labels_txt)]
        batch = self.processor(
            text=full_texts,
            images=img_batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )

        # build label mask to ignore prompt tokens
        prompt_only = self.processor.tokenizer(
            texts,
            padding=True,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
        )
        labels = batch["input_ids"].clone()

        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.processor.tokenizer.eos_token_id
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

        for i in range(labels.size(0)):
            plen = (prompt_only["input_ids"][i] != pad_id).sum().item()
            labels[i, :plen] = -100
        batch["labels"] = labels
        return batch


# ------------------------- Model builder -------------------------
def build_model_and_processor(model_name: str = DEFAULT_MODEL, lora_r: int = 32):
    # Load 4-bit VLM in training mode via Unsloth
    model, processor = FastVisionModel.from_pretrained(
        model_name=model_name,
        load_in_4bit=True,
        load_in_8bit=False,
        load_in_16bit=False,
        device_map="auto",
        use_gradient_checkpointing="unsloth",
        max_lora_rank=lora_r,
        trust_remote_code=True,
        fast_inference=False,
    )

    # Add LoRA (attention + MLP proj) cho cả language + vision
    lora = LoraConfig(
        r=lora_r,
        lora_alpha=2 * lora_r,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.config.use_cache = False  # must disable for training

    return model, processor


# ------------------------- Stage freeze helpers -------------------------
def freeze_for_stage1(model):
    """
    Stage 1: chỉ train LoRA cho phần language
    - Base weights: luôn frozen
    - LoRA vision: OFF
    - LoRA language: ON
    """
    for name, param in model.named_parameters():
        if not is_lora_param(name):
            # base weight: luôn frozen
            param.requires_grad = False
        else:
            if is_vision_name(name):
                param.requires_grad = False   # LoRA vision OFF
            else:
                param.requires_grad = True    # LoRA language ON


def freeze_for_stage2(model):
    """
    Stage 2: chỉ train LoRA vision
    - Base weights: frozen
    - LoRA vision: ON
    - LoRA language: OFF
    """
    for name, param in model.named_parameters():
        if not is_lora_param(name):
            param.requires_grad = False
        else:
            if is_vision_name(name):
                param.requires_grad = True    # LoRA vision ON
            else:
                param.requires_grad = False   # LoRA language OFF


# ------------------------- Main -------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_json", type=str, required=True)
    parser.add_argument("--frames_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/qwen3vl4b_2stage")

    # Hai stage riêng
    parser.add_argument("--epochs_stage1", type=int, default=3)
    parser.add_argument("--epochs_stage2", type=int, default=1)
    parser.add_argument("--lr_stage1", type=float, default=2e-4)
    parser.add_argument("--lr_stage2", type=float, default=1e-4)

    parser.add_argument("--bsz", type=int, default=1)
    parser.add_argument("--grad_acc", type=int, default=16)

    parser.add_argument("--max_images", type=int, default=3)
    parser.add_argument("--short_side", type=int, default=336)
    parser.add_argument("--num_workers", type=int, default=2)

    # Eval knobs
    parser.add_argument("--frame_picker", type=str, default="uniform",
                        choices=["uniform", "random", "first_k"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=1024)

    parser.add_argument("--eval_max_images", type=int, default=None)
    parser.add_argument("--eval_short_side", type=int, default=None)

    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--save_steps", type=int, default=400)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--evaluation_strategy", type=str, default="epoch",
                        choices=["no", "steps", "epoch"])

    args = parser.parse_args()

    # Reproducibility
    set_seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # 1) Build model + processor
    model, processor = build_model_and_processor(args.model_name, args.lora_r)

    # 2) Load dataset & split theo video_path để tránh leakage
    with open(args.dataset_json, "r", encoding="utf-8") as f:
        data = json.load(f)["data"]

    from collections import defaultdict
    vid2idx = defaultdict(list)
    for i, ex in enumerate(data):
        vid2idx[ex["video_path"]].append(i)

    all_vids = list(vid2idx.keys())
    random.Random(args.seed).shuffle(all_vids)
    cut_vid = int(len(all_vids) * 0.95)
    train_vids = set(all_vids[:cut_vid])
    val_vids = set(all_vids[cut_vid:])

    train_idx = [i for v in train_vids for i in vid2idx[v]]
    val_idx = [i for v in val_vids for i in vid2idx[v]]

    train_ds = FramesVQADataset(
        args.dataset_json,
        args.frames_root,
        processor,
        max_images=args.max_images,
        short_side=args.short_side,
        indices=train_idx,
        frame_picker=args.frame_picker,
        seed=args.seed,
        mode="train",
    )
    val_ds = FramesVQADataset(
        args.dataset_json,
        args.frames_root,
        processor,
        max_images=(args.eval_max_images or args.max_images),
        short_side=(args.eval_short_side or args.short_side),
        indices=val_idx,
        frame_picker="uniform",
        seed=args.seed,
        mode="eval",
    )

    collate = Collator(processor, max_length=args.max_length)

    # ---- compute_metrics accuracy A/B/C/D ----
    def compute_metrics_fn(eval_pred):
        preds, labels = eval_pred
        if isinstance(preds, (tuple, list)):
            preds = preds[0]
        logits = np.asarray(preds)
        label_ids = np.asarray(labels)
        accs = []
        for i in range(label_ids.shape[0]):
            mask = label_ids[i] != -100
            if not mask.any():
                continue
            last_idx = np.where(mask)[0][-1]
            pred_id = logits[i, last_idx].argmax(-1)
            true_id = label_ids[i, last_idx]
            accs.append(float(pred_id == true_id))
        acc = float(np.mean(accs)) if accs else 0.0
        return {"accuracy": acc}

    # ================== JOINT TRAINING (language + vision LoRA) ==================
    print("\n========== JOINT: Train language + vision LoRA cùng lúc ==========\n")

    # 1) Freeze toàn bộ base weights, chỉ train tất cả tham số LoRA
    for name, param in model.named_parameters():
        if not is_lora_param(name):
            param.requires_grad = False      # base frozen
        else:
            param.requires_grad = True       # tất cả LoRA train

    # 2) Tổng số epoch = epochs_stage1 + epochs_stage2
    total_epochs = args.epochs_stage1 + args.epochs_stage2

    targs = TrainingArguments(
        output_dir=os.path.join(args.output_dir, "joint"),
        per_device_train_batch_size=args.bsz,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_acc,
        learning_rate=args.lr_stage1,          # dùng lr_stage1 làm lr chung
        num_train_epochs=total_epochs,
        warmup_ratio=0.03,
        logging_steps=args.logging_steps,

        eval_strategy=args.evaluation_strategy,   # "epoch" / "steps" / "no"
        save_strategy=args.evaluation_strategy,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,

        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        bf16=False,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=True,
        eval_accumulation_steps=1,
        max_grad_norm=1.0,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        data_collator=collate,
        train_dataset=train_ds,
        eval_dataset=val_ds if args.evaluation_strategy != "no" else None,
        compute_metrics=compute_metrics_fn if args.evaluation_strategy != "no" else None,
    )

    trainer_stats = unsloth_train(trainer)
    print(trainer_stats)

    # ------------- Save final LoRA adapter + processor -------------
    adapter_dir = os.path.join(args.output_dir, "lora_adapter_joint")
    os.makedirs(adapter_dir, exist_ok=True)
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(args.output_dir)
    print("\n✅ Saved JOINT LoRA to:", adapter_dir)


if __name__ == "__main__":
    main()


#     collate = Collator(processor, max_length=args.max_length)

#     # ---- compute_metrics accuracy A/B/C/D ----
#     def compute_metrics_fn(eval_pred):
#         preds, labels = eval_pred
#         if isinstance(preds, (tuple, list)):
#             preds = preds[0]
#         logits = np.asarray(preds)
#         label_ids = np.asarray(labels)
#         accs = []
#         for i in range(label_ids.shape[0]):
#             mask = label_ids[i] != -100
#             if not mask.any():
#                 continue
#             last_idx = np.where(mask)[0][-1]
#             pred_id = logits[i, last_idx].argmax(-1)
#             true_id = label_ids[i, last_idx]
#             accs.append(float(pred_id == true_id))
#         acc = float(np.mean(accs)) if accs else 0.0
#         return {"accuracy": acc}

#     # ----------------- STAGE 1 -----------------
#     print("\n========== STAGE 1: Train language (freeze vision LoRA) ==========\n")
#     freeze_for_stage1(model)

#     targs_stage1 = TrainingArguments(
#         output_dir=os.path.join(args.output_dir, "stage1"),
#         per_device_train_batch_size=args.bsz,
#         per_device_eval_batch_size=1,
#         gradient_accumulation_steps=args.grad_acc,
#         learning_rate=args.lr_stage1,
#         num_train_epochs=args.epochs_stage1,
#         warmup_ratio=0.03,
#         logging_steps=args.logging_steps,

#         # dùng đúng strategy bạn chọn từ CLI
#         eval_strategy=args.evaluation_strategy,   # "epoch" / "steps" / "no"
#         save_strategy=args.evaluation_strategy,

#         # chỉ dùng khi strategy == "steps", nhưng để int luôn cũng không sao
#         eval_steps=args.eval_steps,
#         save_steps=args.save_steps,

#         save_total_limit=2,
#         load_best_model_at_end=True,
#         metric_for_best_model="eval_loss",
#         greater_is_better=False,
#         fp16=True,
#         bf16=False,
#         dataloader_num_workers=args.num_workers,
#         dataloader_pin_memory=True,
#         report_to="none",
#         remove_unused_columns=False,
#         gradient_checkpointing=True,
#         eval_accumulation_steps=1,
#         max_grad_norm=1.0,
#     )


#     trainer_stage1 = Trainer(
#         model=model,
#         args=targs_stage1,
#         data_collator=collate,
#         train_dataset=train_ds,
#         eval_dataset=val_ds if args.evaluation_strategy != "no" else None,
#         compute_metrics=compute_metrics_fn if args.evaluation_strategy != "no" else None,
#     )

#     trainer_stage1.train()

#     # ----------------- STAGE 2 -----------------
#     print("\n========== STAGE 2: Train vision (freeze language LoRA) ==========\n")
#     freeze_for_stage2(model)

#     targs_stage2 = TrainingArguments(
#         output_dir=os.path.join(args.output_dir, "stage2"),
#         per_device_train_batch_size=args.bsz,
#         per_device_eval_batch_size=1,
#         gradient_accumulation_steps=args.grad_acc,
#         learning_rate=args.lr_stage2,
#         num_train_epochs=args.epochs_stage2,
#         warmup_ratio=0.05,
#         logging_steps=args.logging_steps,

#         eval_strategy=args.evaluation_strategy,
#         save_strategy=args.evaluation_strategy,
#         eval_steps=args.eval_steps,
#         save_steps=args.save_steps,

#         save_total_limit=2,
#         load_best_model_at_end=True,
#         metric_for_best_model="eval_loss",
#         greater_is_better=False,
#         fp16=True,
#         bf16=False,
#         dataloader_num_workers=args.num_workers,
#         dataloader_pin_memory=True,
#         report_to="none",
#         remove_unused_columns=False,
#         gradient_checkpointing=True,
#         eval_accumulation_steps=1,
#         max_grad_norm=1.0,
#     )


#     trainer_stage2 = Trainer(
#         model=model,
#         args=targs_stage2,
#         data_collator=collate,
#         train_dataset=train_ds,
#         eval_dataset=val_ds if args.evaluation_strategy != "no" else None,
#         compute_metrics=compute_metrics_fn if args.evaluation_strategy != "no" else None,
#     )

#     trainer_stage2.train()

#     # ------------- Save final LoRA adapter + processor -------------
#     adapter_dir = os.path.join(args.output_dir, "lora_adapter_final")
#     os.makedirs(adapter_dir, exist_ok=True)
#     model.save_pretrained(adapter_dir)
#     processor.save_pretrained(args.output_dir)
#     print("\n✅ Saved final LoRA to:", adapter_dir)


# if __name__ == "__main__":
#     main()
