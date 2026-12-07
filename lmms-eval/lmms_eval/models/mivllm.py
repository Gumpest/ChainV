# Copyright 2025 Xiaomi Corporation.


from typing import List, Optional, Tuple, Literal

import numpy as np
import os
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image, ImageDraw
from tqdm import tqdm

from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

import torch
from transformers import AutoProcessor
from torch.utils.data import Dataset, DataLoader
from itertools import chain
import random
import torch.nn.functional as F
import json
from shapely.geometry import Point, Polygon, LineString, box

from lmms_eval.models.model_utils.qwen.vision_process import process_vision_info

try:
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models.utils import init_vllm_registered_model, maybe_prefix
    import warnings
    warnings.filterwarnings("ignore", message=".*The following intended overrides are not keyword-only args.*")

    from vllm.entrypoints.chat_utils import resolve_chat_template_content_format
    from vllm.inputs.data import TextPrompt, TokensPrompt
except ImportError:
    vllm = None


def json_load(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
        dt_polys = data["dt_polys"]

        for poly in dt_polys:
            # 提取坐标点并计算边界矩形
            points = [(p[0], p[1]) for p in poly]
            if len(points) < 2:
                return [(20, 20), (40, 40)]
            # 计算最小外接矩形
            min_x = min(p[0] for p in points)
            min_y = min(p[1] for p in points)
            max_x = max(p[0] for p in points)
            max_y = max(p[1] for p in points)

            return [(min_x, min_y), (max_x, max_y)]
        
    return [(20, 20), (40, 40)]

def choose_template(location, idx, consistency_level="high"):

    dict_atom = {
        0: f'Hold on, the {consistency_level} quality highlight patch location in the second image is <box>{location}</box>',
        1: f'Hold on, the {consistency_level} quality highlight patch location in the second image is <triangle>{location}</triangle>',
        2: f'Hold on, the {consistency_level} quality highlight patch location in the second image is <line>{location}</line>', 
    }

    return dict_atom[idx]


def get_patch_bbox(indices, image_size, patch_size):
    """
    Args:
        indices: torch.Tensor, patch
        image_size: (H_img, W_img), 
        patch_size: (int)

    Returns:
        top_left, bottom_right
    """
    if isinstance(indices, torch.Tensor):
        indices = indices.tolist()
    
    H_img, W_img = image_size
    
    assert H_img % patch_size == 0 and W_img % patch_size == 0, "image size must be divisible by patch size"
    H = H_img // patch_size
    W = W_img // patch_size
    
    coords = [(idx // W, idx % W) for idx in indices]
    rows = [r for r, c in coords]
    cols = [c for r, c in coords]
    
    top_left = (min(rows) * patch_size, min(cols) * patch_size)
    bottom_right = ((max(rows) + 1) * patch_size - 1,
                    (max(cols) + 1) * patch_size - 1)
    
    return [top_left, bottom_right]


def get_patch_line(indices, image_size, patch_size):
    """
    Args:
        indices: torch.Tensor or list, patch indices
        image_size: (H_img, W_img)
        patch_size: int

    Returns:
        line: [(x1, y1), (x2, y2)]
    """
    if isinstance(indices, torch.Tensor):
        indices = indices.tolist()
    
    H_img, W_img = image_size
    H = H_img // patch_size
    W = W_img // patch_size
    
    # turn patch indices to patch center coordinates
    coords = [(r*patch_size + patch_size//2, c*patch_size + patch_size//2) 
              for idx in indices
              for r, c in [(idx // W, idx % W)]]
    
    pts = np.array(coords)
    if len(pts) == 1:
        return [tuple(pts[0]), tuple(pts[0])]
    elif len(pts) == 2:
        return [tuple(pts[0]), tuple(pts[1])]
    
    # PCA to get the main direction
    mean = pts.mean(axis=0)
    cov = np.cov(pts.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    dir_vec = eigvecs[:, np.argmax(eigvals)]
    
    # project points to the main direction
    proj = (pts - mean) @ dir_vec
    min_idx, max_idx = proj.argmin(), proj.argmax()
    return [tuple(pts[min_idx]), tuple(pts[max_idx])]


def get_patch_triangle(indices, image_size, patch_size):
    """
    Args:
        indices: torch.Tensor or list, patch indices
        image_size: (H_img, W_img)
        patch_size: int

    Returns:
        triangle: [(x1, y1), (x2, y2), (x3, y3)]
    """
    if isinstance(indices, torch.Tensor):
        indices = indices.tolist()
    
    H_img, W_img = image_size
    H = H_img // patch_size
    W = W_img // patch_size
    
    # turn patch indices to patch center coordinates
    coords = [(r*patch_size + patch_size//2, c*patch_size + patch_size//2) 
              for idx in indices
              for r, c in [(idx // W, idx % W)]]
    
    # if less than 3 points, repeat the last point
    while len(coords) < 3:
        coords.append(coords[-1])
    
    return coords[:3]


def infer_token_grid(N, H_img, W_img):
    """根据 attention 长度和图像大小推断 token 网格尺寸 (Hp, Wp)"""
    import math
    ratio_img = H_img / W_img
    best_pair = None
    min_diff = float("inf")
    for h in range(1, int(math.sqrt(N)) + 1):
        if N % h == 0:
            w = N // h
            diff = abs((h / w) - ratio_img)
            if diff < min_diff:
                min_diff = diff
                best_pair = (h, w)
    return best_pair  # Hp, Wp

def compute_region_attention_from_1d(attn_1d, image_size, region_coords, region_type="box", bandwidth_in_patches=0.5):
    """
    基于 1D attention vector 计算指定区域（box / line / triangle）的平均强度
    
    Args:
        attn_1d: torch.Tensor, shape (N,)
        image_size: tuple (H_img, W_img)
        region_coords: list of (y, x) 像素坐标
            - box: [(top,left),(bottom,right)]
            - line: [(y1,x1),(y2,x2)]
            - triangle: [(y1,x1),(y2,x2),(y3,x3)]
        region_type: str, 'box' / 'line' / 'triangle'
        bandwidth_in_patches: float, line厚度（单位 patch）
    Returns:
        float: 区域平均 attention
    """
    N = attn_1d.shape[0]
    H_img, W_img = image_size
    Hp, Wp = infer_token_grid(N, H_img, W_img)

    # reshape 1D attention 为 2D 网格
    attn_map = attn_1d.reshape(Hp, Wp)
    attn_np = attn_map.cpu().to(torch.float32).numpy().ravel()

    # 像素坐标 -> patch 网格坐标
    coords_patch = [(y / (H_img / Hp), x / (W_img / Wp)) for y, x in region_coords]
    coords_patch_cr = [(c, r) for r, c in coords_patch]  # shapely expects (x,y)

    # 生成 patch 网格中心坐标
    yy = np.arange(Hp) + 0.5
    xx = np.arange(Wp) + 0.5
    grid_y, grid_x = np.meshgrid(yy, xx, indexing="ij")
    pts = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)  # (N,2)

    mask = None
    if region_type == "box":
        assert len(coords_patch) == 2, "Box requires exactly 2 coordinates"
        (r1, c1), (r2, c2) = coords_patch
        y_min, y_max = sorted([r1, r2])
        x_min, x_max = sorted([c1, c2])
        mask = (grid_y >= y_min) & (grid_y <= y_max) & (grid_x >= x_min) & (grid_x <= x_max)
        mask = mask.ravel()

    elif region_type == "triangle":
        assert len(coords_patch) == 3, "Triangle requires exactly 3 coordinates"
        poly = Polygon(coords_patch_cr)
        mask = np.array([poly.contains(Point(tuple(p))) for p in pts])

    elif region_type == "line":
        assert len(coords_patch) == 2, "Line requires exactly 2 coordinates"
        line = LineString(coords_patch_cr)
        dists = np.array([line.distance(Point(tuple(p))) for p in pts])
        mask = dists <= bandwidth_in_patches

    else:
        raise ValueError(f"Unknown region_type: {region_type}")

    if mask.sum() == 0:
        return 0.0
    return float(attn_np[mask].mean())


def compute_region_query_consistency(
    attn_map, coords_pixel, patch_size, region_type="box", bandwidth_in_patches=0.5
):
    """
    计算指定区域 (box / line / triangle) 内多 query 注意力一致性 (Pearson-based)
    
    Args:
        attn_map: torch.Tensor [Q, N]
            Q = query token 数
            N = patch 数 (flattened)
        coords_pixel: list[(y, x)] in pixel coordinates
        patch_size: int, patch size in pixels
        region_type: str, {"box", "line", "triangle"}
        bandwidth_in_patches: float, line 的厚度（以 patch 为单位）
    
    Returns:
        float: 平均 Pearson 一致性（越高越一致，范围[-1, 1]）
    """
    # ---- 转换为 numpy ----
    attn_np = attn_map.detach().cpu().to(torch.float32).numpy()
    Q, N = attn_np.shape
    
    # ---- 自动推断 patch 网格 ----
    Hp = int(np.sqrt(N))
    Wp = N // Hp

    # ---- 像素坐标 -> patch 坐标 ----
    coords_patch = [(y / patch_size, x / patch_size) for (y, x) in coords_pixel]
    coords_patch_cr = [(c, r) for (r, c) in coords_patch]  # shapely expects (x, y)

    # ---- 生成 patch 网格 ----
    yy = np.arange(Hp) + 0.5
    xx = np.arange(Wp) + 0.5
    grid_y, grid_x = np.meshgrid(yy, xx, indexing="ij")
    pts = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)  # (N, 2)
    
    # ---- 构造 mask ----
    if region_type == "box":
        (r1, c1), (r2, c2) = coords_patch
        y_min, y_max = sorted([r1, r2])
        x_min, x_max = sorted([c1, c2])
        mask = (grid_y >= y_min) & (grid_y <= y_max) & (grid_x >= x_min) & (grid_x <= x_max)
        mask = mask.ravel()

    elif region_type == "triangle":
        poly = Polygon(coords_patch_cr)
        mask = np.array([poly.contains(Point(tuple(p))) for p in pts])

    elif region_type == "line":
        line = LineString(coords_patch_cr)
        dists = np.array([line.distance(Point(tuple(p))) for p in pts])
        mask = (dists < bandwidth_in_patches)

    else:
        raise ValueError(f"Unknown region_type: {region_type}")

    idx = np.where(mask)[0]
    if len(idx) < 2 or Q < 2:
        return 0.0  # 区域太小或 query 太少

    # ---- 提取区域 attention 并归一化 ----
    attn_region = attn_np[:, idx]
    eps = 1e-12
    attn_norm = attn_region / (attn_region.sum(axis=1, keepdims=True) + eps)

    # ---- 计算 query 间 Pearson 一致性 ----
    corrs = []
    for i in range(Q):
        for j in range(i + 1, Q):
            a, b = attn_norm[i], attn_norm[j]
            a_mean, b_mean = a.mean(), b.mean()
            num = ((a - a_mean) * (b - b_mean)).sum()
            den = np.sqrt(((a - a_mean)**2).sum() * ((b - b_mean)**2).sum()) + eps
            corrs.append(num / den)

    return float(np.mean(corrs))


def get_consistency_level(consistencies, current_id):
    """
    consistencies: list or array [box_consistency, triangle_consistency, line_consistency]
    current_id: int, 0=box,1=triangle,2=line
    返回当前id对应的等级 high/medium/low
    """
    # 从大到小排序索引
    sorted_indices = np.argsort(consistencies)[::-1]
    rank_map = {sorted_indices[0]: "high",
                sorted_indices[1]: "medium",
                sorted_indices[2]: "low"}
    return rank_map[current_id]


def draw_bbox(img_path, out_path, bbox, color="red", width=5):

    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle(bbox, outline=color, width=width)
    img.save(out_path)
    print(f"Save to {out_path}")


def transform_video(video):
    # transform TCHW torch tensor ([0,255]) to THWC numpy uint8 array
    video = video.cpu().numpy()
    video = video.transpose(0, 2, 3, 1)
    video = video.astype(np.uint8)
    return video


class ChainV:
    def __init__(self, tokenizer, max_token_per_call=0, threshold=0):
        self.newline_ids = tokenizer(["\n\n", ",\n\n", ".\n\n", "]\n\n",
                                    ")\n\n", "],\n\n", "].\n\n", "].\n\n",
                                    ").\n\n", ".)\n\n"], add_special_tokens=False).input_ids
        self.newline_ids = list(chain.from_iterable(self.newline_ids))

        self.wait_id = tokenizer.encode("Hold on", add_special_tokens=False)[0]
        # self.wait_id = tokenizer.encode("Wait", add_special_tokens=False)[0]
        self.think_id = tokenizer.encode("</think>", add_special_tokens=False)[0]

        self.stop_ids = tokenizer(["</think>", "\n</think>", ".</think>"], add_special_tokens=False).input_ids
        self.stop_ids = list(chain.from_iterable(self.stop_ids))

        self.max_token_per_call = max_token_per_call
        self.threshold = threshold

        self.stop_flag = False

    def compute_token_entropy(self, logits, T=1.0):
        probs = F.softmax(logits / T, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-10))

        return entropy.item()

    def __call__(self, token_ids, logits):
        # print("logits shape:", logits.shape) # [151680]

        if len(token_ids) < 2 or self.stop_flag: # after </think>, stop insert v-b;
            return logits

        if token_ids[-1] in self.stop_ids:
            self.stop_flag = True
            return logits

        remaining_tokens = self.max_token_per_call - len(token_ids)
        if remaining_tokens > self.threshold and token_ids[-1] in self.newline_ids:
            p_wait = (remaining_tokens - self.threshold) / (self.max_token_per_call - self.threshold)

            if random.random() < p_wait:
                print("Start Insert Vision Breakpoint.")
                logits.fill_(-float("inf"))
                logits[self.wait_id] = 0.0
            else:
                logits.fill_(-float("inf"))
                logits[self.think_id] = 0.0

        return logits


class MiVLLMDataset(Dataset):
    def __init__(self, requests, model):
        self.requests = requests
        self.model = model
        self.processor = model.processor
        self.thinking_prompt = model.thinking_prompt
        self.thinking_prompt_user = model.thinking_prompt_user
        self.media_position = model.media_position
        self.image_mm_processor_kwargs = model.image_mm_processor_kwargs
        self.video_mm_processor_kwargs = model.video_mm_processor_kwargs
    
    def __len__(self):
        return len(self.requests)

    def __getitem__(self, idx):
        contexts, gen_kwargs, doc_to_visual, doc_id, task, split = self.requests[idx].arguments
        if "max_new_tokens" not in gen_kwargs:
            gen_kwargs["max_new_tokens"] = 32768
        if gen_kwargs["max_new_tokens"] > 16384:
            gen_kwargs["max_new_tokens"] = 16384
        if "temperature" not in gen_kwargs:
            gen_kwargs["temperature"] = 0
        if "top_p" not in gen_kwargs:
            gen_kwargs["top_p"] = 1.0

        params = {
            "temperature": gen_kwargs["temperature"],
            "max_tokens": gen_kwargs["max_new_tokens"],
            "top_p": gen_kwargs["top_p"],
        }
        sampling_params = SamplingParams(**params)
        
        content = []

        visuals = [doc_to_visual(self.model.task_dict[task][split][doc_id])]
        if None not in visuals:
            visuals = self.model.flatten(visuals)
            for visual in visuals:
                if isinstance(visual, str) and visual.endswith((".mp4", ".avi", ".mov", ".flv", ".wmv")):
                    content.append({"type": "video", "video": visual, **self.video_mm_processor_kwargs})
                elif isinstance(visual, Image.Image):
                    content.append({"type": "image", "image": visual, **self.image_mm_processor_kwargs})
        content.append({"type": "text", "text": contexts})

        if self.media_position in ["first", "last"]:
            text_content = [_ for _ in content if _.get("type") == "text"]
            media_content = [_ for _ in content if _.get("type") != "text"]
            content = media_content + text_content if self.media_position == "first" else text_content + media_content
        elif self.media_position == "interleaved":
            pass
        else:
            raise ValueError(f"Invalid media position: {self.media_position}")
        
        content.append({"type": "text", "text": self.thinking_prompt_user})
        message = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": content},
        ]
        _prompt = self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        _prompt = _prompt + self.thinking_prompt
            
        prompt = TextPrompt(prompt=_prompt)

        images, videos, video_kwargs = process_vision_info(message, return_video_kwargs=True)

        mm_data = {}
        if images is not None and len(images) > 0:
            mm_data["image"] = images
        if videos is not None and len(videos) > 0:
            mm_data["video"] = [transform_video(video) for video in videos]

        if len(mm_data) > 0:
            prompt["multi_modal_data"] = mm_data
            prompt["mm_processor_kwargs"] = video_kwargs
        
        return idx, message, prompt, sampling_params, self.model.task_dict[task][split][doc_id]


def mivllm_collate_fn(batch):
    idxs = [item[0] for item in batch]
    messages = [item[1] for item in batch]
    prompts = [item[2] for item in batch]
    sampling_params = batch[0][3]
    doc = [item[4] for item in batch]
    return idxs, messages, prompts, sampling_params, doc


def get_env_flag(name: str, default=False):
    val = os.environ.get(name)
    if val is None:
        return default
    return str(val).lower() in ("true")


@register_model("mivllm")
class MiVLLM(lmms):
    def __init__(
        self,
        model_version: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.8,
        batch_size: int = 1,
        dtype: Optional[str] = "auto",
        max_images: int = 32,
        max_videos: int = 8,
        max_audios: int = 8,
        max_model_len: int = 32768,
        max_num_seqs: int = 8,

        image_min_pixels: Optional[int] = None,
        image_max_pixels: Optional[int] = None,
        video_min_pixels: Optional[int] = None,
        video_max_pixels: Optional[int] = None,
        video_total_max_pixels: Optional[int] = None,
        video_fps: Optional[int] = None,
        video_min_frames: Optional[int] = None,
        video_max_frames: Optional[int] = None,
        video_nframes: Optional[int] = None,
        enforce_thinking: bool = False,
        thinking_budget: Optional[int] = None,
        disable_thinking: bool = False,
        enforce_thinking_user: bool = False,
        disable_thinking_user: bool = False,
        media_position: Literal["first", "last", "interleaved"] = "first",

        num_workers: int = 8,
        prefetch_factor: int = 4,
        
        trust_remote_code: Optional[bool] = True,
        **kwargs,
    ) -> None:
        super().__init__()
        # Manually set a image token for GPT4V so that we can search for it
        # and split the text and image
        # Here we just use the same token as llava for convenient
        self.model_version = model_version
        self.max_images = max_images
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        if isinstance(dtype, str) and dtype != "auto":
            dtype = getattr(torch, dtype)
        
        self.image_mm_processor_kwargs = self._get_image_mm_processor_kwargs(image_min_pixels, image_max_pixels)
        self.video_mm_processor_kwargs = self._get_video_mm_processor_kwargs(video_min_pixels, video_max_pixels, video_total_max_pixels, video_fps, video_min_frames, video_max_frames, video_nframes)
        self.media_position = media_position
        self.enforce_thinking = enforce_thinking
        self.thinking_budget = thinking_budget
        self.disable_thinking = disable_thinking
        self.enforce_thinking_user = enforce_thinking_user
        self.disable_thinking_user = disable_thinking_user

        self.disable_thinking_user = get_env_flag("DISABLE_THINKING", default=self.disable_thinking_user)
        
        if self.enforce_thinking:
            if self.thinking_budget is not None:
                self.thinking_prompt = f"<think_{self.thinking_budget}>"
            else:
                self.thinking_prompt = "<think>"
        elif self.disable_thinking:
            self.thinking_prompt = "<think>\n</think>\n"
        else:
            self.thinking_prompt = ""
        
        if self.enforce_thinking_user:
            if self.thinking_budget is not None:
                self.thinking_prompt_user = f"\n<think_{self.thinking_budget}>\n"
            else:
                self.thinking_prompt_user = "\n<think>\n"
        elif self.disable_thinking_user:
            self.thinking_prompt_user = "\n<no_think>\n"
        else:
            self.thinking_prompt_user = ""
        
        # FIXME
        mm_processor_kwargs = self.image_mm_processor_kwargs

        accelerator = Accelerator()
        self.client = LLM(
            model=self.model_version,
            device=accelerator.device,
            dtype=dtype,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            limit_mm_per_prompt={"image": max_images, "video": max_videos, "audio": max_audios},
            trust_remote_code=trust_remote_code,
            max_model_len=max_model_len,
            enforce_eager=True,
            max_num_seqs=max_num_seqs,
            mm_processor_kwargs=mm_processor_kwargs,
        )
        self.processor = AutoProcessor.from_pretrained(self.model_version)
        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [DistributedType.FSDP, DistributedType.MULTI_GPU, DistributedType.DEEPSPEED], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            self.accelerator = accelerator
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes

        self.device = self.accelerator.device
        self.batch_size_per_gpu = int(batch_size)
    
    def _get_image_mm_processor_kwargs(self, image_min_pixels, image_max_pixels):
        image_mm_processor_kwargs = {}
        if image_min_pixels is not None:
            image_mm_processor_kwargs["min_pixels"] = image_min_pixels
        if image_max_pixels is not None:
            image_mm_processor_kwargs["max_pixels"] = image_max_pixels
        return image_mm_processor_kwargs
    
    def _get_video_mm_processor_kwargs(self, video_min_pixels, video_max_pixels, video_total_max_pixels, video_fps, video_min_frames, video_max_frames, video_nframes):
        video_mm_processor_kwargs = {}
        if video_min_pixels is not None:
            video_mm_processor_kwargs["min_pixels"] = video_min_pixels
        if video_max_pixels is not None:
            video_mm_processor_kwargs["max_pixels"] = video_max_pixels
        if video_total_max_pixels is not None:
            video_mm_processor_kwargs["total_pixels"] = video_total_max_pixels
        if video_fps is not None:
            print(f"video_fps: {video_fps}")
            video_mm_processor_kwargs["fps"] = video_fps
            if video_min_frames is not None:
                video_mm_processor_kwargs["min_frames"] = video_min_frames
            if video_max_frames is not None:
                video_mm_processor_kwargs["max_frames"] = video_max_frames
        elif video_nframes is not None:
            print(f"video_nframes: {video_nframes}")
            video_mm_processor_kwargs["nframes"] = video_nframes
        return video_mm_processor_kwargs


    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def generate_until(self, requests) -> List[str]:
        res = [None] * len(requests)
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        batch_size = self.batch_size_per_gpu

        pt_dataset = MiVLLMDataset(requests, self)
        pt_dataloader = DataLoader(
            pt_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor,
            collate_fn=mivllm_collate_fn
        )

        slim_scale = 5
        # slim_scale = int(os.environ.get("SLIM_SCALE"))
        slim_unit = 2000
        slim_size = slim_scale * slim_unit
        threshold = 16384 - slim_size
        insert_vb = False
        if insert_vb:
            stop_words = ["Hold on"]
        else:
            stop_words = []

        for idx, batch_requests in enumerate(pt_dataloader):
            idxs, messages, prompts, sampling_params, doc = batch_requests # add doc output

            # --- Only for Excel Results ---
            # file_path = os.environ.get("EX_PATH")
            # import pandas as pd
            # df = pd.read_excel(file_path)
            # index_list = [int(doc[idx]["pid"]) for idx in range(len(doc))]
            # response_text = df[df["index"].isin(index_list)]["prediction"].tolist()
            # --- Only for Excel Results ---

            # Customize logits processor
            logits_processor = ChainV(self.client.get_tokenizer(), max_token_per_call=16384, threshold=threshold)
            # Customize sampling params
            CHAINV_sampling_params = SamplingParams(n=1, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0, temperature=0.0, 
            top_p=1.0, top_k=-1, min_p=0.0, seed=None, stop=stop_words, stop_token_ids=[], bad_words=[], # add stop_words
            include_stop_str_in_output=False, ignore_eos=False, max_tokens=slim_size, min_tokens=0, 
            logprobs=None, prompt_logprobs=None, skip_special_tokens=True, 
            spaces_between_special_tokens=True, truncate_prompt_tokens=None, guided_decoding=None, logits_processors=[logits_processor]) # add logits_processors

            # get answer
            response, image_embeds = self.client.generate(prompts, sampling_params=CHAINV_sampling_params, use_tqdm=False) # add image_embeds output

            response_text = [o.outputs[0].text for o in response]
            response_text = [self.thinking_prompt + _ for _ in response_text] # len: batch_size

            if insert_vb:
                # get answer embeddings
                answer_ids = [self.client.get_tokenizer()([text], add_special_tokens=False).input_ids[0] for text in response_text]
                answer_ids = [torch.tensor(ids) for ids in answer_ids]
                answer_embeds = [self.client.llm_engine.model_executor.driver_worker.model_runner.model.language_model.get_input_embeddings(answer_ids[i].to(image_embeds[0].device, image_embeds[0].dtype)) for i in range(len(answer_ids))]

                # Declaration: image_embeds: ([N_1,4096], [N_1,4096], [N_2,4096], [N_2,4096]), while answer_embeds: ([N_1,4096], [N_2,4096])

                # compute answer-vision attention
                answer_vision_attn_pertoken = [(answer_embeds[i] @ image_embeds[2*i-1].T) for i in range(len(answer_ids))] # N1, N2
                answer_vision_attn = [torch.mean(attn_tensor, dim=0) for attn_tensor in answer_vision_attn_pertoken]
                # print([(answer_vision_attn[idx].shape, prompts[idx]['multi_modal_data']['image'][0].size) for idx in range(len(answer_vision_attn))])

                top_k_indices = []
                top_k_indices_tri = []
                for attn_tensor in answer_vision_attn:
                    _, indices = torch.topk(attn_tensor, k=2)
                    top_k_indices.append(indices)
                    _, tri_indices = torch.topk(attn_tensor, k=3)
                    top_k_indices_tri.append(tri_indices)
                
                visualize = False
                qualitize = False
                for idx, answer in enumerate(response_text):
                    # finish think
                    if "</think>" in answer:
                        continue
                    # visual think
                    else:
                        # compute location
                        location = get_patch_bbox(indices=top_k_indices[idx], image_size=prompts[idx]['multi_modal_data']['image'][0].size, patch_size=28)
                        triangle = get_patch_triangle(indices=top_k_indices_tri[idx], image_size=prompts[idx]['multi_modal_data']['image'][0].size, patch_size=28)
                        line = get_patch_line(indices=top_k_indices[idx], image_size=prompts[idx]['multi_modal_data']['image'][0].size, patch_size=28)
                        # print(location, triangle, line)

                        box_intensity = compute_region_attention_from_1d(answer_vision_attn[idx], image_size=prompts[idx]['multi_modal_data']['image'][0].size, region_coords=location, region_type="box", bandwidth_in_patches=0.5)
                        triangle_intensity = compute_region_attention_from_1d(answer_vision_attn[idx], image_size=prompts[idx]['multi_modal_data']['image'][0].size, region_coords=triangle, region_type="triangle", bandwidth_in_patches=0.5)
                        line_intensity = compute_region_attention_from_1d(answer_vision_attn[idx], image_size=prompts[idx]['multi_modal_data']['image'][0].size, region_coords=line, region_type="line", bandwidth_in_patches=0.5)
                        print(box_intensity, triangle_intensity, line_intensity)

                        max_idx = np.argmax([box_intensity, triangle_intensity, line_intensity])

                        consistency_level = 'high'
                        if qualitize:
                            box_consistency = compute_region_query_consistency(answer_vision_attn_pertoken[idx], coords_pixel=location, patch_size=28, region_type="box", bandwidth_in_patches=0.5)
                            triangle_consistency = compute_region_query_consistency(answer_vision_attn_pertoken[idx], coords_pixel=triangle, patch_size=28, region_type="triangle", bandwidth_in_patches=0.5)
                            line_consistency = compute_region_query_consistency(answer_vision_attn_pertoken[idx], coords_pixel=line, patch_size=28, region_type="line", bandwidth_in_patches=0.5)
                            consistency_level = get_consistency_level(consistencies=[box_consistency, triangle_consistency, line_consistency], current_id=max_idx)

                        text_think = choose_template([location, triangle, line][max_idx], max_idx, consistency_level=consistency_level)

                        if visualize:
                            img_name = doc[idx]['pid']
                            img_path = os.path.join(os.environ.get("CHAINV_DATA_ROOT", "./data") + '/output', img_name + "_red_rec.jpg")
                            out_path = os.path.join(os.environ.get("CHAINV_DATA_ROOT", "./data") + '/pred_out', img_name + "_vis.jpg")
                            draw_bbox(img_path, out_path, location, color="green", width=5)

                        # text_think = f"Hold on, the highlight patch location in the second image is <box>({location[0][0]},{location[0][1]}),({location[1][0]},{location[1][1]})</box>"
                        # text_think = "Hold on"
                        new_prompt = prompts[idx].copy()
                        new_prompt['prompt'] = new_prompt['prompt'] + response_text[idx] + text_think # 82.2, 82.4
                        new_answer, _ = self.client.generate([new_prompt], sampling_params=sampling_params, use_tqdm=False)
                        new_answer = [o.outputs[0].text for o in new_answer]
                        new_answer = [self.thinking_prompt + _ for _ in new_answer]
                        # print("new_answer:", new_answer)
                        response_text[idx] = response_text[idx] + text_think + new_answer[0]
        
            assert len(response_text) == len(messages)
            for idx, text in zip(idxs, response_text):
                res[idx] = text
            pbar.update(len(messages))

        pbar.close()
        return res

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        # TODO
        assert False, "Not implemented"

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation")
