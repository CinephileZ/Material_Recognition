import re
import math

from .rm_reward import (
    DEFAULT_TEXT_RM_MODEL,
    DEFAULT_VLM_RM_MODEL,
    DEFAULT_RM_URL,
    rm_reward,
    rm_reward_messages,
    rm_reward_batch,
    rm_reward_messages_batch,
)

_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", flags=re.DOTALL | re.IGNORECASE)

def strip_think(text: str) -> str:
    if text is None:
        return ""
    
    s = str(text)
    s = _THINK_BLOCK_RE.sub("", s)
    s = s.strip()

    return s

def format_reward(predict_str: str) -> float:
    s = predict_str.strip()
    think_blocks = re.findall(r"<think>(.*?)</think>", s, re.DOTALL)

    reward = 0.0

    # think stage
    if len(think_blocks) == 1:
        think_content = think_blocks[0]

        if s.startswith("<think>") and len(think_content.strip()) > 10:
            reward = 1.0

    return reward


# def _parse_ground_truth(ground_truth: str):
#     """Parse ground_truth strings of form:
#     "board_direction:xxx, standard_answer:yyy"
#     Returns (board_direction_or_None, standard_answer_or_original)
#     """
#     if not ground_truth:
#         return None, ""

#     s = ground_truth.strip()
#     m = re.search(r"board_direction\s*:\s*([^,]+)\s*,\s*standard_answer\s*:\s*(.*)$", s, re.IGNORECASE)
#     if m:
#         board_direction = m.group(1).strip()
#         standard_answer = m.group(2).strip()
#         return board_direction, standard_answer

#     return None, s

def _parse_ground_truth(ground_truth: str):
    """
    Parse ground_truth of form:

    cot: ...
    (possibly multiple lines)
    material: ...
    description: ...

    Returns:
        cot, material, description (missing -> None)
    """
    if not ground_truth:
        return None, None, None

    s = ground_truth.strip()
    
    # Handle escaped newlines: convert \n to actual newlines
    s = s.replace("\\n", "\n")
    
    result = {
        "cot": None,
        "material": None,
        "description": None,
        "question": None,
    }
    
    # Split by key patterns: cot, material, description
    # Handle both \n before keys and line start
    pattern = re.compile(
        r"(?:^|\n)(cot|material|description|question)\s*:\s*",
        re.IGNORECASE | re.MULTILINE
    )
    
    # Find all key positions and their indices
    matches = list(pattern.finditer(s))
    
    for i, match in enumerate(matches):
        key_name = match.group(1).lower()
        value_start = match.end()
        
        # Find the end of value (start of next key or end of string)
        if i + 1 < len(matches):
            value_end = matches[i + 1].start()
        else:
            value_end = len(s)
        
        value = s[value_start:value_end].strip()
        result[key_name] = value if value else None
    return result["cot"], result["material"], result["description"], result["question"]

LABEL_MAP = {
    "fabric/cloth": ["fabric", "cloth", "fabric/cloth", "textile", "布料", "织物", "面料"],
    "carpet/rug": ["carpet", "rug", "地毯", "毛毯"],
    "paint/plaster/enamel": ["paint", "plaster", "enamel", "油漆", "涂层", "搪瓷"],
    "plastic, non-clear": ["plastic", "opaque plastic", "不透明塑料", "塑料"],
    "wood": ["wood", "木头", "木材"],
    "glass": ["glass", "玻璃"],
    "tile": ["tile", "瓷砖", "地砖"],
    "stone, polished": ["polished stone", "stone polished", "抛光石材", "大理石"],
    "skin/lips": ["skin lips", "lips", "嘴唇"],
    "cardboard": ["cardboard", "纸板", "硬纸板"],
    "ceramic": ["ceramic", "陶瓷"],
    "photograph/painting": ["photograph", "painting", "照片", "绘画"],
    "chalkboard/blackboard": ["chalkboard", "blackboard", "黑板"],
    "water": ["water", "水"],
    "mirror": ["mirror", "镜子", "镜面"],
    "hair": ["hair", "头发", "毛发"],
    "whiteboard": ["whiteboard", "白板"],
    "ceiling tile": ["ceiling tile", "天花板砖", "吊顶板"],
    "sky": ["sky", "天空"],
    "concrete": ["concrete", "混凝土"],
    "leather": ["leather", "皮革", "真皮"],
    "metal": ["metal", "金属"],
    "foliage": ["foliage", "leaves", "树叶", "植被"],
    "plastic, clear": ["clear plastic", "transparent plastic", "透明塑料"],
    "wallpaper": ["wallpaper", "壁纸"],
    "paper": ["paper", "纸"],
    "stone, natural": ["natural stone", "stone natural", "天然石材", "石头"],
    "food": ["food", "食物"],
    "soil/mud": ["soil", "mud", "泥土", "泥巴"],
    "fur": ["fur", "毛皮", "绒毛"],
    "brickwork": ["brick", "brickwork", "砖墙", "砖块"],
    "skin": ["skin", "皮肤"],
    "asphalt": ["asphalt", "沥青"],
    "wicker": ["wicker", "藤编", "藤条"],
    "wood, tree": ["tree", "wood tree", "树木", "树干"],
    "rubber/latex": ["rubber", "latex", "橡胶", "乳胶"],
    "sand": ["sand", "沙子", "砂"],
    "animal skin": ["animal skin", "动物皮肤", "兽皮"],
    "snow": ["snow", "雪"],
    "ice": ["ice", "冰"],
    "engineered stone": ["engineered stone", "人造石", "工程石"],
    "gemstone/quartz": ["gemstone", "quartz", "宝石", "石英"],
    "cork/corkboard": ["cork", "corkboard", "软木", "软木板"],
    "fire": ["fire", "火焰"],
    "clutter": ["clutter", "杂物"],
    "wax": ["wax", "蜡"],
    "bone/teeth/horn": ["bone", "teeth", "horn", "骨头", "牙齿", "角"],
    "liquid, non-water": ["liquid", "non-water liquid", "液体", "非水液体"],
    "styrofoam": ["styrofoam", "泡沫", "泡沫塑料"],
    "fiberglass wool": ["fiberglass wool", "玻璃纤维棉", "玻璃棉"],
    "sponge": ["sponge", "海绵"],
    "pearl": ["pearl", "珍珠"]
}

def acc_reward(predict_str: str, ground_truth: str) -> float:
    predict_str = strip_think(predict_str)
    ground_truth = strip_think(ground_truth)

    if not predict_str:
        return 0.0

    # If ground_truth carries structured fields, parse them and judge separately
    cot, material, description, question = _parse_ground_truth(ground_truth)

    def normalize(text):
        if text is None:
            return "unknown"
        text = text.lower().strip()
        # 去除标点
        text = re.sub(r"[^\w\s/,-]", "", text)
        # 优先 exact match
        for canonical, aliases in LABEL_MAP.items():
            if text == canonical.lower():
                return canonical
            for alias in aliases:
                if text == alias.lower():
                    return canonical

        # 再做 substring fuzzy match（放宽）
        for canonical, aliases in LABEL_MAP.items():
            if canonical.lower() in text:
                return canonical
            for alias in aliases:
                alias = alias.lower()
                if alias in text:
                    return canonical
                # 双向包含
                if text in alias and len(text) >= 3:
                    return canonical
        return "unknown"

    # =========================
    # extract prediction
    # =========================

    pred_match = re.search(r"material\s*:\s*(.+)", predict_str, re.IGNORECASE)

    if pred_match:
        pred_raw = pred_match.group(1).split("\n")[0].strip()
    else:
        pred_raw = predict_str.strip()

    # Handle None material
    if material is None:
        gt_raw = ""
    else:
        gt_raw = material.strip()

    pred_label = normalize(pred_raw)
    gt_label = normalize(gt_raw)

    # =========================
    # reward
    # =========================
    if pred_label == gt_label:
        return 1.0

    # 部分匹配给半分
    if (
        pred_label != "unknown"
        and gt_label != "unknown"
        and (
            pred_label in gt_label
            or gt_label in pred_label
        )
    ):
        return 0.5

    return 0.0


def _extract_images(extra_info: dict | None) -> list:
    if not isinstance(extra_info, dict):
        return []
    images = extra_info.get("reward_images", [])
    if images is None:
        return []
    if isinstance(images, list):
        return [img for img in images if img is not None]
    return [images]



def _build_question_context(pred_question: str) -> str:
    question = (pred_question or "").strip()
    if not question:
        return "定位约束：请基于整张图片审计，不额外限定区域。"

    bbox_match = re.search(r"边界框\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", question)
    point_match = re.search(r"坐标\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", question)

    if bbox_match:
        x1, y1, x2, y2 = bbox_match.groups()
        return f"定位约束：边界框[{x1},{y1},{x2},{y2}]内的目标物体。"

    if point_match:
        x, y = point_match.groups()
        return f"定位约束：坐标({x},{y})附近对应的目标材质."

    return f"定位约束：请基于整张图片审计，不额外限定区域。"


def _build_vlm_message(pred_description: str, pred_material: str, images: list, pred_question: str) -> list[dict]:
    location = _build_question_context(pred_question)

    prompt = f'''
你是一位专注于材料科学与视觉分析的电商质检专家。你拥有辨别多种材质微观物理特征的专业能力。
请结合提供的商品图片，对模型生成的材质描述文本进行深度审计。你需要判定：文本是否准确捕捉到了问题指定区域或目标物体的材质物理指征。

[评分维度 & 权重]
1. 物理一致性 (0-50分)：
- 文字描述的纹理（粗糙度/方向）、光泽（漫反射/镜面）、透明度是否与问题指定区域/目标物体的视觉特征严格吻合？
- 严重扣分项： 出现视觉上不存在的材质细节（幻觉）。

2. 材质辨识度 (0-50分)：
- 文案是否使用了该材质专属的描述？
- 原则：描述必须具有唯一性，不能套用在其他类别上。

[输入]
- 标准材质类型：{pred_material}。
- 材质描述文本：{pred_description}。
- {location}
- 图片。

输出格式:
reason:理由
SCORE=<总分(0-100整数)>

必须严格按照此格式输出，不要添加任何其他文字或解释。
    '''.strip()

    content = [{"type": "text", "text": prompt}]
    for image in images:
        content.append({"type": "image", "image": image})
    return [{"role": "user", "content": content}]


def _build_text_prompt(pred_description: str, pred_material: str) -> list[dict]:
    prompt = f'''你是一位专注于材料科学与视觉分析的电商质检专家。你拥有辨别多种材质微观物理特征的专业能力。
请结合提供的商品图片，对模型生成的材质描述文本进行深度审计。你需要判定：文本是否准确捕捉到了该类材质的物理指征。

[评分维度 & 权重]
1. 物理一致性 (0-50分)：
- 文字描述的纹理（粗糙度/方向）、光泽（漫反射/镜面）、透明度是否与该类特征严格吻合？

2. 材质辨识度 (0-50分)：
- 文案是否使用了该材质专属的描述？
- 原则：描述必须具有唯一性，不能套用在其他类别上。

[输入]
- 标准材质类型：{pred_material}。
- 材质描述文本：{pred_description}

输出格式:
reason:理由
SCORE=<总分(0-100整数)>

必须严格按照此格式输出，不要添加任何其他文字或解释。不要JSON输出！
    '''.strip()

    return prompt


def des_reward(
    predict_str: str,
    ground_truth: str,
    mode: str,
    extra_info: dict | None, 
    **kwargs,
) -> float:
    predict_str = strip_think(predict_str)
    # ground_truth = strip_think(ground_truth)

    if not predict_str:
        return 0.0
    
    res = 0

    # If ground_truth carries structured fields, parse them and judge separately
    cot_gt, material_gt, description_gt, question_gt = _parse_ground_truth(ground_truth)

    pred_description = re.search(r"description\s*:\s*(.+)", predict_str, re.IGNORECASE)
    pred_material = re.search(r"material\s*:\s*(.+)", predict_str, re.IGNORECASE)
    pred_question = question_gt

    url = kwargs.get("rm_api_url", DEFAULT_RM_URL)
    timeout_s = kwargs.get("rm_timeout_s", 60)

    if mode == "vl":
        selected_vl_model = kwargs.get("rm_vl_model", None) or DEFAULT_VLM_RM_MODEL
        vl_rm_require_images = kwargs.get("vl_rm_require_images", True)
        image = _extract_images(extra_info)
        if vl_rm_require_images and not image:
            raise ValueError(
                f"Sample is missing reward_images in extra_info; "
                "cannot guarantee image/pred_str/ground_truth alignment."
            )
        elif vl_rm_require_images and image:
            message = _build_vlm_message(pred_description, pred_material, image, pred_question)
            res = rm_reward_messages(model_name=selected_vl_model, url=url, timeout_s=timeout_s, messages=message)
            return res

    elif mode == "text":
        selected_text_model = kwargs.get("rm_text_model", None) or DEFAULT_TEXT_RM_MODEL
        prompt = _build_text_prompt(pred_description, pred_material)
        res = rm_reward(prompt, model_name=selected_text_model, url=url, timeout_s=timeout_s)

    return res







def think_length_penalty(predict_str, alpha=0.002) -> float:
    match = re.search(r"<think>(.*?)</think>", predict_str, re.DOTALL)
    if not match:
        return 0.0
    think = match.group(1).strip()
    length = len(think)
    # T = 200
    T = 450

    if length <= T:
        return 0.0
    
    return -alpha * (length - T)

def global_length_penalty(predict_str, gamma=0.0005, max_len=800) -> float:
    length = len(predict_str)
    # T = 400
    T = 650

    if length <= T:
        return 0.0
    
    return -gamma * (length - T)

def clip_reward(r, low=-1.0, high=None):
    if high is not None:
        r = min(r, high)
    r = max(r, low)
    return r


# def compute_score(predict_str: str, ground_truth: str) -> float:
#     acc_score = acc_reward(predict_str, ground_truth)
#     format_score = format_reward(predict_str)
#     length_penalty = 1 + clip_reward((think_length_penalty(predict_str) + global_length_penalty(predict_str)), -1, 0)

#     return 0.7 * acc_score + 0.1 * format_score + 0.02 * length_penalty, \
#            format_score, acc_score, acc_score > 80-1e-9
    
#     # return 0.7 * acc_score + 0.1 * format_score + 0.2 * length_penalty

#     # return acc_score, 0, acc_score

def compute_score(predict_str: str, ground_truth: str, mode: str = "vl", extra_info: dict | None = None, **kwargs) -> float:
    acc_score = acc_reward(predict_str, ground_truth)
    format_score = format_reward(predict_str)
    length_penalty = 1 + clip_reward((think_length_penalty(predict_str) + global_length_penalty(predict_str)), -1, 0)
    des_score = des_reward(predict_str, ground_truth, mode=mode, extra_info=extra_info or {}, **kwargs)

    return 0.35 * acc_score + 0.4 * des_score + 0.1 * format_score + 0.15 * length_penalty, \
           format_score, acc_score, des_score, acc_score > 0.8


def compute_score_batch(
    predict_strs: list[str],
    ground_truths: list[str],
    extra_infos: list[dict] | None = None,
    max_workers: int = 16,
    **kwargs,
) -> list[tuple]:
    """Batch scoring with multimodal RM for samples carrying reward_images.

    If vl_rm_require_images=True, missing reward_images triggers a hard error
    to guarantee image/pred_str/ground_truth alignment. Otherwise it falls back
    to text-only scoring for backward compatibility.
    """

    rm_type = kwargs.get("rm_type", "vl")

    if len(predict_strs) != len(ground_truths):
        raise ValueError("predict_strs and ground_truths must have the same length")

    n = len(predict_strs)
    if extra_infos is None:
        extra_infos = [{} for _ in range(n)]
    elif len(extra_infos) != n:
        raise ValueError("extra_infos must have the same length as predict_strs")

    mode = (rm_type or "text").lower().strip()
    if mode not in {"text", "vl"}:
        raise ValueError(f"Unsupported rm_type={rm_type!r}, expected 'text' or 'vl'")
    
    results = []
    for predict_str, ground_truth, extra_info in zip(predict_strs, ground_truths, extra_infos, strict=True):
        if not predict_str:
            acc_score = 0.0
            des_score = 0.0
            # format_score = 0.0
            # length_penalty = 1.0
        else: 
            acc_score = float(acc_reward(predict_str, ground_truth))
            des_score = des_reward(predict_str, ground_truth, mode=mode, extra_info=extra_info, **kwargs)

        format_score = format_reward(predict_str)
        length_penalty = 1 + clip_reward(
            think_length_penalty(predict_str) + global_length_penalty(predict_str),
            -1,
            0,
        )
        
        # final_score = 0.7 * acc_score + 0.1 * format_score + 0.2 * length_penalty
        final_score = 0.35 * acc_score + 0.4 * des_score + 0.1 * format_score + 0.15 * length_penalty
        results.append((final_score, format_score, acc_score, des_score, acc_score > 0.8))

    return results

# def compute_score_batch(predict_strs: list[str], ground_truths: list[str], max_workers: int = 16) -> list[tuple]:
#     """Batch scoring with concurrent judge requests for local OpenAI-compatible servers."""
#     if len(predict_strs) != len(ground_truths):
#         raise ValueError("predict_strs and ground_truths must have the same length")

#     # prompts = []
#     # for predict_str, ground_truth in zip(predict_strs, ground_truths, strict=True):
#     #     predict_str = strip_think(predict_str)
#     #     ground_truth = strip_think(ground_truth)
#     #     if not predict_str:
#     #         prompts.append(None)
#     #         continue

#     results = []
#     for predict_str, ground_truth in zip(predict_strs, ground_truths, strict=True):
#         # p = strip_think(predict_str)
#         # g = strip_think(ground_truth)
#         if not predict_str:
#             # empty prediction
#             acc_score = 0.0
#         else:
#             acc_score = float(acc_reward(predict_str, ground_truth))

#         format_score = format_reward(predict_str)
#         length_penalty = 1 + clip_reward(
#             think_length_penalty(predict_str) + global_length_penalty(predict_str),
#             -1,
#             0,
#         )
#         final_score = 0.7 * acc_score + 0.1 * format_score + 0.2 * length_penalty
#         results.append((final_score, format_score, acc_score, acc_score > 0.8))

#     return results
