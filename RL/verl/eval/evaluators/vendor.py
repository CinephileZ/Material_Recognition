import re
import math
import os
import base64
from typing import List, Optional
from eval import common

# SYSTEM_PROMPT = '''
# 你是一位专注于材料科学与视觉分析的电商质检专家。你拥有辨别多种材质微观物理特征的专业能力。
# 请结合提供的商品图片，对模型生成的材质描述文本进行深度审计。你需要判定：文本是否准确捕捉到了问题指定区域或目标物体的材质物理指征。

# [评分维度 & 权重]
# 1. 物理一致性 (0-50分)：
# - 文字描述的纹理（粗糙度/方向）、光泽（漫反射/镜面）、透明度是否与问题指定区域/目标物体的视觉特征严格吻合？
# - 严重扣分项： 出现视觉上不存在的材质细节（幻觉）。

# 2. 材质辨识度 (0-50分)：
# - 文案是否使用了该材质专属的描述？
# - 原则：描述必须具有唯一性，不能套用在其他类别上。
# '''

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


def evaluate_single_item(predict: str, label: str, image_path: Optional[str] = None, model_name: Optional[str] = None, final_answer_only: bool = False) -> float:
    if final_answer_only:
        predict_str = common.extract_final_answer(predict)
        # ground_truth = common.extract_final_answer(label)
    else:
        predict_str = common.strip_think(predict)
        # ground_truth = common.strip_think(label)

    acc_score = 0

    if not predict_str:
        return 0

    cot, material, description, question = _parse_ground_truth(label)
    ground_truth = f"material: {material}, description: {description}"

    ### 材质识别准确率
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

    if pred_label == gt_label:
        acc_score = 1.0

    # 部分匹配给半分
    elif (
        pred_label != "unknown"
        and gt_label != "unknown"
        and (
            pred_label in gt_label
            or gt_label in pred_label
        )
    ):
        acc_score = 0.5
    else: acc_score = 0


    ### 描述准确合理性
    pred_material = re.search(r"material\s*:\s*(.+)", predict_str, re.IGNORECASE)
    location = _build_question_context(question)
    pred_description = re.search(r"description\s*:\s*(.+)", predict_str, re.IGNORECASE)

    prompt = f'''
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

#     prompt = f'''核心准则(文本80%，图片20%):

# 文本绝对优先:标准指令是最高基准。必须先判断预测指令的核心动作(如左转、右转、直行)是否与标准一致。严禁因视觉模型易错认指示牌而否定标准指令。

# 视觉辅助校验:观察图片仅为了确认预测指令引导的方向不是撞墙或死胡同。

# 允许表达冗余:只要核心意图与标准一致且能到达目的地，即便有口语啰嗦或修饰词偏差，仍属准确(80分以上)。

# 打分参考:
# 91到100分:核心动作与标准指令完全一致，物理路径通畅，无歧义。
# 81到90分:核心动作一致，存在口语重复或微小描述偏差，但不影响最终到达。
# 51到80分:方向大致正确，但关键转折描述模糊，存在误导风险。
# 0到50分:核心动作与标准指令发生致命冲突(如该左转却右转)，或指向物理死路。

# 目的地的标准导航指令:{ground_truth}
# 预测导航指令:{predict_str}

# 输出要求:
# 请直接输出得分与理由。在理由中，必须先说明预测指令与标准指令的核心动作是否一致，再说明图片中该方向是否为真实通路。

# 输出格式:
# reason:理由\nSCORE=分数
# '''.strip()
    

    user_content = [
        {"type": "text", "text": prompt + '/no_think'},
    ]
    if image_path and os.path.exists(image_path):
        with open(image_path, "rb") as f:
            img = base64.b64encode(f.read()).decode("utf-8")
        user_content.insert(
            0,
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
        )
        common.log(f"[Processing] Loaded image for evaluation: {image_path}")
    else:
        common.log(f"[Warning] Image not found, proceeding without image: {image_path}")

    message = [
        {"role": "system", "content": "你是一位专注于材料科学与视觉分析的电商质检专家。你拥有辨别多种材质微观物理特征的专业能力。"},
        {"role": "user", "content": user_content},
    ]
    res = common.rm_reward(message, model_name=model_name)
    common.log(f"question: {question}")
    common.log(f"predict_str: {predict_str}")
    common.log(f"ground_truth: {ground_truth}")
    common.log(f"acc_reward score: {acc_score}")
    common.log(f"description_reward score: {res}")
    common.log("------------------------------------------------------------------------")
    return acc_score == 1

def evaluate_file_return_array(file_path: str, use_model: bool = True, model_name: Optional[str] = None, final_answer_only: bool = False) -> List[int]:
    """Read a jsonl file and return a list of 1/0 indicating correctness per item.

    This function delegates the file reading loop to `eval.common.evaluate_jsonl_return_array`.
    """
    def _item_fn(predict: str, label: str, image_path: str = "") -> int:
        return evaluate_single_item(predict, label, image_path=image_path, model_name=model_name, final_answer_only=final_answer_only)

    return common.evaluate_jsonl_return_array(file_path, _item_fn, show_progress=True)
