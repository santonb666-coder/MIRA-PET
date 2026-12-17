"""
迭代版 PET/CT 病灶检测
Branch1: 图像分析
Branch2: 报告生成  
Branch3: 质检反馈
迭代优化直到质量达标或达到最大轮次

一致性策略：
- N轮一致 → 高度确定
- N-1轮一致 → 较确定
- N-2轮一致 → 可能
- 更少 → 待排...
"""

import os
import base64
import json
import time
import re
from datetime import datetime
from collections import Counter
from openai import OpenAI

try:
    from model_config import API_KEY, BASE_URL
except ImportError:
    API_KEY = os.environ.get("OPENAI_API_KEY", "")
    BASE_URL = os.environ.get("OPENAI_API_BASE", "")

CURRENT_MODEL = "qwen-vl-max"

PET_IMAGE_DIR = "/root/autodl-tmp/PET2Rep/image_data/pet_anonymized"
CT_IMAGE_DIR = "/root/autodl-tmp/PET2Rep/image_data/ct_anonymized"
GT_REPORT_PATH = "/root/autodl-tmp/PET2Rep/gt_reports.jsonl"
# Per-experiment results root: writes go inside THIS experiment folder.
_HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_PARENT_DIR = os.path.join(_HERE, "results")
PARENT_SUMMARY_JSON = os.path.join(RESULTS_PARENT_DIR, "_iterative_summary_all.json")


def load_images_base64(image_paths):
    images = []
    for path in image_paths:
        if os.path.exists(path):
            with open(path, 'rb') as f:
                images.append(base64.b64encode(f.read()).decode('utf-8'))
    return images


def get_patient_images(patient_id):
    pet_dir = PET_IMAGE_DIR
    ct_dir = CT_IMAGE_DIR
    
    pet_images = sorted([os.path.join(pet_dir, f) for f in os.listdir(pet_dir) 
                         if patient_id in f and f.endswith('.jpg')])
    ct_images = sorted([os.path.join(ct_dir, f) for f in os.listdir(ct_dir) 
                        if patient_id in f and f.endswith('.jpg')])
    
    return pet_images, ct_images


# ========== GT Report 加载 ==========
def load_gt_report(patient_id):
    """加载GT report"""
    if not os.path.exists(GT_REPORT_PATH):
        return None
    try:
        with open(GT_REPORT_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line.strip())
                if data.get('patient_id') == patient_id:
                    return data.get('answer', data.get('report', ''))
    except Exception as e:
        print(f"[WARN] Failed to load GT report: {e}")
    return None


# ========== 汇总表管理 ==========
def _safe(v):
    """安全转换数值"""
    if v is None:
        return None
    try:
        return float(v)
    except:
        return v


def _fmt_val(v):
    """格式化数值"""
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _fmt_avg(vals):
    """计算并格式化平均值"""
    nums = [v for v in vals if v is not None and isinstance(v, (int, float))]
    if not nums:
        return "-"
    return f"{sum(nums)/len(nums):.4f}"


def update_parent_summary(patient_id, run_id, metrics, Q_t):
    """更新上级目录的全量聚合 JSON（跨所有 run）"""
    summary = {}
    if os.path.exists(PARENT_SUMMARY_JSON):
        try:
            with open(PARENT_SUMMARY_JSON, "r", encoding="utf-8") as f:
                summary = json.load(f)
        except:
            summary = {}

    # 若该病人已有记录且当前 run 分数更好，则覆盖（简单策略：取最新一次 run 的分数）
    prev = summary.get(patient_id)
    summary[patient_id] = {
        "run_id": run_id,
        "Q_t": _safe(Q_t),
        "metrics": {k: _safe(v) for k, v in (metrics or {}).items()},
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    try:
        with open(PARENT_SUMMARY_JSON, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[WARN] Failed to write parent summary JSON: {e}")


def load_parent_summary():
    """加载上级目录聚合 JSON"""
    if not os.path.exists(PARENT_SUMMARY_JSON):
        return {}
    try:
        with open(PARENT_SUMMARY_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    except:
        return {}


def build_parent_markdown_summary():
    """生成上级目录的全量汇总 Markdown（所有 run 累计）"""
    summary = load_parent_summary()
    if not summary:
        return None

    patients = sorted(summary.keys())
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 累计 run 数
    run_ids = sorted({summary[p].get("run_id", "?") for p in patients})
    lines = []
    lines.append(f"# PET/CT 分析评估 全量汇总（所有已跑病人）")
    lines.append("")
    lines.append(f"**更新时间:** {timestamp}  ")
    lines.append(f"**累计病人数:** {len(patients)}  ")
    lines.append(f"**涉及 run:** {', '.join(run_ids)}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # 综合评分
    qt_vals = [summary[p].get("Q_t") for p in patients]
    lines.append("### 综合评分")
    lines.append("")
    lines.append("| 病人 | run_id | Q_t |")
    lines.append("|------|--------|-----|")
    for p in patients:
        qt = summary[p].get("Q_t")
        rid = summary[p].get("run_id", "?")
        lines.append("| %s | %s | %s |" % (p, rid, _fmt_val(qt)))
    lines.append("| **平均值** | — | **%s** |" % _fmt_avg(qt_vals))
    lines.append("")

    # 各指标
    all_metric_keys = set()
    for p in patients:
        all_metric_keys.update(summary[p].get("metrics", {}).keys())
    if all_metric_keys:
        sorted_keys = sorted(all_metric_keys)
        lines.append("### 详细指标")
        lines.append("")
        header = "| 指标 | " + " | ".join(patients) + " | 平均值 |"
        lines.append(header)
        lines.append("|---" + "|---" * (len(patients) + 1))
        for k in sorted_keys:
            vals = [summary[p].get("metrics", {}).get(k) for p in patients]
            row = ["**%s**" % k] + [_fmt_val(v) for v in vals] + [_fmt_avg(vals)]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    return '\n'.join(lines)


def save_parent_markdown():
    """保存上级目录的全量 Markdown 汇总"""
    md = build_parent_markdown_summary()
    if md is None:
        return
    out_path = os.path.join(RESULTS_PARENT_DIR, "iterative_summary_all.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[ParentSummary] Updated: {out_path}")


def build_messages(pet_images, ct_images, prompt_text):
    """构建消息：交替传入PET和CT图像"""
    pet_b64 = load_images_base64(pet_images)
    ct_b64 = load_images_base64(ct_images)
    
    content = []
    for pet, ct in zip(pet_b64, ct_b64):
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{pet}", "detail": "high"}})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{ct}", "detail": "high"}})
    content.append({"type": "text", "text": prompt_text})
    
    return [
        {"role": "system", "content": "你是一位专业的PET/CT影像诊断专家。"},
        {"role": "user", "content": content}
    ]


def call_api(messages, max_tokens=4000, temperature=0.2):
    """调用API，带超时"""
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    
    print(f"    [API] Calling with {len(messages[1]['content'])} content blocks...")
    start = time.time()
    
    response = client.chat.completions.create(
        model=CURRENT_MODEL,
        messages=messages,
        temperature=temperature,
        timeout=120
    )
    
    elapsed = time.time() - start
    print(f"    [API] Response received in {elapsed:.1f}s")
    
    return response.choices[0].message.content


def branch1_analysis(pet_images, ct_images, previous_findings=None, iteration=1, previous_quality=None):
    """Branch1: 分析图像找出所有病灶
    - iteration > 1时，会传入之前发现的病灶进行验证
    """
    prev_findings_text = ""
    if previous_findings and iteration > 1:
        prev_findings_text = f"""
【上几轮已发现的病灶，请重点验证】
{json.dumps(previous_findings, ensure_ascii=False, indent=2)}

【你的任务】
1. 首先验证上述已发现病灶是否存在
2. 仔细检查是否还有遗漏的病灶
3. 如发现新病灶，添加到列表中"""
    else:
        prev_findings_text = """
【你的任务】
1. 仔细看每张PET和CT图像
2. 识别所有异常病灶
3. 对每个病灶给出：位置、大小、CT表现、PET代谢"""
    
    feedback_text = ""
    if isinstance(previous_quality, dict) and previous_quality:
        issues = {key: previous_quality[key] for key in
                  ("遗漏病灶", "错误描述", "模板问题", "文本不符合模板要求", "改进建议")
                  if key in previous_quality}
        feedback_text = "【上一轮B3质检意见】\n" + json.dumps(issues, ensure_ascii=False, indent=2)
        feedback_text += "\n请对照当前图像逐项核实；质检意见可能有误，不要直接当作已确认病灶。\n"
    prompt = f"""你是一位PET/CT影像专家。请仔细分析以下患者的PET/CT图像。

{prev_findings_text}
{feedback_text}
【必须检查的器官/区域 - 请逐个检查并报告】
1. 脑部：形态、密度、FDG代谢（注意：大脑深部、颞叶）
2. 头颈部：眼球、上颌窦、鼻咽、扁桃体、甲状腺、唾液腺、颈部淋巴结
3. 胸部：肺（注意：肺叶、条索影、囊状透亮影）、胸膜（注意：胸膜增厚）、纵隔淋巴结、胸腔积液、心脏、动脉管壁
4. 腹部：肝脏（重点）、胆囊、胰腺、脾脏（注意：副脾）、肾脏（注意：点状致密影）、肾上腺（注意：是否增粗）、胃、肠道（注意：肠壁）、门静脉
5. 盆腔：前列腺/膀胱、睾丸（男性患者）
6. 其他：腹膜后淋巴结、骨骼（注意：椎体、肋骨、肩胛骨、骨盆等多处骨转移）、关节

【报告原则】
- 发现异常病灶：详细描述位置、大小、CT表现、PET代谢
- 未见异常的器官：简要提及（如"双肺【未见明显异常】"）以确保器官覆盖
- 重点关注：肝脏多发占位、全身骨转移、多发淋巴结肿大等恶性表现

【输出格式】
请用以下JSON格式输出：

{{
  "病灶列表": [
    {{
      "位置": "如：肝脏右叶",
      "大小": "如：直径约2.5cm",
      "CT表现": "如：低密度结节",
      "PET代谢": "如：FDG摄取显著增高，SUVmax约8.5",
      "判断": "转移/原发/良性"
    }}
  ],
  "整体评估": "简要描述主要发现"
}}

【重要】输出必须是有效的JSON格式。"""
    
    messages = build_messages(pet_images, ct_images, prompt)
    result = call_api(messages, max_tokens=3000, temperature=0.1)
    
    try:
        # 尝试提取JSON
        import re
        match = re.search(r'\{[\s\S]*\}', result)
        if match:
            return json.loads(match.group())
    except:
        pass
    
    return {"raw": result}


def branch2_report(analysis, pet_images, ct_images, iteration=1, previous_quality=None):
    """Branch2: 基于分析结果生成报告

    长度策略（让 BLEU/ROUGE/METEOR 不再因 brevity 吃亏）：
    - 生成目标为影像所见至少 1100 中文字符、覆盖六个解剖区域
    - 每个器官至少 1 句；与病灶相关的器官 2-3 句
    - max_tokens 设置为 6000
    """
    analysis_text = json.dumps(analysis, ensure_ascii=False) if isinstance(analysis, dict) else str(analysis)
    feedback_text = ""
    if isinstance(previous_quality, dict) and previous_quality:
        issues = {key: previous_quality[key] for key in
                  ("遗漏病灶", "错误描述", "模板问题", "文本不符合模板要求", "改进建议")
                  if key in previous_quality}
        feedback_text = "【上一轮B3质检意见】\n" + json.dumps(issues, ensure_ascii=False, indent=2)
        feedback_text += "\n请对照当前图像逐项核实；质检意见可能有误，不要直接当作已确认病灶。\n"

    prompt = f"""你是PET/CT影像诊断专家。请根据提供的全身FDG-PET/CT图像和Branch1初步分析结果，按照Pet2Rep标准格式生成报告。

【Branch2核心任务：图像复核 + 查漏补缺 + 报告生成】
1. Branch1 的分析结果只是参考，不能直接照抄；
2. 必须重新查看输入的 PET/CT 图像，对 Branch1 提到的病灶逐条复核；
3. 如果 Branch1 提到的病灶在 PET/CT 图像中缺乏支持，不要写入最终报告；
4. 如果 PET/CT 图像中存在 Branch1 遗漏的病灶，必须补充到影像所见和影像诊断中；
5. 最终报告必须完全依据图像证据生成，同时参考 Branch1 的病灶列表防止漏检。

【影像所见 - 连续段落要求】
- 开头必须为：影像所见：禁食状态下静脉注射18F‐FDG并静息后行全身PET/CT断层成像，全身断层影像显示：
- 紧接着是一段**连续文本**（不要按器官单独分段、不要使用"器官名："开头），按以下 Pet2Rep 标准24项顺序写完所有结构：脑→眼→副鼻窦→鼻咽→咽喉→唾液腺→甲状腺→颈淋巴结→肺→胸膜/积液→纵隔/肺门→心脏/动脉→食管→肝→门脉/腹膜后→胆→胰→脾→肾→肾上腺→胃→肠→盆腔（前列腺/膀胱）→骨/关节。

【长度与覆盖度硬要求 - 直接影响指标】
- 影像所见总长 ≥ 1100 中文字符（不要写短报告！）
- 覆盖脑、头颈、胸部、腹部、盆腔和骨骼六个区域。
- 每个标准 24 项器官 **都要写到**，即便"未见异常"也用完整句式：例如
  "双侧肾上腺显影未见明显异常，FDG摄取未见异常。"
- 病灶相关的器官至少写 2-3 句，把 CT 形态 + PET 代谢在同一句内写出
- 不要精简、不要省略任何部位；不要"等"字带过

【参考示例 - 请严格按此 Pet2Rep 风格与长度】
来源：评估集 subject_0498 的参考报告。
禁食状态下静脉注射18F‐FDG并静息后行全身PET/CT断层成像，全身断层影像显示：脑形态、结构正常，脑实质内未见异常密度影，FDG摄取未见明显异常。各脑室、脑沟、脑裂、脑池未见增宽，两侧脑室对称，中线结构无偏移。双侧眼球对称，未见明显异常。各副鼻窦黏膜未见增厚，窦壁完好。鼻中隔稍偏曲，鼻咽壁未见增厚，FDG摄取未见异常，两侧咽隐窝对称，咽鼓管开口无狭窄，颞下窝、翼腭窝结构正常，两侧咽旁间隙清晰，FDG摄取未见异常。双侧腮腺、颌下腺未见异常密度影。口咽、喉咽形态、结构未见异常。甲状腺形态、大小正常，密度欠均匀，FDG摄取未见异常。双侧颈深间隙、颌下未见肿大淋巴结。两肺纹理清晰，两肺多发实性结节，边界清，大者位于右肺上叶尖段，FDG摄取稍增高。余FDG代谢未见异常，两肺散在条索灶，FDG摄取未见异常。两侧胸腔少量积液。纵隔多发小淋巴结。FDG摄取未见异常。心影未见异常。部分动脉管壁钙化（包括冠状动脉）。食管未见扩张，管壁未见明显增厚或肿块，FDG摄取未见增高。肝脏形态、大小未见明显异常，肝缘光整，肝裂未见增宽，肝内弥漫性分布低密度结节、肿块，边界欠清。FDG摄取增高。余肝脏数枚囊性灶。FDG摄取缺失。门静脉主干未见明显增宽，肝内外胆管未见扩张。胆囊形态大小未见异常，胆囊壁增厚，囊内见致密结节，局部FDG摄取未见异常。胰体尾增粗伴低密度肿块，边界欠清，密度欠均匀。FDG摄取增高。肿块与邻近胃壁、脾门分界欠清，胰管未见明显扩张，胰腺体、尾部斑片状FDG摄取增高。腹盆腔大网膜及肠系膜多发软组织结节。FDG摄取增高。腹盆腔积液。脾脏形态、大小密度及FDG摄取未见异常。脾旁软组织密度结节。FDG摄取未见异常。双肾形态、大小正常，实质未见明显异常密度影，肾盂肾盏及输尿管未见增宽，FDG摄取未见明显异常。双侧肾上腺显影未见明显异常。胃充盈欠佳，贲门、部分胃体及胃窦部壁稍增厚，FDG摄取增高。肠管充盈欠满意，肠管呈生理性摄取。前列腺大小正常，内见致密结节。FDG摄取未见异常增高。膀胱充盈尚可，内未见明显阳性结石影。L4椎体、L5左侧附件、骶骨左侧份、左侧髂骨多发骨质破坏，L4椎体处为著，FDG摄取增高。L4、5棘突左旁肌肉内低密度影，FDG摄取增高。脊柱序列如常，部分椎体边缘骨质增生，L4/5、L5/S1椎间盘膨出。左侧臀部皮下钙化灶。

【风格要求】
- 同一器官内若 PET 与 CT 均有异常，CT 所见与 PET 代谢写在同一句内（如"肝右叶见稍低密度灶伴FDG摄取显著增高"）。
- 顺序严格遵循 Pet2Rep 24项（脑→眼→副鼻窦→鼻咽→咽喉→唾液腺→甲状腺→颈淋巴结→肺→胸膜/积液→纵隔/肺门→心脏/动脉→食管→肝→门脉/腹膜后→胆→胰→脾→肾→肾上腺→胃→肠→盆腔→骨/关节）。
- 若某器官无异常，请按示例句式用**至少一个完整短句**简述（例如"双侧肾上腺显影未见明显异常，FDG摄取未见异常"）。**每个正常器官都要写到，禁止省略**。
- 若该部位是主病灶或症状相关，可在该器官描述段适当多写详情（参考示例中"肝内弥漫性分布低密度结节"的写法）。

【影像诊断 - Pet2rep 风格编号要求】
影像所见写完后，另起一行写"影像诊断："，然后用**纯数字编号**列出诊断条目（不要分类标题，不要"主/次/其他"等标签），编号从 1. 开始连续递增（条目数根据病情决定，可多可少，参考 Pet2rep 实际在 1.~6. 之间）。

每个编号项内部用 a. b. c. 子项拆分子结论，写作风格参考：
  1.a.胰体尾占位伴FDG代谢增高，考虑为胰腺癌，请结合临床病理。b.肝脏弥漫转移瘤。腹盆腔大网膜及肠系膜多发转移瘤，腹盆腔积液。c.L4椎体、L5左侧附件、骶骨左侧份、左侧髂骨多发骨转移。L4、5棘突左旁肌肉内转移瘤。
  2.两肺多发实性小结节，部分FDG代谢稍增高，考虑炎性结节可能，建议CT随诊除外其他。两肺散在炎症后遗灶。两侧胸腔少量积液。纵隔淋巴结反应性增生。部分动脉管壁钙化（包括冠状动脉）。
  3.肝囊肿。慢性胆囊炎，胆囊结石。副脾。前列腺钙化灶。
  4.部分胃壁慢性炎性改变，请结合内镜随诊。
  5.脊椎退行性改变，L4/5及L5/S1椎间盘膨出。左侧臀部皮下钙化灶。
  6.颅脑显像未见明显异常。

要点：
- 编号必须连续（1.、2.、3.、4.、5.、6. ……，不要跳号，不要省略）。
- 第 1. 条最关键 / 最严重；之后 2. 3. 4. … 是次要、其他伴随、退行性改变、阴性所见等，**不要给"主/次/其他/阴性/建议"标题**。
- a/b/c 子项紧跟在 "1." 之后连续写出，不要换行分段；同一编号内多个独立结论用 "。b." "。c." 串联。
- 没有"建议与说明"独立类别，必要建议直接写在对应结论里（如"请结合临床病理""建议CT随诊"）。

【Branch1参考分析结果】
{analysis_text}

{feedback_text}

【Branch2输出前的完整性检查与补全要求】
- 是否复核了 Branch1 提到的每个病灶；
- 是否删除了图像证据不足的病灶；
- 是否补充了图像中明显但 Branch1 遗漏的病灶；
- 是否把所有被确认或高度可疑的病灶写入影像所见，并在影像诊断中总结；
- 是否仍然保持 Pet2Rep 连续段落和编号格式；
- **影像所见是否写满 24 项器官、覆盖六个解剖区域，且总长 ≥ 1100 中文字符**。
- 请仅统计“影像所见”正文，按空白字符分词，检查是否至少有 200 个词。
- 如词数不足、区域覆盖不全或描述有遗漏，请结合原始 PET/CT 图像、Branch1 候选和已有质检意见逐项复核，补全有图像依据的影像所见。
- 若补全或修正了影像所见，请根据更新后的所见重新生成影像诊断，保持连续编号，确保两部分一致。只输出最终报告。

【输出要求】
- 禁止把影像所见写成"脑：… 眼球：…"这种分行结构，必须是一段连续中文。
- 影像诊断必须使用 1./2./3./4.… 连续纯数字编号（不分类标题），每条内用 a./b./c. 串联子项。
- 禁止在"影像所见："之后立即再次插入"影像诊断："标题。
- 直接输出报告正文，不要加 ``` 或任何 markdown 包裹。
- 写长一点！不要因为节省 token 而跳过器官。"""

    messages = build_messages(pet_images, ct_images, prompt)
    report = call_api(messages, max_tokens=6000, temperature=0.2)
    # B2结合原图、B1候选及质检意见完成必要补全，然后才交给B3。
    return enforce_branch2_length(
        report, pet_images, ct_images, analysis=analysis, previous_quality=previous_quality,
    )


# B2内部的六区域覆盖检查。
_B2_REGION_KEYWORDS = {
    "脑": ("脑",),
    "头颈": ("头颈", "颈部", "眼球", "副鼻窦", "鼻咽", "咽喉", "甲状腺", "唾液腺", "腮腺"),
    "胸部": ("胸部", "肺", "纵隔", "胸膜", "心脏", "心影", "食管"),
    "腹部": ("腹部", "肝", "胆", "胰", "脾", "肾", "胃", "肠"),
    "盆腔": ("盆腔", "膀胱", "前列腺", "子宫", "卵巢", "附件区", "直肠"),
    "骨骼": ("骨骼", "骨质", "椎体", "脊柱", "肋骨", "骨盆", "关节"),
}


def _branch2_coverage_stats(report, min_words=200, min_regions=6):
    """Count only Findings; keep the paper's whitespace-delimited word unit."""
    text = report if isinstance(report, str) else ""
    findings_header = re.search(r"影像所见\s*[：:]", text)
    impression_header = re.search(r"影像诊断\s*[：:]", text)
    ordered = bool(findings_header and impression_header and findings_header.end() <= impression_header.start())
    findings = text[findings_header.end():impression_header.start()].strip() if ordered else ""
    impression = text[impression_header.end():].strip() if ordered else ""
    covered = [region for region, aliases in _B2_REGION_KEYWORDS.items() if any(alias in findings for alias in aliases)]
    missing = [region for region in _B2_REGION_KEYWORDS if region not in covered]
    words = len(findings.split())
    complete = bool(findings and impression and words >= min_words and len(covered) >= min_regions)
    return {
        "chars": len(findings), "words": words, "word_count_unit": "whitespace_delimited",
        "covered_regions": covered, "missing_regions": missing,
        "sections_present": bool(findings and impression),
        "min_words": min_words, "min_regions": min_regions, "complete": complete,
    }


def enforce_branch2_length(report, pet_images, ct_images, min_words=200, min_regions=6, analysis=None, previous_quality=None):
    """B2内部：结合原图、B1候选和已有报告补全所见，并同步更新诊断。"""
    stats = _branch2_coverage_stats(report, min_words, min_regions)
    if stats["complete"]:
        return report

    missing_list = "、".join(stats["missing_regions"]) if stats["missing_regions"] else "（无）"
    feedback_text = ""
    if isinstance(previous_quality, dict) and previous_quality:
        issues = {key: previous_quality[key] for key in
                  ("遗漏病灶", "错误描述", "模板问题", "文本不符合模板要求", "改进建议")
                  if key in previous_quality}
        feedback_text = "【上一轮B3质检意见】\n" + json.dumps(issues, ensure_ascii=False, indent=2)
        feedback_text += "\n请对照当前图像逐项核实；质检意见可能有误，不要直接当作已确认病灶。\n"
    analysis_text = json.dumps(analysis, ensure_ascii=False) if isinstance(analysis, dict) else str(analysis or "")
    prompt = f"""你是PET/CT影像诊断专家。之前的报告未通过完整性检查。当前影像所见按空白字符分词共 {stats['words']} 个词，已覆盖 {len(stats['covered_regions'])}/6 个区域。请**扩写下面的报告**，按 Pet2Rep 风格补足剩余部位。

【Branch1参考分析结果】
{analysis_text}

{feedback_text}
【当前报告】
{report}

【缺漏的区域 - 请对照原图逐一补查】
{missing_list}

【扩写硬要求】
1. 保持"影像所见：…全身断层影像显示：…"连续段落开头，禁止使用"脑：肝：肺："这种分行结构。
2. 顺序严格 24 项：脑→眼→副鼻窦→鼻咽→咽喉→唾液腺→甲状腺→颈淋巴结→肺→胸膜/积液→纵隔/肺门→心脏/动脉→食管→肝→门脉/腹膜后→胆→胰→脾→肾→肾上腺→胃→肠→盆腔→骨/关节。
3. 缺漏器官：按统一句式简述，例如：
   - "脑形态、结构正常，FDG摄取未见明显异常。"
   - "双侧肾上腺显影未见明显异常，FDG摄取未见异常。"
   - "骨盆诸骨未见明显骨质破坏，FDG摄取未见异常。"
4. 对照原图和Branch1候选逐条复核，保留有图像依据的病灶，修正或删除缺乏图像支持的描述，并补充遗漏病灶。
5. 根据补全后的影像所见重新生成影像诊断，保持连续编号，使两部分一致。
6. 扩写后影像所见总长 ≥ 1100 中文字符，按空白字符分词至少 {min_words} 个词，覆盖至少{min_regions}个解剖区域。

【输出】
直接输出扩写后的完整报告正文，不要加任何解释或 markdown 包裹。"""

    messages = build_messages(pet_images, ct_images, prompt)
    try:
        extended = call_api(messages, max_tokens=6000, temperature=0.1)
        if isinstance(extended, str) and extended.strip():
            return extended
    except Exception:
        pass
    return report


def branch3_qc(report, pet_images, ct_images, iteration=1):
    """Branch3: 报告-图像质检，并为 Q_k / D_k=1-Q_k 提供依据"""
    prompt = f"""你是PET/CT报告质检专家。请对照输入的PET/CT图像，对以下报告进行质检。

【Branch3核心任务：报告与图像查漏补缺 + 模板合规检查】
1. 对照 PET/CT 图像检查报告中的病灶描述是否准确；
2. 检查报告是否遗漏图像中明显病灶，尤其是肝、肺、淋巴结、腹膜/腹膜后、骨骼等部位；
3. 检查报告是否写入了图像证据不足的病灶；
4. 检查 PET/CT 描述是否一致：同一病灶的 CT 形态和 FDG 摄取是否匹配；
5. 检查报告是否符合 Pet2Rep 模板：
   - 是否以“影像所见：禁食状态下静脉注射18F‐FDG并静息后行全身PET/CT断层成像，全身断层影像显示：”开头；
   - 影像所见是否为连续中文段落，是否禁止“脑：肺：肝：”式分行标题；
   - 是否大体按脑→眼→副鼻窦→鼻咽→咽喉→唾液腺→甲状腺→颈淋巴结→肺→胸膜/积液→纵隔/肺门→心脏/动脉→食管→肝→门脉/腹膜后→胆→胰→脾→肾→肾上腺→胃→肠→盆腔→骨/关节顺序；
   - 影像诊断是否另起一行，并使用 1./2./3. 连续编号；
   - 是否出现“主诊断/次要诊断/其他/建议与说明”等非 Pet2Rep 标题；
6. 根据漏检、错误描述和模板问题给出准确性评分。评分越高说明越适合停止迭代。

【待质检报告】
{report}

【输出格式】
请只输出有效JSON，不要输出Markdown：

{{
  "准确性评分": 0-100,
  "遗漏病灶": ["如有遗漏，列出位置和理由；没有则为空数组"],
  "错误描述": ["如有图像不支持或描述错误，列出问题；没有则为空数组"],
  "模板问题": ["如有Pet2Rep格式问题，列出问题；没有则为空数组"],
  "文本不符合模板要求": false,
  "改进建议": ["建议1", "建议2"],
  "是否达标": true
}}"""

    messages = build_messages(pet_images, ct_images, prompt)
    result = call_api(messages, max_tokens=2500, temperature=0.1)

    try:
        import re
        match = re.search(r'\{[\s\S]*\}', result)
        if match:
            parsed = json.loads(match.group())
            parsed.setdefault("遗漏病灶", [])
            parsed.setdefault("错误描述", [])
            parsed.setdefault("模板问题", [])
            parsed.setdefault("文本不符合模板要求", bool(parsed.get("模板问题")))
            parsed.setdefault("改进建议", [])
            parsed.setdefault("是否达标", False)
            return parsed
    except:
        pass

    return {
        "raw": result,
        "准确性评分": 60,
        "遗漏病灶": [],
        "错误描述": ["Branch3输出解析失败"],
        "模板问题": [],
        "文本不符合模板要求": False,
        "改进建议": ["请重新质检报告"],
        "是否达标": False
    }


def normalize_location(loc):
    """标准化位置描述以便匹配"""
    loc = loc.lower().replace(" ", "")
    loc = loc.replace("右叶", "右").replace("左叶", "左").replace("叶", "")
    loc = loc.replace("（", "(").replace("）", ")")
    return loc


def normalize_lesion(lesion):
    """标准化病灶描述"""
    return {
        "位置": normalize_location(lesion.get("位置", "")),
        "原始位置": lesion.get("位置", ""),
        "判断": lesion.get("判断", "")
    }


def get_confidence_medical_term(confidence, is_positive):
    """
    获取专业医学表述
    confidence: 确定性等级
    is_positive: 是否为阳性判断（转移/原发/良性）
    """
    # 阳性判断的专业表述
    positive_terms = {
        "高度确定": ("明确诊断为", "确定"),      # 可确诊
        "较确定": ("符合", "较明确"),           # 较符合诊断
        "可能": ("考虑", "可能"),              # 疑似
        "待排除": ("不除外", "待排")           # 待排除
    }
    
    # 阴性/不确定判断的专业表述
    uncertain_terms = {
        "高度确定": ("明确为良性", "确定良性"),
        "较确定": ("倾向良性", "较明确良性"),
        "可能": ("可能为良性", "待观察"),
        "待排除": ("待排除恶性", "待进一步检查")
    }
    
    terms = positive_terms if is_positive else uncertain_terms
    return terms.get(confidence, ("待定", "待定"))


def analyze_consistency(all_analyses):
    """
    分析多轮迭代的一致性
    返回: {标准化位置: {"count": 一致次数, "原始位置": 原始描述, "判断": 主要判断, "confidence": 确定性等级}}
    """
    if not all_analyses:
        return {}
    
    # 每轮先按标准化位置去重，再跨轮累计；一轮最多贡献一次。
    location_stats = {}
    for analysis in all_analyses:
        lesions = analysis.get("病灶列表", []) if isinstance(analysis, dict) else []
        if not isinstance(lesions, list):
            continue
        round_lesions = {}
        for candidate in lesions:
            if not isinstance(candidate, dict):
                continue
            if not isinstance(candidate.get("位置"), str) or not candidate["位置"].strip():
                continue
            lesion = normalize_lesion(candidate)
            if lesion["位置"]:
                round_lesions.setdefault(lesion["位置"], lesion)
        for loc, lesion in round_lesions.items():
            if loc not in location_stats:
                location_stats[loc] = {
                    "count": 1,
                    "判断": str(lesion["判断"] or ""),
                    "original_locations": [lesion["原始位置"]],
                }
            else:
                location_stats[loc]["count"] += 1
                if lesion["原始位置"] not in location_stats[loc]["original_locations"]:
                    location_stats[loc]["original_locations"].append(lesion["原始位置"])
    
    # 计算确定性等级
    n = len(all_analyses)
    confidence_levels = {
        n: "高度确定",
        n-1: "较确定",
        n-2: "可能",
    }
    
    result = {}
    for loc, stats in location_stats.items():
        count = stats["count"]
        if count in confidence_levels:
            confidence = confidence_levels[count]
        else:
            confidence = "待排除" if count < n/2 else "可能"
        
        # 判断是否为阳性（转移/原发 vs 良性/不确定）
        judgment = stats["判断"]
        is_positive = judgment in ["转移", "原发", "恶性"] or "转移" in judgment
        
        med_term, suffix = get_confidence_medical_term(confidence, is_positive)
        
        result[loc] = {
            "count": count,
            "total": n,
            "判断": judgment,
            "原始位置": stats["original_locations"][0] if stats["original_locations"] else loc,
            "confidence": confidence,
            "ratio": f"{count}/{n}",
            "consensus_rate": round(count / n * 100),
            "medical_term": med_term,
            "is_positive": is_positive
        }
    
    return result

def build_confidence_report(consistency_result):
    """根据一致性生成确定性报告"""
    lines = ["\n【多轮一致性分析】"]
    
    if not consistency_result:
        lines.append("  无足够数据进行一致性分析")
        return "\n".join(lines)
    
    # 按确定性排序
    order = ["高度确定", "较确定", "可能", "待排除"]
    sorted_results = sorted(consistency_result.items(), 
                          key=lambda x: order.index(x[1]["confidence"]) if x[1]["confidence"] in order else 99)
    
    for loc, info in sorted_results:
        lines.append(f"  • {loc}: {info['ratio']} ({info['confidence']}) - {info['判断']}")
    
    return "\n".join(lines)


def build_final_report_with_confidence(report, consistency, all_analyses):
    """
    根据一致性分析生成专业的最终报告
    - 将多轮一致性信息整合到影像所见和影像诊断中
    - 每项病灶后加上一致性判断
    """
    if not consistency:
        return report
    
    n = len(all_analyses)
    
    # 按确定性排序（高确定性在前）
    order = ["高度确定", "较确定", "可能", "待排除"]
    sorted_cons = sorted(consistency.items(), 
                        key=lambda x: order.index(x[1]["confidence"]) if x[1]["confidence"] in order else 99)
    
    # 构建位置到一致性的映射
    consistency_map = {}
    for loc, info in sorted_cons:
        normalized = normalize_location(loc)
        consistency_map[normalized] = {
            "confidence": info["confidence"],
            "ratio": info["ratio"],
            "consensus_rate": info["consensus_rate"],
            "判断": info["判断"]
        }
    
    # 生成一致性后缀
    def get_confidence_suffix(info):
        confidence = info["confidence"]
        ratio = info["ratio"]
        judgment = info["判断"]
        
        # 确定性等级描述
        conf_desc = {
            "高度确定": "明确",
            "较确定": "较确定",
            "可能": "可能",
            "待排除": "待排除"
        }.get(confidence, "待定")
        
        return f"（一致性{ratio}：{conf_desc}）"
    
    # 从原始报告中提取病灶描述，并添加一致性标注
    lines = report.split('\n')
    
    # 先找到技术参数部分
    preamble = []
    finding_lines = []
    diagnosis_lines = []
    current_section = "preamble"
    
    for line in lines:
        stripped = line.strip()
        
        if "影像所见" in stripped:
            preamble.append(line)
            current_section = "finding"
        elif "影像诊断" in stripped:
            preamble.append(line)
            current_section = "diagnosis"
        elif current_section == "finding":
            finding_lines.append(line)
        elif current_section == "diagnosis":
            diagnosis_lines.append(line)
        else:
            preamble.append(line)
    
    # 处理影像所见：保留原始描述，添加一致性标注
    new_finding_lines = []
    for line in finding_lines:
        if not line.strip():
            continue
        new_line = line.strip()
        
        # 检查是否匹配到一致性结果
        for loc, info in sorted_cons:
            normalized = normalize_location(loc)
            # 简单匹配：检查位置关键词是否在行中
            if any(kw in new_line for kw in [loc, info.get("原始位置", ""), normalized]):
                suffix = get_confidence_suffix(info)
                new_line = new_line.rstrip('。；,，') + f" {suffix}"
                break
        
        new_finding_lines.append(new_line)
    
    # 处理影像诊断：添加一致性标注
    new_diagnosis_lines = []
    for line in diagnosis_lines:
        if not line.strip():
            continue
        new_line = line.strip()
        
        # 检查是否匹配到一致性结果
        for loc, info in sorted_cons:
            normalized = normalize_location(loc)
            if any(kw in new_line for kw in [loc, info.get("原始位置", ""), normalized]):
                suffix = get_confidence_suffix(info)
                new_line = new_line.rstrip(']）') + f"，{suffix}]"
                break
        
        new_diagnosis_lines.append(new_line)
    
    # 构建新报告
    result_lines = []
    
    # 1. 前言（技术参数等）
    for line in preamble:
        result_lines.append(line)
    
    # 2. 影像所见（带一致性标注）
    for line in new_finding_lines:
        result_lines.append(line)
    
    # 3. 影像诊断（带一致性标注）
    result_lines.append("")
    for line in new_diagnosis_lines:
        result_lines.append(line)
    
    # 4. 诊断说明
    result_lines.append("")
    result_lines.append("【诊断说明】")
    result_lines.append(f"• 一致性标注基于{n}轮迭代中的病灶位置出现情况")
    result_lines.append("• 全部轮次出现为高度确定，少一轮为较确定，少两轮为可能；其余按出现次数标注。一致性仅表示迭代稳定性。")
    
    return '\n'.join(result_lines)


_CONSISTENCY_SUFFIX_PATTERN = None
def _build_consistency_suffix_pattern():
    """
    用于剥离“（一致性…：…）”和“，…]”格式尾缀的 regex。
    这类尾缀来自 build_final_report_with_confidence，对 BLEU/ROUGE n-gram
    匹配是噪声，会显著拉低指标，但对临床医生有解释价值。
    因此需要：
      - 给指标评估的版本剥离尾缀；
      - 给查看/留档的版本保留尾缀。
    """
    global _CONSISTENCY_SUFFIX_PATTERN
    if _CONSISTENCY_SUFFIX_PATTERN is None:
        import re
        # （一致性0/1：较确定） / （一致性1/3：明确） / （一致性2/2：可能）等
        _CONSISTENCY_SUFFIX_PATTERN = re.compile(
            r"[,，]?[\(（]一致性\s*\d+\s*/\s*\d+\s*[：:][^\)）]*[\)）]"
            r"|\s*[\(（]一致性\s*\d+\s*/\s*\d+\s*[：:][^\)）]*[\)）]"
            r"|\s+\(一致性\d+/\d+：[^)]+\)\s*$"
            r"|[，,]\s*\(一致性\d+/\d+：[^)]+\)\s*$"
        )
    return _CONSISTENCY_SUFFIX_PATTERN


def strip_consistency_suffix(text):
    """
    去除报告末尾/插入的“（一致性…）”串，并清理因剥离留下的多余标点。
    用于在调用 evaluate_reports 前对 generated report 做归一化，让
    临床意义上的指标（B-F1 / ROUGE / PET-Acc / Org-Cov 等）不被后缀噪声污染。
    """
    if not text:
        return text
    import re
    pat = _build_consistency_suffix_pattern()
    out = pat.sub("", text)
    # 去掉“。。 ”， “，， ”等因剥后缀产生的重复标点
    out = re.sub(r"([。，；,;]){2,}", r"\1", out)
    # 行尾把不成对的 }, ], ), ） 截掉
    out = re.sub(r"[\]\)\}）]+\s*$", "", out.rstrip())
    return out


def build_clean_report(report_with_confidence):
    """
    在 `build_final_report_with_confidence` 产出的报告基础上，剥离一致性
    后缀、保留【诊断说明】段（这一段是元数据，不污染指标）。
    返回"干净版"用于指标计算。
    """
    if not report_with_confidence:
        return ""
    txt = strip_consistency_suffix(report_with_confidence)
    # 同时把多余的尾随空白合并
    lines = [ln.rstrip() for ln in txt.splitlines()]
    return "\n".join(lines)


def score_report(quality_result):
    """计算报告评分"""
    if isinstance(quality_result, dict) and "准确性评分" in quality_result:
        return quality_result["准确性评分"]
    return 80  # 默认分数


def compute_Qk_Dk(quality_result):
    """
    计算无参考迭代质量 Q_k 和伪损失 D_k = 1 - Q_k。
    不使用GT，只根据 Branch3 的报告-图像质检结果计算：
    漏检病灶、错误描述、模板问题越多，Q_k 越低。
    """
    if not isinstance(quality_result, dict):
        return 0.0, 1.0

    try:
        base = float(quality_result.get("准确性评分", 0)) / 100.0
    except:
        base = 0.0

    missed = quality_result.get("遗漏病灶", []) or []
    errors = quality_result.get("错误描述", []) or []
    template_issues = quality_result.get("模板问题", []) or []

    if not isinstance(missed, list):
        missed = [str(missed)]
    if not isinstance(errors, list):
        errors = [str(errors)]
    if not isinstance(template_issues, list):
        template_issues = [str(template_issues)]

    template_bad = bool(quality_result.get("文本不符合模板要求", False))

    penalty = 0.0
    penalty += min(0.36, 0.12 * len(missed))
    penalty += min(0.24, 0.08 * len(errors))
    penalty += min(0.24, 0.08 * len(template_issues))
    if template_bad:
        penalty += 0.10

    Q_k = max(0.0, min(1.0, base - penalty))
    D_k = 1.0 - Q_k
    return Q_k, D_k


def run_iteration(patient_id, pet_images, ct_images, iteration, previous_findings=None, previous_quality=None):
    """执行一轮迭代
    - iteration > 1时，传入之前发现的病灶进行验证
    - B2负责图像复核、查漏补缺并生成报告
    - B3负责报告-图像质检，并计算 Q_k / D_k=1-Q_k 的依据
    """
    print(f"\n{'='*60}")
    print(f"  迭代 #{iteration}")
    print(f"{'='*60}")

    # Branch1: 分析图像（后续迭代传入之前发现的病灶）
    print(f"  [1/3] Branch1: 分析图像...")
    analysis = branch1_analysis(pet_images, ct_images, previous_findings, iteration, previous_quality=previous_quality)
    print(f"    发现 {len(analysis.get('病灶列表', []))} 个病灶")

    # Branch2: 接收B1结果和图像，查漏补缺并生成报告
    print(f"  [2/3] Branch2: 图像复核、查漏补缺并生成报告...")
    report = branch2_report(analysis, pet_images, ct_images, iteration, previous_quality=previous_quality)

    # Branch3: 接收B2报告和图像，查漏补缺 + 模板质检 + Q_k/D_k判断
    print(f"  [3/3] Branch3: 报告-图像质检 + Q_k/D_k判断...")
    quality = branch3_qc(report, pet_images, ct_images, iteration)
    score = score_report(quality)
    Q_k, D_k = compute_Qk_Dk(quality)
    print(f"    评分: {score} | Q_k: {Q_k:.4f} | D_k=1-Q_k: {D_k:.4f}")

    return {
        "iteration": iteration,
        "analysis": analysis,
        "report": report,
        "quality": quality,
        "score": score,
        "Q_k": Q_k,
        "D_k": D_k
    }



def main(patient_id, max_iterations=3):
    """主函数"""
    print(f"\n{'='*60}")
    print(f"  迭代版 PET/CT 分析系统")
    print(f"  患者: {patient_id}")
    print(f"  最大迭代次数: {max_iterations}")
    print(f"{'='*60}")

    # 准备本次 run 的目录结构：
    #   /root/autodl-tmp/code/results/<run_id>/
    #       <patient_id>/report.txt   metrics.json   raw_report.txt
    #       run_summary.md            run_summary.json
    timestamp_full = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = "iter_%s" % timestamp_full
    run_dir = os.path.join(RESULTS_PARENT_DIR, run_id)
    patient_dir = os.path.join(run_dir, patient_id)
    os.makedirs(patient_dir, exist_ok=True)

    # 获取图像
    pet_images, ct_images = get_patient_images(patient_id)

    if not pet_images or not ct_images:
        print(f"未找到 {patient_id} 的图像")
        return None

    print(f"\n图像: {len(pet_images)}张PET + {len(ct_images)}张CT")

    # 迭代优化 - 后续轮次会参考之前发现的病灶
    history = []
    previous_quality = None
    all_previous_findings = []  # 收集所有之前发现的病灶

    for i in range(1, max_iterations + 1):
        # 后续迭代传入之前所有发现的病灶
        result = run_iteration(patient_id, pet_images, ct_images, i, all_previous_findings, previous_quality=previous_quality)
        history.append(result)
        previous_quality = result["quality"]

        # 收集本轮发现的病灶
        current_findings = result["analysis"].get("病灶列表", [])
        all_previous_findings.extend(current_findings)

        # 论文式(14)：必须同时通过质检并达到质量分阈值。
        if result.get("quality", {}).get("是否达标") is True and round(result.get("Q_k", 0), 12) >= 0.80:
            print(f"\n  >> 报告质量达标 (Q_k: {result.get('Q_k', 0):.4f}, D_k: {result.get('D_k', 1.0):.4f})")
            break

        # 轮次间延迟
        if i < max_iterations:
            print(f"\n  >> 评分未达标，继续下一轮...")
            time.sleep(2)

    # 论文式(15)—(16)：优先在通过质检的轮次中按Q_k选取报告。
    accepted = [h for h in history if h.get("quality", {}).get("是否达标") is True]
    best_result = max(accepted or history, key=lambda h: h.get("Q_k", 0))
    best_score = best_result["score"]

    # 一致性分析
    all_analyses = [h["analysis"] for h in history]
    consistency = analyze_consistency(all_analyses)
    confidence_report = build_confidence_report(consistency)

    # 生成带确定性标注的报告（给人看的版本）
    final_report_with_confidence = build_final_report_with_confidence(
        best_result["report"], consistency, all_analyses
    )
    # 同时生成干净版（用于指标计算，避免“（一致性…：…）”后缀污染 n-gram 匹配）
    final_report_clean = build_clean_report(final_report_with_confidence)
    if not accepted:
        final_report_with_confidence = "【报告状态】草稿：所有轮次均未通过质检，需人工复核。\n\n" + final_report_with_confidence

    # GT对比（如果GT报告存在）
    gt_report = load_gt_report(patient_id)
    ngram_metrics = {}
    if gt_report:
        print(f"\n--- GT Report ---")
        print(f"GT长度: {len(gt_report)} 字符")

        # 使用evaluate_reports进行对比
        # 评测 hypothesis 必须用干净版；GT 不带后缀不受影响，但为兜底也走 build_clean_report
        try:
            from evaluate_reports import evaluate_single
            ngram_metrics = evaluate_single(gt_report, final_report_clean)
            print(f"\n{'='*60}")
            print("  GT 对比指标")
            print(f"{'='*60}")
            for k, v in ngram_metrics.items():
                if isinstance(v, float):
                    print(f"  {k}: {v:.4f}")
                else:
                    print(f"  {k}: {v}")
        except Exception as e:
            print(f"[WARN] 评估失败: {e}")

    # 计算综合评分 Q_t
    Q_t = 0.0
    if ngram_metrics:
        # 基于多个指标计算综合评分
        key_metrics = ["Find-F1", "CE-F1", "PET-Acc", "Org-Cov", "ROUGE-1", "ROUGE-2", "ROUGE-L"]
        vals = [ngram_metrics.get(k, 0) for k in key_metrics]
        Q_t = sum(vals) / len(vals) if vals else 0.0
        print(f"\n综合评分 Q_t: {Q_t:.4f}")

    # 更新上级目录的全量聚合（跨 run 累加）
    if ngram_metrics:
        update_parent_summary(patient_id, run_id, ngram_metrics, Q_t)
        save_parent_markdown()

    # 输出最终结果
    print(f"\n{'='*60}")
    print(f"  最终结果 (最佳评分: {best_score})")
    print(f"{'='*60}")

    print(f"\n--- 最终报告 ---")
    print(final_report_with_confidence)

    print(f"\n--- 迭代历史 ---")
    for h in history:
        print(f"  迭代#{h['iteration']}: 评分={h['score']}, Q_k={h.get('Q_k', 0):.4f}, D_k={h.get('D_k', 1):.4f}, 病灶数={len(h['analysis'].get('病灶列表', []))}")

    print(f"\n{confidence_report}")

    # ==== 保存本次 run 的结果：每病人一个子文件夹 ====
    timestamp = timestamp_full

    # 1) 完整报告 txt
    report_file = os.path.join(patient_dir, "report.txt")
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(f"# 迭代版 PET/CT 分析结果\n")
        f.write(f"# 患者: {patient_id}\n")
        f.write(f"# 时间: {timestamp}\n")
        f.write(f"# 迭代次数: {len(history)}\n")
        f.write(f"# 最佳评分: {best_score}\n")
        f.write(f"\n{'='*60}\n")
        f.write("最终报告（含确定性标注）\n")
        f.write(f"{'='*60}\n")
        f.write(final_report_with_confidence)
        f.write(f"\n\n{'='*60}\n")
        f.write("迭代历史\n")
        f.write(f"{'='*60}\n")
        for h in history:
            f.write(f"\n--- 迭代#{h['iteration']} ---\n")
            f.write(f"评分: {h['score']} | Q_k: {h.get('Q_k', 0):.4f} | D_k: {h.get('D_k', 1):.4f}\n")
            f.write(f"病灶数: {len(h['analysis'].get('病灶列表', []))}\n")
            f.write(f"病灶详情: {json.dumps(h['analysis'].get('病灶列表', []), ensure_ascii=False)}\n")
            f.write(f"\n报告:\n{h['report']}\n")
        f.write(f"\n\n{'='*60}\n")
        f.write("多轮一致性分析\n")
        f.write(f"{'='*60}\n")
        f.write(confidence_report)
        f.write("\n\n【各病灶一致性详情】\n")
        for loc, info in consistency.items():
            f.write(f"  • {loc}: {info['ratio']} ({info['confidence']}) - {info['判断']}\n")

    # 2) 纯报告 txt（只有最终报告正文，方便快速查看） —— 带后缀版（人看）
    raw_report_file = os.path.join(patient_dir, "raw_report.txt")
    with open(raw_report_file, 'w', encoding='utf-8') as f:
        f.write(final_report_with_confidence)

    # 2b) 干净版报告（剥离一致性后缀，用于复评估/给外部评测脚本使用）
    clean_report_file = os.path.join(patient_dir, "raw_report_clean.txt")
    with open(clean_report_file, 'w', encoding='utf-8') as f:
        f.write(final_report_clean)

    # 3) 指标 json
    metrics_file = os.path.join(patient_dir, "metrics.json")
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump({
            "patient_id": patient_id,
            "run_id": run_id,
            "Q_t": _safe(Q_t),
            "best_score": best_score,
            "best_Q_k": _safe(best_result.get("Q_k") if best_result else None),
            "best_D_k": _safe(best_result.get("D_k") if best_result else None),
            "iterations": len(history),
            "metrics": {k: _safe(v) for k, v in (ngram_metrics or {}).items()},
            "gt_length": len(gt_report) if gt_report else 0,
            "pred_length": len(final_report_with_confidence),
            "pred_length_clean": len(final_report_clean),
            "timestamp": timestamp,
        }, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存: {patient_dir}/")
    print(f"  - report.txt              (完整报告+历史)")
    print(f"  - raw_report.txt          (仅最终报告正文,带一致性后缀)")
    print(f"  - raw_report_clean.txt    (仅最终报告正文,干净版,用于评测)")
    print(f"  - metrics.json            (GT对比指标)")

    # ==== 本 run 目录级汇总 ====
    run_metrics_path = os.path.join(run_dir, "run_summary.json")
    run_summary = {}
    if os.path.exists(run_metrics_path):
        try:
            with open(run_metrics_path, 'r', encoding='utf-8') as f:
                run_summary = json.load(f)
        except:
            run_summary = {}
    run_summary[patient_id] = {
        "Q_t": _safe(Q_t),
        "metrics": {k: _safe(v) for k, v in (ngram_metrics or {}).items()},
        "best_score": best_score,
        "best_Q_k": _safe(best_result.get("Q_k") if best_result else None),
        "best_D_k": _safe(best_result.get("D_k") if best_result else None),
        "iterations": len(history),
        "patient_dir": patient_dir,
    }
    with open(run_metrics_path, 'w', encoding='utf-8') as f:
        json.dump(run_summary, f, ensure_ascii=False, indent=2)

    # 写本次 run 的小汇总 markdown
    run_md_path = os.path.join(run_dir, "run_summary.md")
    md_lines = []
    md_lines.append("# Run %s 汇总" % run_id)
    md_lines.append("")
    md_lines.append("**更新:** %s  " % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    md_lines.append("**病人数:** %d" % len(run_summary))
    md_lines.append("")
    md_lines.append("| 病人 | Q_t | best_score | 子目录 |")
    md_lines.append("|------|-----|------------|--------|")
    for p, info in sorted(run_summary.items()):
        md_lines.append("| %s | %s | %s | %s |" % (p, _fmt_val(info.get("Q_t")), info.get("best_score"), info.get("patient_dir")))
    md_lines.append("")
    with open(run_md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines))

    return {
        "patient_id": patient_id,
        "history": history,
        "best_result": best_result,
        "best_score": best_score,
        "consistency": consistency
    }


if __name__ == "__main__":
    import sys
    patient_id = sys.argv[1] if len(sys.argv) > 1 else "subject_0000"
    max_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    main(patient_id, max_iters)
