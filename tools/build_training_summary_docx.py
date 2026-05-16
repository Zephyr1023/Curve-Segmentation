from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(r"D:\图表数字化\曲线提取\mamba3改进版")
OUT = ROOT / "曲线提取模型训练迭代总结报告.docx"


ACCENT = RGBColor(31, 78, 121)
MUTED = RGBColor(89, 89, 89)
LIGHT_BLUE = "D9EAF7"
LIGHT_GRAY = "F2F2F2"
LIGHT_GREEN = "E2F0D9"
LIGHT_YELLOW = "FFF2CC"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=90, start=110, bottom=90, end=110) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in {"top": top, "start": start, "bottom": bottom, "end": end}.items():
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_cell_width(cell, width_dxa: int) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_dxa))
    tc_w.set(qn("w:type"), "dxa")


def set_table_widths(table, widths_dxa) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths_dxa)))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_layout = tbl_pr.find(qn("w:tblLayout"))
    if tbl_layout is None:
        tbl_layout = OxmlElement("w:tblLayout")
        tbl_pr.append(tbl_layout)
    tbl_layout.set(qn("w:type"), "fixed")
    grid = tbl.tblGrid
    if grid is None:
        grid = OxmlElement("w:tblGrid")
        tbl.insert(0, grid)
    for child in list(grid):
        grid.remove(child)
    for w in widths_dxa:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(w))
        grid.append(col)
    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            set_cell_width(cell, widths_dxa[idx])
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_run_font(run, size=None, bold=None, color=None, font="Microsoft YaHei") -> None:
    run.font.name = font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr)
    run._r.append(fld_char2)
    set_run_font(run, size=9, color=MUTED)


def style_doc(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11)
    sec.top_margin = Inches(0.75)
    sec.bottom_margin = Inches(0.75)
    sec.left_margin = Inches(0.82)
    sec.right_margin = Inches(0.82)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.12
    normal.paragraph_format.space_after = Pt(5)

    for name, size, before, after in [
        ("Heading 1", 16, 12, 6),
        ("Heading 2", 13, 9, 4),
        ("Heading 3", 11, 6, 3),
    ]:
        st = styles[name]
        st.font.name = "Microsoft YaHei"
        st._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = ACCENT
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)

    title = styles["Title"]
    title.font.name = "Microsoft YaHei"
    title._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    title.font.size = Pt(22)
    title.font.bold = True
    title.font.color.rgb = ACCENT

    subtitle = styles["Subtitle"]
    subtitle.font.name = "Microsoft YaHei"
    subtitle._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    subtitle.font.size = Pt(11)
    subtitle.font.color.rgb = MUTED

    header = sec.header.paragraphs[0]
    header.text = "曲线提取模型训练迭代总结"
    header.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for r in header.runs:
        set_run_font(r, size=8.5, color=MUTED)
    footer = sec.footer.paragraphs[0]
    add_page_number(footer)


def add_paragraph(doc: Document, text: str, style=None, bold_lead: str | None = None):
    p = doc.add_paragraph(style=style)
    if bold_lead and text.startswith(bold_lead):
        r = p.add_run(bold_lead)
        set_run_font(r, bold=True)
        rest = text[len(bold_lead):]
        if rest:
            r2 = p.add_run(rest)
            set_run_font(r2)
    else:
        r = p.add_run(text)
        set_run_font(r)
    return p


def add_bullets(doc: Document, items, level=0) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.left_indent = Cm(0.65 + level * 0.5)
        p.paragraph_format.first_line_indent = Cm(-0.25)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(item)
        set_run_font(r)


def add_numbered(doc: Document, items) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.left_indent = Cm(0.7)
        p.paragraph_format.first_line_indent = Cm(-0.25)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(item)
        set_run_font(r)


def add_table(doc: Document, headers, rows, widths, title=None, header_fill=LIGHT_BLUE):
    if title:
        p = doc.add_paragraph()
        r = p.add_run(title)
        set_run_font(r, size=10.5, bold=True, color=ACCENT)
        p.paragraph_format.space_after = Pt(3)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        set_run_font(r, size=9.2, bold=True)
        set_cell_shading(hdr[i], header_fill)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if len(str(val)) > 12 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            set_run_font(r, size=8.7)
    set_table_widths(table, widths)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_callout(doc: Document, title: str, body: str, fill=LIGHT_YELLOW) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    cell = table.cell(0, 0)
    set_cell_shading(cell, fill)
    set_cell_margins(cell, top=140, bottom=140, start=160, end=160)
    p = cell.paragraphs[0]
    r = p.add_run(title)
    set_run_font(r, bold=True, color=ACCENT)
    p2 = cell.add_paragraph()
    r2 = p2.add_run(body)
    set_run_font(r2, size=9.5)
    set_table_widths(table, [9360])
    doc.add_paragraph()


def build_doc() -> None:
    doc = Document()
    style_doc(doc)

    p = doc.add_paragraph(style="Title")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run("化学谱图曲线提取模型训练迭代总结报告")
    set_run_font(r, size=22, bold=True, color=ACCENT)

    p = doc.add_paragraph(style="Subtitle")
    r = p.add_run("从首次训练到 PolyStrokeGraph v10 短程几何保真微调的全过程复盘")
    set_run_font(r, size=11, color=MUTED)

    add_table(
        doc,
        ["项目项", "当前记录"],
        [
            ["任务目标", "从论文谱图/化学曲线图中识别每条曲线，并输出有序 polyline 坐标"],
            ["真实标注", "LabelMe：curve_id polyline；有图例时 legend_id rectangle 与曲线编号对应"],
            ["数据规模", "当前全量 split 中 train 约 1039 张、val 约 99 张；另有合成曲线生成器补充数据"],
            ["外部模块", "YOLO 刻度/文本检测与 OCR 轴校准保留为最终坐标换算验证模块，训练阶段未开启"],
            ["当前强基线", "v9 blend 短程微调 best_coordinate_score：coordinate_score=0.7074，trajectory_score=1.9048"],
        ],
        [1900, 7460],
        title="文档元信息",
    )

    add_callout(
        doc,
        "执行摘要",
        "项目从最初 Mamba3 查询分割模型起步，经历了标签适配、评估指标重构、集群训练排错、"
        "PolyStrokeGraph v2 新结构验证、query_component 推理重构和 v9/v10 短程微调。最重要的结论是："
        "当前瓶颈不再是训练能否跑通，而是“曲线数量校准”和“有序坐标几何精度”之间存在明显冲突。"
        "v9 已经小幅超过 v4 强基线，但距离 85% 级别仍需要模型结构、数据质量与后处理策略共同升级。",
        fill=LIGHT_GREEN,
    )

    doc.add_heading("一、项目任务与数据/训练设置", level=1)
    add_paragraph(
        doc,
        "本项目的核心任务不是普通语义分割，而是实例级、顺序敏感的曲线数字化：模型需要识别每条曲线，"
        "并输出从起点到终点的有序 polyline 坐标。该目标比单纯预测曲线像素更严格，因为曲线数量、实例分离、"
        "端点定位、路径顺序和点级坐标误差都会影响最终数字化结果。"
    )
    add_bullets(
        doc,
        [
            "标注体系：无图例图像中曲线统一标为 curve_id；有图例图像中 curve_id 与 legend_id 编号一一对应，legend 使用 rectangle 框出。",
            "训练阶段只使用当前已有标注，即曲线 polyline 和可选图例 rectangle；未标注的 layering、style、grid suppression、EFD 等头均不应作为监督主线。",
            "YOLO 刻度模型输出包含 x mark、y mark 点，以及 x text、y text 矩形；该模块更适合放到最终轴校准和真实坐标换算验证阶段。",
            "由于不同人工 polyline 标注密度不一致，评估必须基于重采样曲线点、Chamfer/MAE/RMSE、容差 F1 和曲线级成功率，而不能只看像素 Dice 或训练 loss。",
        ],
    )

    doc.add_heading("二、核心评估指标含义与作用", level=1)
    add_paragraph(
        doc,
        "后续训练中使用的指标可以分为五类：坐标精度、轨迹/实例质量、中心线像素质量、数量校准、诊断指标。"
        "其中最终论文和模型选择应优先看坐标与实例指标，而不是单独看 val_loss。"
    )

    add_table(
        doc,
        ["指标类别", "代表指标", "具体含义", "主要作用"],
        [
            ["坐标精度", "centerline_mae_px / rmse_px", "匹配后的预测 polyline 与 GT 重采样点之间的平均绝对误差/均方根误差，单位为 resized 图像像素。", "反映最终坐标偏差；越低越好。"],
            ["坐标精度", "centerline_chamfer_px", "预测点集到 GT 点集、GT 点集到预测点集的双向最近邻距离平均。", "适合标注点密度不一致的曲线；越低越好。"],
            ["点级准确率", "centerline_point_acc_2/3/5/8px", "匹配曲线上采样点落在 GT 曲线 2、3、5、8 像素容差内的比例。", "衡量细粒度坐标点命中率；越高越好。"],
            ["曲线级成功", "centerline_success_rate_3/5px", "一条预测曲线与 GT 匹配后，平均点误差小于阈值的曲线比例。", "比点级准确率更接近“这条曲线是否可用”。"],
            ["严格成功", "centerline_strict_success_rate_3/5px", "在普通 success 基础上加入更严格的轨迹/端点/覆盖约束。", "用于顶刊级报告中给出保守可信的成功率。"],
            ["实例质量", "centerline_instance_f1_5px", "以 5px 容差判断实例级曲线匹配的 F1。", "衡量是否正确分离每条曲线；越高越好。"],
            ["提取质量", "extract_success_3/5px", "预测曲线整体提取成功比例，通常更偏向图像/实例级可用性判断。", "用于快速比较推理策略是否有效。"],
            ["中心线像素", "extract_centerline_f1_3/5px", "将曲线栅格化后，在 3/5px 容差下计算中心线 precision、recall、F1。", "评价中心线覆盖与误检，适合辅助诊断。"],
            ["结构连续性", "extract_cldice / connectivity / fragmentation / endpoint_error", "分别描述拓扑连通性、断裂程度和端点错误。", "判断曲线是否断裂、粘连或端点偏移。"],
            ["数量校准", "curve_count_error / pred_curve_count / gt_curve_count", "预测曲线数量与真实曲线数量的误差。", "辅助控制过检/漏检，但不能牺牲坐标精度。"],
            ["综合选择", "coordinate_score / trajectory_score", "内部综合指标，分别偏重坐标可用性和整体轨迹质量。", "当前最适合保存 best 权重的主指标。"],
            ["调试指标", "debug_*", "例如 score、polyline 分布、centerline area、count expected 等内部状态。", "定位模型是否塌缩、阈值是否过高或计数是否漂移。"],
        ],
        [1500, 2100, 3550, 2210],
        title="表 1  主要指标解释与使用建议",
        header_fill=LIGHT_BLUE,
    )

    doc.add_heading("三、前期阶段：Mamba3 主线适配与首次训练", level=1)
    add_paragraph(
        doc,
        "前期目标是让原始 Mamba3/查询分割模型真正适配当前标注格式，并在集群上稳定训练。"
        "这一阶段最有价值的工作不是得到高精度模型，而是暴露出原始结构和训练目标与“有序曲线坐标输出”之间的错配。"
    )

    add_table(
        doc,
        ["代表训练/节点", "关键结果", "暴露问题"],
        [
            ["早期全量训练（约 46-49 epoch）", "val_loss 约 6.1；extract_success_5px=0；extract_centerline_f1_5px 约 0.14；point_acc_5px 约 0.001；pred_curve_count 可达 9.4，GT 约 4.45。", "中心线/掩码有高召回倾向，但实例级 polyline 坐标几乎不可用。"],
            ["120 epoch 坐标/边界版本", "val_loss 约 14.49；extract_success_5px=0；F1_5px 约 0.0245；pred_curve_count 约 11.76。", "查询数量和打分严重失控，过检明显。"],
            ["60 epoch polyline-first probe", "val_loss 约 4.59；pred_curve_count 约 1.25；chamfer 可达 541px。", "过度压制查询导致漏检，说明单纯调 loss 无法解决。"],
            ["可视化诊断", "不同真实曲线形态下，预测曲线趋向相似的水平形状，端点偏移大。", "模型没有真正学会曲线形状，存在查询退化和几何监督不稳定。"],
        ],
        [2100, 4300, 2960],
        title="表 2  前期代表结果",
        header_fill=LIGHT_GRAY,
    )

    doc.add_heading("前期主要调整", level=2)
    add_numbered(
        doc,
        [
            "标签解析调整：支持 curve_id polyline、legend_id rectangle，并允许无编号 curve_id 作为独立曲线实例参与训练。",
            "禁用无监督标签对应的模块：layering_head、style_head、grid_suppression、EFD 等不再作为主线，以免让模型学习不存在的监督信号。",
            "重新设计评估指标：加入 point_acc_2/3/5/8px、curve_success_rate、严格成功率和 relaxed centerline F1，解决标注点密度不一致导致的评价偏差。",
            "集群训练排错：修正 PBS、conda 环境、CUDA/PyTorch 版本、Albumentations API、GaussNoise 参数、warmup/accumulation 学习率等问题。",
            "轴校准解耦：YOLO/OCR 保留给最终坐标轴换算验证，而不在曲线模型训练阶段开启，避免多任务干扰。",
        ],
    )
    add_callout(
        doc,
        "前期结论",
        "原始 Mamba3 分割思路可以学习部分曲线区域，但无法稳定输出实例级、有序 polyline。"
        "因此后续必须从“曲线坐标轨迹”而非“像素掩码”出发重新组织模型和损失。",
    )

    doc.add_heading("四、中期阶段：PolyStrokeGraph v2 与 query_component 主线形成", level=1)
    add_paragraph(
        doc,
        "中期引入了 PolyStrokeGraph v2：将曲线提取视为轨迹优先的实例预测问题。模型由 stroke-preserving encoder、"
        "dense centerline head、query decoder、quality/count/ranking 头和中心线引导后处理构成。"
        "这一阶段经历了小样本过拟合、centerline-only、query trace、query snap、query component 等多条诊断路径。"
    )

    add_table(
        doc,
        ["阶段节点", "代表结果", "判断"],
        [
            ["PolyStrokeGraph v2 初版", "val_loss 约 1.23；curve_count_error 约 0.37；pred_curve_count 接近 GT；但 point_acc_5px 约 0.004，success_5px 仍接近 0。", "数量接近不等于轨迹正确，预测仍显随机。"],
            ["centerline-guided / snap / trace 快速实验", "dense centerline 能明显学习图像曲线区域，但 query 输出仍需要通过中心线组件约束。", "应把 dense centerline 作为几何先验，而不是仅靠 query 自行学习。"],
            ["query_component 系列", "通过查询 polyline 引导中心线组件提取，显著优于原始 query 输出和 hard assignment。", "形成后续主线：query_component 作为推理抽取策略。"],
            ["v4 两阶段全量训练", "trajectory_score 约 1.8589；coordinate_score 约 0.7011；extract_success_5px 约 0.4867；success_5px 约 0.4374；instance_f1_5px 约 0.497；chamfer 约 80.42px。", "第一次得到可作为强基线的有效模型。"],
        ],
        [2100, 4300, 2960],
        title="表 3  中期代表结果",
        header_fill=LIGHT_BLUE,
    )

    doc.add_heading("中期出现的问题", level=2)
    add_bullets(
        doc,
        [
            "模型开始能提取较接近真实曲线的轨迹，但曲线数量仍偏高：v4 pred_curve_count 约 5.8，而 GT 约 4.45。",
            "单纯强化 count loss 会减少预测曲线数量，但容易压掉有效曲线或破坏几何精度。",
            "hard assignment / 强制一对一查询选择在验证中表现不稳，容易欠检，导致 trajectory_score 和 coordinate_score 下滑。",
            "val_loss 与最终坐标精度不完全一致，不能再用 val_loss 作为主要模型选择标准。",
        ],
    )

    doc.add_heading("中期调整逻辑", level=2)
    add_paragraph(
        doc,
        "中期核心调整是把模型选择指标从 loss 转为 coordinate_score / trajectory_score，并把曲线后处理从简单 top-k "
        "升级为 query_component。这样做的原因是：当前任务最终需要的是每条曲线的有序坐标，像素掩码或分类分数只能作为辅助。"
        "query_component 利用 dense centerline 提供的空间证据，再用 query polyline 约束实例归属，能够显著减少随机轨迹和水平曲线退化。"
    )

    doc.add_heading("五、后期阶段：推理策略扫参、v9 提升与 v10 短程微调", level=1)
    add_paragraph(
        doc,
        "后期工作集中在三个问题上：如何选择正确数量的曲线、如何避免重复/漏检、如何让短程微调改善坐标而不是破坏坐标。"
        "这一阶段最关键的发现是 count/ranking 与 geometry 存在冲突：数量越接近 GT，不一定坐标越准确。"
    )

    add_table(
        doc,
        ["实验", "代表最佳/典型结果", "结论"],
        [
            ["v7 hard assign sweep", "trajectory_score 多在 1.5 左右；pred_curve_count 偏低；chamfer 常明显升高。", "hard assignment 过于保守，容易漏曲线，放弃该方向。"],
            ["v8 query_component soft-count sweep", "最佳 blend_mg0_nms0030_r40：trajectory_score=1.8388；coordinate_score=0.6843；success_5px=0.4326；chamfer=82.24px。", "接近 v4 但未超过；确认 blend+margin0+nms0.030+radius40 是较稳配置。"],
            ["v8 floor/margin=-1", "extract_success_5px 可到 0.52-0.54，但 trajectory_score 约 1.53-1.57，chamfer 175-189px，pred_curve_count 约 3.8-4.0。", "看似成功率高，实则漏检和轨迹误差严重，排除。"],
            ["v9 blend 微调", "最佳 E8：coordinate_score=0.7074；trajectory_score=1.9048；success_5px=0.4510；strict_success_5px=0.3267；instance_f1_5px=0.5070。", "目前最强结果之一，小幅超过 v4。"],
            ["v9 后期退化", "E13：curve_count_error=0.4072，pred_count=4.8967，但 coordinate_score 降至 0.6644，chamfer 升至 118.69px。", "数量变准但几何变坏，说明继续训练 count/rank 是负收益。"],
        ],
        [2100, 4300, 2960],
        title="表 4  后期代表结果",
        header_fill=LIGHT_GREEN,
    )

    add_table(
        doc,
        ["验证点", "coordinate", "trajectory", "success_5px", "strict_5px", "instF1_5px", "chamfer", "count_err", "说明"],
        [
            ["v9 init", "0.6835", "1.8367", "0.4315", "0.3206", "0.4961", "82.19", "0.5111", "v4 权重在 v9 推理配置下的起点"],
            ["v9 E4", "0.7040", "1.8799", "0.4445", "0.3232", "0.4992", "82.57", "0.5027", "坐标和轨迹开始超过强基线"],
            ["v9 E5", "0.7024", "1.8815", "0.4470", "0.3232", "0.5032", "81.85", "0.5097", "chamfer 最优，实例 F1 提升"],
            ["v9 E8", "0.7074", "1.9048", "0.4510", "0.3267", "0.5070", "85.94", "0.4990", "coordinate/trajectory 最优"],
            ["v9 E13", "0.6644", "1.8075", "0.4281", "0.2892", "0.4703", "118.69", "0.4072", "数量更准但轨迹明显退化"],
        ],
        [1000, 1050, 1050, 1050, 1050, 1050, 1050, 1050, 2000],
        title="表 5  v9 关键轮次变化",
        header_fill=LIGHT_YELLOW,
    )

    doc.add_heading("v9 后续修正与 v10 设计", level=2)
    add_paragraph(
        doc,
        "v9 日志还暴露了一个重要实现问题：当基础 LR 设置为 8e-7 时，旧 scheduler 的最小学习率保护会把实际学习率抬到 1e-6。"
        "这意味着后期微调比预期更激进，可能加剧了第 9 轮之后的几何漂移。因此 v10 做了两类调整："
    )
    add_numbered(
        doc,
        [
            "修正 scheduler：最小学习率不再超过用户设置的基础 LR，确保 LR=8e-7 时真正按 8e-7 训练。",
            "改为短程几何保真微调：默认 EPOCHS=8、EARLY_STOP_PATIENCE=3，避免继续训练 count/rank 导致坐标退化。",
            "削弱 count 与 score_rank：只作为很弱的稳定器；同时强化 geom、endpoint、chamfer，使训练目标重新回到有序坐标。",
            "关闭 train augment：短程微调阶段减少数据增强扰动，优先保住已有 v9/v4 几何结构。",
            "继续使用 v8/v9 验证过的推理配置：query_component + blend + margin=0 + nms=0.030 + trace_radius=40。",
        ],
    )

    doc.add_heading("六、总体问题诊断", level=1)
    add_table(
        doc,
        ["问题", "证据", "影响", "已采取策略"],
        [
            ["模型早期不会学真实曲线", "可视化中预测曲线形态相似、偏水平；point_acc 和 success 长期接近 0。", "无法直接用于数字化坐标输出。", "改用 PolyStrokeGraph v2，加入 centerline-guided query 和 query_component。"],
            ["评估指标与任务不一致", "val_loss 下降但坐标指标不升；像素召回高但实例坐标错。", "错误选择模型和调参方向。", "新增 point_acc、success、strict success、Chamfer、instance F1、coordinate_score。"],
            ["曲线数量和几何精度冲突", "v9 E13 count_error 最好，但 coordinate/chamfer 显著变差。", "数量校准不能作为单独主目标。", "降低 count/rank 权重，best_metric 固定为 coordinate_score。"],
            ["hard assignment 不稳", "v7 sweep 中 trajectory/coordinate 明显低于 v4/v9。", "漏检、欠检，损失有效曲线。", "放弃 hard assign，保留 query_component + soft blend count。"],
            ["后期微调漂移", "v9 第 9 轮后 coordinate_score 下降、chamfer 上升。", "长训会破坏已学到的轨迹几何。", "v10 改成短程微调、早停、修正 LR floor。"],
            ["距离 85% 仍有差距", "当前 best success_5px 约 0.45、instance_f1 约 0.51。", "还不能达到一区 top 的稳健泛化要求。", "后续需要数据、结构和后处理共同升级，而非只靠超参。"],
        ],
        [1700, 3000, 2300, 2360],
        title="表 6  关键问题与对应处理",
        header_fill=LIGHT_BLUE,
    )

    doc.add_heading("七、当前最佳权重与推荐使用方式", level=1)
    add_paragraph(
        doc,
        "当前应优先保留并评估 v9 的坐标最佳权重，以及 v10 后续短程微调结果。"
        "不建议使用单纯 best_curve_count_error 权重，因为它可能数量更接近但坐标明显更差。"
    )
    add_table(
        doc,
        ["优先级", "权重/配置", "用途"],
        [
            ["1", "checkpoints_polystrokegraph_v2_a40_query_refine_v9_blend/best_coordinate_score.pth 或 best.pth", "当前坐标主指标最佳；适合做可视化、测试集和论文表格候选。"],
            ["2", "checkpoints_polystrokegraph_v2_a40_query_refine_v9_blend/best_trajectory_score.pth", "轨迹综合质量最佳，通常与 coordinate best 接近。"],
            ["3", "v10 shortgeom 训练输出", "用于验证修正 LR 与短程微调是否能稳定超过 v9 E8。"],
            ["不推荐", "best_curve_count_error.pth", "数量误差较低但可能几何退化；不适合作为最终坐标输出模型。"],
        ],
        [1000, 5200, 3160],
        title="表 7  当前权重选择建议",
        header_fill=LIGHT_GREEN,
    )

    doc.add_heading("八、未来调整计划", level=1)
    add_paragraph(
        doc,
        "要把当前约 45% 曲线级成功率提升到接近 85%，单纯继续调学习率或 epoch 不够。"
        "后续应按“数据审计 - 结构增强 - 推理后处理 - 最终坐标校准”的顺序推进。"
    )

    doc.add_heading("短期计划：锁定强基线", level=2)
    add_numbered(
        doc,
        [
            "完成 v10 训练，并与 v9 E8 指标逐项比较；若 v10 未超过，则保留 v9 best_coordinate_score 作为当前主线。",
            "在独立 test split 上运行相同指标，不再只看 val；输出每张图的可视化 overlay，分类统计失败类型。",
            "对失败样本按类型分组：多曲线重叠、图例遮挡、低对比曲线、坐标轴/文字干扰、虚线/点线、曲线端点缺失。",
        ],
    )

    doc.add_heading("中期计划：提升实例和轨迹", level=2)
    add_numbered(
        doc,
        [
            "数据审计：检查 polyline 是否沿真实曲线中心、点序是否一致、同图多曲线是否遗漏；对标注点密度做统一重采样。",
            "中心线组件增强：用 dense centerline 生成候选图结构，再由 query 选择/排序路径，而不是完全依赖 query 直接回归坐标。",
            "实例感知约束：继续保留弱 instance separation，但避免过强 NMS/assignment；用 soft component ownership 替代 hard assignment。",
            "方向与单调先验：对多数谱图可加入 x 方向单调或局部方向一致性约束，但需允许 Nyquist/复杂谱图例外。",
            "推理策略：保留 query_component，并系统扫描 nms、trace radius、dynamic top-k，但以 coordinate_score 为主指标。",
        ],
    )

    doc.add_heading("长期计划：顶刊级完整系统", level=2)
    add_numbered(
        doc,
        [
            "把 YOLO 刻度检测、OCR 数值识别和曲线像素坐标输出串联，形成从图像到真实轴坐标的完整 pipeline。",
            "建立最终数字化误差指标：轴校准后的物理坐标 MAE/RMSE、相对误差、关键峰/拐点误差，而不只报告图像像素误差。",
            "加入合成-真实域随机化：字体、线宽、噪声、压缩、图例遮挡、网格、点线/虚线、低对比度、多子图布局。",
            "准备可发表基线对比：传统图像处理、语义分割、DETR-like query、当前 PolyStrokeGraph v2/v10、带轴校准的最终系统。",
            "论文主指标建议目标：extract_success_5px 和 centerline_success_rate_5px 至少达到 0.75+，instance_f1_5px 达到 0.80+，独立测试集保持稳定后再冲击 85% 准确率表述。",
        ],
    )

    add_callout(
        doc,
        "最终判断",
        "当前项目已经从“模型不学曲线”推进到“可用强基线 + 明确瓶颈”的阶段。"
        "最重要的下一步不是继续盲目长训，而是用 v10 验证短程几何保真是否稳定，随后通过失败样本分型和组件级路径抽取进一步提高实例级成功率。",
        fill=LIGHT_GREEN,
    )

    doc.add_page_break()
    doc.add_heading("附录：阶段划分速览", level=1)
    add_table(
        doc,
        ["阶段", "时间/版本线索", "核心目标", "代表指标结果", "主要结论"],
        [
            ["前期", "Mamba3 原始/改进版首次训练", "跑通数据、标签、集群训练并暴露问题", "success_5px 长期为 0；point_acc_5px 接近 0；pred_count 在 1.25 到 11.76 间摆动。", "原始结构不能稳定输出有序曲线坐标。"],
            ["中期", "PolyStrokeGraph v2 到 v4", "构建轨迹优先模型和 query_component 主线", "v4：coordinate_score≈0.7011，trajectory_score≈1.8589，success_5px≈0.4374，instance_f1≈0.497。", "形成当前有效强基线。"],
            ["后期", "v7/v8 sweep，v9/v10 短程微调", "优化推理筛选和微调策略", "v9 E8：coordinate_score=0.7074，trajectory_score=1.9048，success_5px=0.4510，instance_f1=0.5070。", "小幅超越 v4，但 count 与 geometry 冲突仍是主要瓶颈。"],
        ],
        [950, 1700, 2050, 3450, 1210],
        title="表 8  三阶段总览",
        header_fill=LIGHT_BLUE,
    )

    doc.save(OUT)


if __name__ == "__main__":
    build_doc()
    print(OUT)
