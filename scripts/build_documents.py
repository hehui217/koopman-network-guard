"""按杨肖迪硕士论文版式排版研究初稿：封面、中英摘要、目录、正文、参考文献、附录。"""
from pathlib import Path
import re
import json
import csv
from docx import Document
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


EASIA = '宋体'
HEAD_EASIA = '黑体'


def set_font(run, name, size, bold=False, eastasia=EASIA):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn('w:ascii'), name)
    rFonts.set(qn('w:hAnsi'), name)
    rFonts.set(qn('w:eastAsia'), eastasia)
    rFonts.set(qn('w:cs'), eastasia)


def para_format(p, first_indent=Cm(0.74), line=1.5, space_after=Pt(6), space_before=Pt(0), align=None):
    pf = p.paragraph_format
    pf.first_line_indent = first_indent
    pf.line_spacing = line
    pf.space_after = space_after
    pf.space_before = space_before
    if align is not None:
        p.alignment = align


def page_field(paragraph):
    run = paragraph.add_run()
    f1 = OxmlElement('w:fldChar'); f1.set(qn('w:fldCharType'), 'begin')
    it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = 'PAGE'
    f2 = OxmlElement('w:fldChar'); f2.set(qn('w:fldCharType'), 'end')
    run._r.append(f1); run._r.append(it); run._r.append(f2)


def build():
    text = Path('docs/thesis.md').read_text(encoding='utf8')
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.3)
    sec.left_margin = Cm(2.8)
    sec.right_margin = Cm(2.5)
    sec.header_distance = Cm(1.2)
    sec.footer_distance = Cm(1.2)
    sec.different_first_page_header_footer = True

    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'
    normal.font.size = Pt(12)
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn('w:ascii'), 'Times New Roman')
    rFonts.set(qn('w:hAnsi'), 'Times New Roman')
    rFonts.set(qn('w:eastAsia'), EASIA)
    rFonts.set(qn('w:cs'), EASIA)
    npf = normal.paragraph_format
    npf.line_spacing = 1.5
    npf.space_after = Pt(6)
    npf.first_line_indent = Cm(0.74)

    # ---------------- 封面 ----------------
    cover = doc.add_paragraph()
    cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cover.paragraph_format.space_before = Pt(160)
    r = cover.add_run('成都大学'); set_font(r, EASIA, 22, bold=True); r.font.bold = True

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(20)
    r = p.add_run('工程型硕士学位论文'); set_font(r, EASIA, 16, bold=True)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(72)
    r = p.add_run('基于 Koopman 算子与时空图建模的'); set_font(r, EASIA, 16)
    r2 = p.add_run('\n网络异常检测系统设计与实现'); set_font(r2, EASIA, 16)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(56)
    r = p.add_run('Modeling and Detection of Network Anomalies Based on Koopman Operator'); set_font(r, 'Times New Roman', 13)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(72)
    r = p.add_run('作者：何辉'); set_font(r, EASIA, 13)
    p2 = doc.add_paragraph(); p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p2.add_run('专业：物联网工程'); set_font(r, EASIA, 13)
    p3 = doc.add_paragraph(); p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p3.add_run('导师：______'); set_font(r, EASIA, 13)
    p4 = doc.add_paragraph(); p4.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p4.add_run('答辩日期：______'); set_font(r, EASIA, 13)
    p5 = doc.add_paragraph(); p5.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p5.add_run('校址：成都市______'); set_font(r, EASIA, 13)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(104)
    r = p.add_run('学校代码：______'); set_font(r, EASIA, 10.5)
    p2 = doc.add_paragraph(); p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p2.add_run('密级：公开'); set_font(r, EASIA, 10.5)
    p3 = doc.add_paragraph(); p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p3.add_run('分类号：______'); set_font(r, EASIA, 10.5)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(64)
    r = p.add_run('研究初稿｜非学校学位论文定稿，未进行查重、盲审或投稿'); set_font(r, EASIA, 10.5)

    doc.add_page_break()

    # ---------------- 摘要 ----------------
    doc.add_heading('摘要', level=1).alignment = WD_ALIGN_PARAGRAPH.CENTER
    for line in ['网络流量异常检测通常输出单一报警分数，难以同时说明正常模式为何被破坏以及报警后应优先排查哪些源地址。针对这一工程问题，本文设计并实现一个由异常检测、谱变化分析和候选源排序组成的离线回放系统。系统以固定时间窗聚合流量，以确定性哈希桶压缩源、目的 IP，将八维流量统计构成图信号；仅使用正常训练前缀估计标准化参数和静态图结构，通过图增强自编码器学习潜在状态，并以线性 Koopman 演化约束联合重构误差形成异常分数。在后续阶段，对截至当前时刻的五窗潜在状态进行正则化算子重拟合，计算相对于正常参考谱的最小匹配距离；报警后将演化残差投影到固定 Koopman 特征向量坐标，产生模态载荷与 Top-k 源地址候选。',
                  '本文在 CIC-IDS-2017 的 Monday 正常文件与 Friday 下午 DDoS、PortScan 文件上完成回顾性子集实验。每文件按原行位置等距抽取二万条记录，形成六万条流；以六十秒为窗长，周一前 389 窗拟合、后 98 窗校准，周五 243 窗测试。统一排除校准与测试段各前四个预热窗后，有效测试集为 239 窗，其中正常 198 窗、攻击 41 窗。所有方法使用相同划分，各自在正常校准段独立确定 95% 分位阈值，并以三个固定种子重复模型训练。',
                  '完整模型的正类 F1 为 0.5691±0.0139，召回率为 0.8049±0.0244，误报率为 0.2121±0.0152；OCSVM 的 F1 为 0.5743，误报率为 0.1566，表明本文模型未取得综合性能领先。谱变化分析仅在一个种子的 DDoS 事件前出现两窗提前信号、另一种子的扫描事件前出现一窗提前信号，尚不足以支持稳定预警结论。报警条件下，模态方法 Hit@5 为 0.8514±0.1777，优于随机期望 0.2900±0.0092，但低于输入梯度参照的 0.9697±0.0009。系统实现了划分清单、统一指标、两类案例时间线与可交互离线回放页面，支持将真实实验和合成演示分开运行。研究表明，图增强 Koopman 框架可以形成可复核的分析流程，但其演化约束、谱预警和模态定位的收益具有明显条件性，工程使用仍需控制误报并保留人工核查。']:
        p = doc.add_paragraph(line)
        para_format(p, first_indent=Cm(0.74), line=1.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    p = doc.add_paragraph(); para_format(p, first_indent=None, line=1.5)
    r = p.add_run('关键词：网络异常检测；Koopman 算子；图信号；谱漂移；源地址定位；离线回放'); set_font(r, EASIA, 10.5)
    doc.add_page_break()

    doc.add_heading('Abstract', level=1).alignment = WD_ALIGN_PARAGRAPH.CENTER
    abstract_en = ('Network anomaly detectors often provide an alarm score without explaining which temporal regularity changed or which source addresses should be inspected. This thesis implements an offline analysis system combining graph-enhanced autoencoding, linear latent-state evolution, rolling spectral analysis, and modal source ranking. Features and graph statistics are fitted on a normal training prefix only. Each detector independently calibrates its threshold on a separate normal segment. Rolling operators use observations available up to the current window, while modal residuals produce candidate-source rankings after an alarm. A retrospective CIC-IDS-2017 subset contains 60,000 sampled flows from Monday and Friday DDoS/PortScan files. After chronological partitioning and warm-up exclusion, the test set contains 239 one-minute windows, including 41 attack windows. Across three training seeds, the complete detector achieves a positive-class F1 of 0.5691±0.0139, below OCSVM at 0.5743. Spectral advance signals are inconsistent across seeds. Conditional modal Hit@5 is 0.8514±0.1777, above the random expectation but below the reconstruction-gradient reference. The resulting system provides reproducible tables, two case timelines, and an interactive replay page. The findings support a usable analysis workflow rather than a claim of state-of-the-art detection, reliable attack prediction, or verified attacker identification.')
    p = doc.add_paragraph(abstract_en)
    para_format(p, first_indent=Cm(0.74), line=1.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    p = doc.add_paragraph(); para_format(p, first_indent=None, line=1.5)
    r = p.add_run('Keywords: network anomaly detection; Koopman operator; graph signal; spectral drift; source ranking; offline replay'); set_font(r, 'Times New Roman', 10.5)
    doc.add_page_break()

    # ---------------- 目录 ----------------
    doc.add_heading('目　录', level=1).alignment = WD_ALIGN_PARAGRAPH.CENTER
    toc_lines = [
        ('第一章', '绪论'),
        ('第二章', '相关理论与关键技术'),
        ('第三章', '图增强深度 Koopman 检测模型'),
        ('第四章', '谱变化分析与模态源定位'),
        ('第五章', '系统设计与实现'),
        ('第六章', '实验评估、讨论与总结'),
        ('参考文献', ''),
        ('附录A', '答辩与证据核对要点'),
    ]
    for num, title in toc_lines:
        p = doc.add_paragraph(); para_format(p, first_indent=None, line=1.5, space_after=Pt(10))
        r = p.add_run(f'{num}　{title}')
        set_font(r, EASIA, 12)
    doc.add_page_break()

    # ---------------- 正文 ----------------
    current = None
    lines = text.splitlines()
    i = 0
    # Every figure now lives in docs/thesis.md as a markdown image pointing at
    # results/route_a, so it is inserted exactly where the text places it. The
    # legacy results/cic set (ROC/PR, V1 timelines) is no longer pulled in here:
    # its captions and content belong to the retired V1 line, not to route A.
    image_sets = {}

    def picture(filename, caption, source=None):
        # Resolve a markdown image path relative to docs/ first (route-A figures
        # live in results/route_a), then fall back to the legacy results/cic set.
        candidates = ([Path('docs') / source] if source else []) + [Path('results/cic') / filename]
        path = next((c for c in candidates if c.exists()), None)
        if path is None:
            return
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(6)
        p.add_run().add_picture(str(path), width=Cm(14.8))
        cp = doc.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_after = Pt(10)
        r = cp.add_run(caption); set_font(r, EASIA, 9, bold=True)

    def flush_images_for(current_chapter):
        for key, items in image_sets.items():
            if current and key in current:
                for name, cap in items:
                    picture(name, cap)

    while i < len(lines):
        line = lines[i].strip(); i += 1
        if not line:
            continue
        if line.startswith('# ') and not re.match(r'# (第\d章|参考文献|附录)', line):
            continue
        if line.startswith('```mermaid'):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith('```'):
                i += 1
            i += 1
            picture('architecture.png', '图5-1  系统数据与控制流程（逻辑示意）')
            continue
        if line.startswith('```'):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith('```'):
                i += 1
            i += 1
            continue
        if re.match(r'# (第\d章|参考文献|附录)', line):
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(24)
            p.paragraph_format.space_after = Pt(12)
            p.paragraph_format.keep_with_next = True
            title = line[2:].strip()
            p.style = doc.styles['Heading 1']
            r = p.add_run(title); set_font(r, HEAD_EASIA, 16, bold=True)
            current = title
            flush_images_for(title)
            continue
        if re.match(r'## \d+\.', line):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(18)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            title = line[3:].strip()
            p.style = doc.styles['Heading 2']
            r = p.add_run(title); set_font(r, HEAD_EASIA, 14, bold=True)
            continue
        if line.startswith('|'):
            rows = [line]
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append(lines[i].strip()); i += 1
            rows = [[c.strip().replace('**', '').replace('`', '') for c in r.strip('|').split('|')] for r in rows]
            rows = [r for r in rows if not all(re.fullmatch(r'[:\- ]+', c) for c in r)]
            n = max(map(len, rows))
            table = doc.add_table(rows=0, cols=n)
            table.style = 'Table Grid'
            table.autofit = False
            for ri, row in enumerate(rows):
                cells = table.add_row().cells
                trPr = table.rows[-1]._tr.get_or_add_trPr()
                trPr.append(OxmlElement('w:cantSplit'))
                if ri == 0:
                    trPr.append(OxmlElement('w:tblHeader'))
                for j, c in enumerate(cells):
                    c.width = Cm(15.7 / n)
                    c.text = row[j] if j < len(row) else ''
                    for pp in c.paragraphs:
                        pp.paragraph_format.space_after = Pt(2)
                        pp.paragraph_format.line_spacing = 1.1
                        for rr in pp.runs:
                            set_font(rr, EASIA, 8 if n > 6 else 9, bold=(ri == 0))
            p = doc.add_paragraph(); para_format(p, first_indent=None, line=1.5)
            continue
        image = re.fullmatch(r'!\[([^]]*)\]\(([^)]*)\)', line)
        if image:
            picture(Path(image[2]).name, image[1], image[2]); continue
        line = re.sub(r'!\[[^]]*\]\([^)]*\)', '', line)
        line = re.sub(r'\[([^]]+)\]\([^)]*\)', r'\1', line).replace('**', '').replace('`', '')
        if not line:
            continue
        p = doc.add_paragraph(line)
        para_format(p, line=1.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        if not line.startswith(('- ', '[', '图', '表')):
            p.paragraph_format.first_line_indent = Cm(0.74)
    flush_images_for(current)
    # ---------------- 参考文献 ----------------
    refs_started = False
    for line in text.splitlines():
        if line.strip().startswith('# 参考文献'):
            refs_started = True
            continue
        if refs_started and line.strip().startswith('#'):
            break
        if refs_started and line.strip():
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Cm(-0.74)
            p.paragraph_format.left_indent = Cm(0.74)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_after = Pt(6)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            r = p.add_run(line.strip()); set_font(r, EASIA, 12)

    # ---------------- 附录 ----------------
    in_app = False
    for line in text.splitlines():
        if line.strip().startswith('# 附录A'):
            in_app = True
            continue
        if in_app and line.strip().startswith('# '):
            break
        if in_app and line.strip():
            p = doc.add_paragraph(line.strip())
            para_format(p, line=1.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY)

    # ---------------- 页眉页脚 ----------------
    header = sec.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = hp.add_run('成都大学　|　网络异常检测系统研究初稿'); set_font(r, EASIA, 10.5)
    for rr in hp.runs:
        set_font(rr, EASIA, 10.5)
    footer = sec.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run('第 '); set_font(r, EASIA, 9)
    page_field(fp)
    set_font(fp.runs[-1], EASIA, 9)
    r = fp.add_run(' 页'); set_font(r, EASIA, 9)

    out = Path('deliverables'); out.mkdir(exist_ok=True)
    doc.save(out / '硕士论文研究初稿_何辉.docx')
    check = Document(out / '硕士论文研究初稿_何辉.docx')
    report = dict(
        paragraphs=len(check.paragraphs),
        tables=len(check.tables),
        images=len(check.inline_shapes),
        source_characters=len(text),
        chapter_headings=[p.text for p in check.paragraphs if p.style and p.style.name == 'Heading 1'],
        section_headings=[p.text for p in check.paragraphs if p.style and p.style.name == 'Heading 2'],
    )
    (out / 'document_check.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(report)


if __name__ == '__main__':
    build()
