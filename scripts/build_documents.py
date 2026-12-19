"""Build a distinct review draft; preserve the historical prototype manuscript."""
from pathlib import Path
import re
import json
import csv
from docx import Document
from docx.shared import Cm,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def east_font(style,name,size):
    style.font.name='Times New Roman';style.font.size=Pt(size)
    style.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),name)


def build():
    text=Path('docs/thesis.md').read_text(encoding='utf8')
    doc=Document();sec=doc.sections[0]
    sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.top_margin=Cm(2.5);sec.bottom_margin=Cm(2.3);sec.left_margin=Cm(2.8);sec.right_margin=Cm(2.5)
    sec.different_first_page_header_footer=True
    for name,size in [('Normal',11),('Heading 1',16),('Heading 2',13),('Heading 3',11)]:
        east_font(doc.styles[name],'宋体' if name=='Normal' else '黑体',size)
    normal=doc.styles['Normal'].paragraph_format
    normal.line_spacing=1.35;normal.space_after=Pt(5)
    normal.widow_control=True
    for name in ['Heading 1','Heading 2','Heading 3']:
        pf=doc.styles[name].paragraph_format;pf.keep_with_next=True
        pf.space_before=Pt(14);pf.space_after=Pt(6)
    p=doc.add_paragraph();p.alignment=1;p.paragraph_format.space_before=Pt(80)
    r=p.add_run('基于 Koopman 算子与时空图建模的\n网络异常检测系统设计与实现');r.bold=True;r.font.size=Pt(21)
    for line in ['工程型硕士研究初稿','何辉','成都大学 · 物联网工程','hehui217@outlook.com','基于 CIC-IDS-2017 子集的离线回放验证','研究初稿｜非学位提交定稿']:
        p=doc.add_paragraph(line);p.alignment=1;p.paragraph_format.space_before=Pt(10)
    doc.add_page_break()
    doc.add_heading('阅读说明与目录',0)
    doc.add_paragraph('本版依据固定时序协议及三种子实测整理。篇幅尚未达到完整硕士学位论文要求；学校模板、系统性文献综述、独立外部验证和导师审阅仍需补齐。未进行查重、投稿或盲审，不承诺毕业与发表。历史原型文稿保留，不能混用其归因分类指标。')
    for line in text.splitlines():
        if re.match(r'# (第\d章|参考文献|附录)',line):
            doc.add_paragraph(line[2:])
    doc.add_page_break()
    image_sets={
        '第3章':[('architecture.png','图3-1  检测、谱变化提示与模态定位流程')],
        '第6章':[('roc_pr.png','图6-1  首个固定种子的 ROC 与 PR 曲线'),('ablation.png','图6-2  结构与功能消融'),
                    ('warning.png','图6-3  真实测试序列的谱漂移与检测分数'),('localization.png','图6-4  条件与端到端 Top-k 定位命中率'),
                    ('case_2.png','图6-5  固定 DDoS 案例时间线'),('case_3.png','图6-6  固定扫描案例时间线')]}
    def picture(filename,caption):
        path=Path('results/cic')/filename
        if not path.exists():return
        p=doc.add_paragraph();p.alignment=1;p.paragraph_format.keep_with_next=True
        p.add_run().add_picture(str(path),width=Cm(15.2))
        p=doc.add_paragraph(caption);p.alignment=1;p.paragraph_format.space_after=Pt(10)
        for r in p.runs:r.font.size=Pt(9)
    current=None;lines=text.splitlines();i=0;code=False;mermaid=False
    def flush_images():
        for key,items in image_sets.items():
            if current and key in current:
                for name,cap in items:picture(name,cap)
    while i<len(lines):
        line=lines[i].strip();i+=1
        if not line:continue
        if line.startswith('# ') and not re.match(r'# (第\d章|参考文献|附录)',line):continue
        if line.startswith('```mermaid'):
            mermaid=True;continue
        if mermaid:
            if line.startswith('```'):
                mermaid=False;picture('architecture.png','图5-1  系统数据与控制流程')
            continue
        if line.startswith('```'):code=not code;continue
        if re.match(r'# (第\d章|参考文献|附录)',line):line='#'+line
        elif re.match(r'## \d+\.',line):line='#'+line
        match=re.match(r'^(#{2,4}) (.*)',line)
        if match:
            level=len(match[1])-1
            if level==1:
                flush_images();current=match[2]
                if doc.paragraphs[-1].text:doc.add_page_break()
            doc.add_heading(match[2],level);continue
        if line.startswith('|'):
            rows=[line]
            while i<len(lines) and lines[i].strip().startswith('|'):
                rows.append(lines[i].strip());i+=1
            rows=[[c.strip().replace('**','').replace('`','') for c in r.strip('|').split('|')] for r in rows]
            rows=[r for r in rows if not all(re.fullmatch(r'[:\- ]+',c) for c in r)]
            n=max(map(len,rows));table=doc.add_table(rows=0,cols=n);table.style='Table Grid';table.autofit=False
            for ri,row in enumerate(rows):
                cells=table.add_row().cells
                trPr=table.rows[-1]._tr.get_or_add_trPr();trPr.append(OxmlElement('w:cantSplit'))
                if ri==0:trPr.append(OxmlElement('w:tblHeader'))
                for j,c in enumerate(cells):
                    c.width=Cm(15.7/n);c.text=row[j] if j<len(row) else ''
                    for p in c.paragraphs:
                        p.paragraph_format.space_after=Pt(2);p.paragraph_format.line_spacing=1.1
                        for r in p.runs:r.font.size=Pt(8 if n>6 else 9);r.bold=ri==0
            doc.add_paragraph();continue
        line=re.sub(r'!\[[^]]*\]\([^)]*\)','',line)
        line=re.sub(r'\[([^]]+)\]\([^)]*\)',r'\1',line).replace('**','').replace('`','')
        if not line:continue
        p=doc.add_paragraph(line)
        if code:
            for r in p.runs:r.font.name='Consolas';r.font.size=Pt(9)
        elif not line.startswith(('- ','[','图','表')):p.paragraph_format.first_line_indent=Cm(.74)
    flush_images()
    header=sec.header.paragraphs[0];header.text='成都大学　|　网络异常检测系统研究初稿';header.alignment=2
    footer=sec.footer.paragraphs[0];footer.alignment=1
    fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
    out=Path('deliverables');out.mkdir(exist_ok=True)
    doc.save(out/'硕士论文研究初稿_何辉.docx')
    check=Document(out/'硕士论文研究初稿_何辉.docx')
    report=dict(paragraphs=len(check.paragraphs),tables=len(check.tables),images=len(check.inline_shapes),
                source_characters=len(text),chapter_headings=[p.text for p in check.paragraphs if p.style.name=='Heading 1'])
    (out/'document_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(report)


if __name__=='__main__':build()
