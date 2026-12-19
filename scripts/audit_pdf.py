"""Geometric checks supplement, but never replace, visual review."""
from pathlib import Path
import json
import pymupdf


def audit(path):
    pdf = pymupdf.open(path)
    pages=[]
    errors=[]
    for i,page in enumerate(pdf):
        boxes=[list(im['bbox']) for im in page.get_image_info()]
        for box in boxes:
            x0,y0,x1,y1=box
            if x0<60 or x1>page.rect.width-60 or y0<55 or y1>page.rect.height-50:
                errors.append(dict(page=i+1,image_bbox=box))
        pages.append(dict(page=i+1,characters=len(page.get_text()),images=boxes))
    report=dict(pages=len(pdf),image_count=sum(len(p['images']) for p in pages),
                geometry_errors=errors,visual_review=False,details=pages)
    Path('deliverables/pdf_check.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    assert not errors,errors
    print(dict(pages=len(pdf),images=report['image_count'],geometry_errors=len(errors),visual_review=False))


if __name__=='__main__':
    audit('deliverables/硕士论文研究初稿_何辉.pdf')
