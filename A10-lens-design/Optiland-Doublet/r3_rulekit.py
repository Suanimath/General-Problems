"""Collect the pupil mathematics independently of any lens-search environment."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import json,re


README=r"""# 光瞳积分的最少节点数

本包独立于镜头追迹程序和 GPU。只需 NumPy 即可运行 `python r3_pupil_rules.py`。函数 get(degree) 返回轴上、离轴两个表，列依次为 x、y 和面积权重。每行已经对水平正负两个方向合并。离轴计算时，水平分量的质心用零，垂直分量应在三色间共用。此表仅用于优化，赛题最终评分仍使用原网格。

已附原始光瞳节点、正权解、所有矩阵和复核结果。阅读 MINIMUM.md 了解七次公式下界。CUBATURE.md 给出问题、较低阶的证明与实验误差，其中涉及完整镜头搜索的链接见主归档。若要独立重算证明，请另装 SciPy 和 SymPy，从本目录依次运行

    python r3_minimal.py
    python r3_border.py
    python r3_class7.py
    python r3_direct7.py
    python r3_exist7.py
    python r3_pupil_rules.py

存在性检验直接从已提供的浮点初值求精确有理数界。若要重做数值找点，先另存原始数据，再运行 python r3_sparse7.py r3sparse7 70。非线性求解可能因平台而改变浮点解。四点轴上高斯积分的面积权重为 (18 ± √30)/72，NumPy 的浮点结果可能有末位差异。判据为压缩映射检验和矩精度，公式不保证对真实镜头的全部高阶光线精确。
"""


def run():
    root=Path('runs')
    obj=json.loads((root/'r3class7.json').read_text())
    proof=json.loads((root/'r3direct7.json').read_text())
    assert obj['excluded']==5 and obj['results'][0]['witness']['poly']==proof['determinant']
    assert json.loads((root/'r3minimal.json').read_text())['schur']=='-2/15'
    rows=json.loads((root/'r3pupilrules.json').read_text())
    assert [v['cost']for v in rows]==[30,57,90,90]
    bases=['minimal','border','class7','direct7','sparse7','exist7','pupil_rules','rulekit']
    files=[Path('r3_'+v+'.py')for v in bases]+[Path('MINIMUM.md'),Path('CUBATURE.md'),root/'r3_pupil.npz']
    files.extend(root/('r3'+v+'.json')for v in ('minimal','border','class7','direct7','sparse7','exists7','pupilrules','cubature','sept'))
    items={f.as_posix():f.read_bytes()for f in files}
    core=Path('r3_cubature.py').read_text()
    if 'def normal(' in core:
        core=core.split('def normal(')[0].replace('from r3_shell import *','import numpy as np')
        core+='if __name__=="__main__":\n    print(lower())\n    for n in (2,3,4):print(exactness(n))\n'
    compile(core,'r3_cubature.py','exec')
    items['r3_cubature.py']=core.encode()
    items['README.md']=(README+'\n本包的 r3_cubature.py 只保留不需要镜头数据的节点与矩检验，完整光线追迹另见主工程。\n').encode()
    for key,data in items.items():
        if not key.endswith('.md'):continue
        for link in re.findall(r'\]\(([^)]+)\)',data.decode()):
            assert link in items or link.startswith('https://'),(key,link)
    index={k:sha256(v).hexdigest()for k,v in sorted(items.items())}
    items['SHA256SUMS']=''.join(h+'  '+k+'\n'for k,h in index.items()).encode()
    out=root/'r3pupil_source.zip'
    with ZipFile(out,'w',ZIP_DEFLATED,compresslevel=6)as z:
        for p,data in sorted(items.items()):z.writestr(p,data)
    with ZipFile(out)as z:
        assert z.testzip()is None and all(z.read(k)==v for k,v in items.items())
    doc=dict(kit=sha256(out.read_bytes()).hexdigest(),members=index,bytes=out.stat().st_size)
    (root/'r3rulekit.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(len(index),doc['bytes'],doc['kit'])


if __name__=='__main__':run()

