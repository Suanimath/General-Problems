"""Make a self-contained joint pupil mathematics archive and test it from scratch."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
from hashlib import sha256
import tempfile,os,sys,re,json,subprocess


GUIDE=r"""# 三场等权的光瞳积分

查看 FIELDS.md 了解三次和五次最小值与七次构造。若只读取节点，环境只需 NumPy。每个节点的列依次为 x、y 和场内归一化权重。一个 x>0 节点代表两个镜像，水平质心取零。每个视场需分别计算三个波长的公共垂直质心，只有减去质心后才能求三场的平均。

    from r3_fieldrule import get
    axis, halfway, edge = get(5)

get(3)、get(5)、get(7) 每个波长分别需要 7 个、15 个和 27 个代表点。它们用于优化器的正规矩阵。实际评分仍须使用密集光瞳。

要重算七点公式、五次下界、五次与七次上界，请安装 SciPy 和 SymPy，并在解压目录依次运行

    python r3_fieldrule.py
    python r3_fieldlow.py
    python r3_fieldverify.py

程序对归档的初值进行有理数验证。浮点逆矩阵可能因平台而略有不同，输出的压缩映射判据应当严格成立。原逐场问题参阅 SINGLE.md。光学复评数据来自主工程，复算光学部分还需主工程的镜头文件。
"""


def run():
    base=Path('runs/r3pupil_source.zip')
    book=json.loads(Path('runs/r3rulekit.json').read_text())
    assert sha256(base.read_bytes()).hexdigest()==book['kit']
    with ZipFile(base)as src:
        files={n:src.read(n)for n in src.namelist()if n!='SHA256SUMS'}
    files['SINGLE.md']=files.pop('README.md')
    files['README.md']=GUIDE.encode()
    extras=['FIELDS.md','r3_fieldrule.py','r3_fieldsystem.py','r3_fieldlow.py','r3_fieldverify.py']
    extras+=['runs/'+x+'.json'for x in ('r3field3','r3fieldlower','r3interfield','r3interfield_optics','r3link5b','r3link7c')]
    for file in extras:files[file]=Path(file).read_bytes()
    for key,data in files.items():
        if not key.endswith('.md'):continue
        for link in re.findall(r'\]\(([^)]+)\)',data.decode()):
            assert link in files or link.startswith('https://'),(key,link)
    index={k:sha256(v).hexdigest()for k,v in sorted(files.items())}
    files['SHA256SUMS']=''.join(h+'  '+k+'\n'for k,h in index.items()).encode()
    out=Path('runs/r3joint_source.zip')
    with ZipFile(out,'w')as z:
        for p,data in sorted(files.items()):
            h=ZipInfo(p,date_time=(1980,1,1,0,0,0))
            h.compress_type=ZIP_DEFLATED
            z.writestr(h,data)
    with tempfile.TemporaryDirectory()as td:
        with ZipFile(out)as z:
            assert z.testzip()is None and all(z.read(k)==v for k,v in files.items())
            z.extractall(td)
        root=Path(td)
        env=dict(os.environ)
        env.pop('PYTHONPATH',None)
        for mod,target in [('fieldrule','field3'),('fieldlow','fieldlower'),('fieldverify','interfield')]:
            f='runs/r3'+target+'.json'
            (root/f).unlink()
            subprocess.run([sys.executable,'-B','r3_'+mod+'.py'],cwd=td,env=env,check=True)
            assert (root/f).read_bytes()==files[f]
    doc=dict(kit=sha256(out.read_bytes()).hexdigest(),members=index,bytes=out.stat().st_size,bitwise_rebuild=True)
    Path('runs/r3jointkit.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(len(index),doc['bytes'],doc['kit'])


if __name__=='__main__':run()

