"""Package the positive cubature certificates, test the three-colour rebuild."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from hashlib import sha256
from tempfile import TemporaryDirectory
import re,json,subprocess,sys,os


GUIDE=r"""# 三个视场、三条谱线的正权光线公式

本包用于核对积分公式的数学结论。结论的假设、原始矩和实际测量结果见
[SPECTRAL_RULE.md](SPECTRAL_RULE.md)。单色逐场问题见 [SINGLE.md](SINGLE.md)，在同一波长上合并三个场见
[FIELDS.md](FIELDS.md)。

使用 Python 3、NumPy、SciPy，在解压目录复核三色公式。若还要运行前两组的符号验证，需有 SymPy。

    python r3_twelve.py
    python r3_spectrumcert.py
    python r3_spectralcheck.py recovered
    python r3_cauchy_rule.py wavelengths recovered

第二步直接以整数算术核验归档的七组公式。后两步尝试重建节点，使用全新的输出名以避免覆盖记录。浮点最小二乘路径及逆矩阵的末位可能变化，以压缩映射检验为准。使用公式时，可读取九次的波长平方倒数版本。

    import json
    from r3_spectralrule import read
    doc = json.load(open('runs/r3cauchy.json'))
    data = read(next(x for x in doc['tests'] if x['degree']==9))
    axis, middle, edge = data[0]

外层依次为 F、d、C，每个视场给出多行单位瞳的 x、y 和面积权重。相同视场内的三个颜色减去共同质心。x 镜像只走一次，水平方向质心取零。各场色权重和为 1，总平均还要除以 9。

光学比较表来自双片主工程。重新运行光学实验需要主工程的追迹代码、镜头和玻璃数据。数学验证无此依赖。近似公式不替代原挑战评分器。
"""


def run():
    old=Path('runs/r3joint_source.zip')
    doc=json.loads(Path('runs/r3jointkit.json').read_bytes())
    assert sha256(old.read_bytes()).hexdigest()==doc['kit']
    with ZipFile(old)as z:
        files={n:z.read(n)for n in z.namelist()if n!='SHA256SUMS'}
    files['JOINT.md']=files.pop('README.md')
    files['README.md']=GUIDE.encode()
    text=Path('SPECTRAL_RULE.md').read_text()
    files['SPECTRAL_RULE.md']=text.split('## 固定预算的优化检验')[0].encode()
    for name in ('twelve','spectralrule','spectralcheck','cauchy_rule','spectraloptics','spectrumcert'):
        path='r3_'+name+'.py';files[path]=Path(path).read_bytes()
    targets=('spe5A','spe7A','spe9A','spectrum','twelve','cauchy','spectralOpt','twelveOpt','cauchyOpt')
    for tag in targets:
        path='runs/r3'+tag+'.json';files[path]=Path(path).read_bytes()
    for n,b in files.items():
        if not n.endswith('.md'):continue
        for link in re.findall(r'\]\(([^)]+)\)',b.decode()):
            assert link in files or link.startswith('https://'),(n,link)
    index={n:sha256(b).hexdigest()for n,b in sorted(files.items())}
    files['SHA256SUMS']=''.join(h+'  '+n+'\n'for n,h in index.items()).encode()
    path=Path('runs/r3spectrum_source.zip')
    with ZipFile(path,'w',compression=ZIP_DEFLATED)as z:
        for n,b in sorted(files.items()):
            e=ZipInfo(n,(2026,12,27,12,0,0));e.compress_type=ZIP_DEFLATED
            z.writestr(e,b)
    with TemporaryDirectory()as td:
        env=dict(os.environ);env.pop('PYTHONPATH',None)
        with ZipFile(path)as z:
            assert z.testzip()is None and all(z.read(k)==v for k,v in files.items())
            z.extractall(td)
        subprocess.run([sys.executable,'-B','r3_spectrumcert.py'],cwd=td,env=env,check=True)
        repeat=[]
        for mod,tag in (('twelve','twelve'),('spectralcheck','spectrum'),('cauchy_rule','cauchy')):
            key='runs/r3'+tag+'.json'
            f=Path(td)/key;f.unlink()
            subprocess.run([sys.executable,'-B','r3_'+mod+'.py'],cwd=td,env=env,check=True)
            regenerated=f.read_bytes()
            row=dict(name=tag,identical_bytes=regenerated==files[key])
            if tag=='twelve':assert row['identical_bytes']
            else:
                x,y=[json.loads(v)['tests']for v in (regenerated,files[key])]
                assert len(x)==len(y)==3 and all(a['code']==b['code']for a,b in zip(x,y))
                row['max_node_parameter_change']=max(abs(j-k)for a,b in zip(x,y)for j,k in zip(a['x'],b['x']))
                print('regenerated',row)
                assert row['max_node_parameter_change']<1.e-9
            repeat.append(row)
        subprocess.run([sys.executable,'-B','r3_spectrumcert.py'],cwd=td,env=env,check=True)
    result=dict(kit=sha256(path.read_bytes()).hexdigest(),members=index,bytes=path.stat().st_size,
          exact_archived_proof=True,verified_rebuild=repeat)
    Path('runs/r3spectrumkit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(path,result['bytes'],result['kit'])


if __name__=='__main__':run()

