from pathlib import Path
import subprocess
p=Path('trace.cpp').read_text()
p=p[:p.index(' for(int i=0;i<12;i+=2)r[i]')]+''' for(int i=0;i<12;i+=2)r[i]=r[i+1]=sqrt(max(r[i],r[i+1]))*1.0016+.001;
 for(int i=0;i<12;i++){
 double R=i==11?r[i]:min(r[i],r[i+1]);
 out[m++]=d[i]-(i==11?10.0006:i%2?.0002:2.0005);
 out[m++]=i==11?1.:d[i]-sag(i,R)+sag(i+1,R)-(i%2?.0003:1.001);
 out[m++]=.992-abs(c[i])*r[i];
 }
 out[m++]=gap<0?1.:frac*d[gap]-sag(gap,min(stop,r[gap]))-.00005;
 out[m++]=gap<0?1.:(1-frac)*d[gap]+sag(cut,min(stop,r[cut]))-.00005;
 out[m++]=79.999-ttl;
 out[m++]=.4999-abs(frac-.5);
 out[m++]=scale-1;
 return m;
}
'''
p=p.replace('int calc(double','int signedCalc(double').replace('const double efl=mode?49.512:49.56, fnum=mode?4.079:4.074;', 'const double efl=z[25],fnum=4.07985;')
Path('signed.cpp').write_text(p)
subprocess.run(['g++','-O3','-march=native','-fno-math-errno','-fPIC','-shared','signed.cpp','-o','signed.so'],check=True)
