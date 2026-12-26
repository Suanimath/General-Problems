"""Emit the longer transposed recurrences without altering prior GPU sources."""
import numpy as np
from design import HERE,ROOT,TRANSPORT,FORMULAS

OPS=ROOT/"climate"/"cuda"/"operators.cu"
EDGE=ROOT/"edge"/"response.cu"
SPIN=ROOT/"deviator"/"spin.cu"


def change(source,old,new):
    if source.count(old)!=1:
        raise ValueError("base kernel changed: "+old)
    return source.replace(old,new)


def emit(formula,width,tiles):
    a,b=FORMULAS[formula]
    c=-np.cumsum(a[:0:-1])[::-1]
    names=[*(f"B{i}" for i in range(len(b))),*(f"C{i+1}" for i in range(len(c)))]
    header="\n".join(f"constexpr double {name}={float(x):.17g};"
                   for name,x in zip(names,(*b,*c),strict=True))
    step=(TRANSPORT/"lowcost.cu").read_text()
    step=change(step,"Z *tmp,Z *first,Z *total){",
                "Z *tmp,Z *first,Z *total,int color,int aligned,int paired,int alternate,"
                "const int *route,const Z *roots,const Z *saved){")
    step=change(step,"Z v=times(crop(code,j,i,b,P,R,offset,spectrum,phase),coeff[TR_J*U+j]);",
                """Z v=selected(j,b,i,color,aligned,route,roots,spectrum,phase);
    if(paired)v=times(add(v,saved[i]),.5);
    v=times(v,coeff[TR_J*U+j]);
    Z init=alternate && stage==0 ? times(saved[i],coeff[TR_J*U+j]) : v;""")
    step=change(step,"v=axpy(state[i],coeff[TR_CLOCK*U+j]*delta,v);",
                """v=axpy(state[i],coeff[TR_CLOCK*U+j]*delta,v);
        init=axpy(state[i],coeff[TR_CLOCK*U+j]*delta,init);""")
    step=change(step,"first[i]=v;","first[i]=init;")
    start=step.index("    V[i]=axpy(d,")
    end=step.index("    w[i]=add(plus_real(",start)
    terms=[]
    for j in range(1,len(b)):
        t=(f"times(axpy(v,B{j}*h,V[i+{j}*n]),E)" if j<len(c)
           else f"times(v,B{j}*h*E)")
        terms.append(f"    V[i+{j-1}*n]=axpy(d,C{j},{t});")
    step=step[:start]+"\n".join(terms)+"\n"+step[end:]
    start=step.index("                V[i]=axpy(v,C1,")
    end=step.index("                w[i]=times(w[i],r);",start)
    repair=[f"                V[i+{j}*n]=axpy(v,C{j+1},V[i+{j}*n]);" for j in range(len(c))]
    step=step[:start]+"\n".join(repair)+"\n"+step[end:]
    step=change(step,"V[i]={};V[i+n]={};V[i+2*n]={};",
                "".join(f"V[i+{j}*n]={{}};" for j in range(len(c))))
    return "\n".join((OPS.read_text(),EDGE.read_text(),header,
          f"constexpr int WIDTH={width},TILES={tiles},NGRID=64;",
          SPIN.read_text(),(HERE/"colors.cu").read_text(),step))
