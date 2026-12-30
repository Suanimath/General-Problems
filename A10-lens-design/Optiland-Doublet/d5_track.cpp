// Serial execution of the CUDA trial policy. CPU only.
extern "C" void track5(double*x0,const double*g,const int*s,const double*p,int B,int N,
    int steps,double eps,double amin,double mu,double damp,double limit,double h,
    int mode,double cap,double*info,double*score,int*counts){
    int M=N*18+NC;
    std::vector<double> mem((2*9+3)*M+81+2*NZ+2+9);
    double *Y=mem.data(),*W=Y+9*M,*U=W+9*M,*prev=U+M,*delta=prev+M,*H=delta+M,*dir=H+81,
           *prod=dir+NZ,*T=prod+NZ+2;
    for(int b=0;b<B;b++){
        double *x=x0+b*9,*out=info+b*32;
        int *ct=counts+b*8;
        int S=s[b],reps=8+(S==4),status[9]={},acc=0,shortok=0,pos=0;
        double d=damp;
        for(int step=0;step<steps;step++){
            for(int k=0;k<reps;k++){
                threadIdx.x=k;
                eval4(x,g+b*6,&S,p,N,1,reps,eps,amin,h,Y,W,out,status);
            }
            threadIdx.x=0;
            normal4(Y,status,H,1,reps,M,h);
            trial4(x,&S,Y,status,H,T,&d,1,reps,M,h,mu,limit,eps,1,0,0.);
            if(mode){
                bend5(Y,status,&S,1,reps,M,prev,dir,&pos,h,mode,delta);
                for(int k=0;k<NZ+2;k++){
                    threadIdx.x=k;
                    contract5(Y,status,&S,1,reps,M,&pos,delta,h,mode,prod);
                }
                threadIdx.x=0;
                correct5(x,&S,Y,status,H,T,&d,1,reps,M,h,mu,limit,eps,dir,&pos,delta,prod,mode,cap,ct);
            }
            eval4(T,g+b*6,&S,p,N,1,1,eps,amin,h,U,W,out,&shortok);
            if(mode)keep5(x,T,&S,Y,U,status,&shortok,1,reps,M,mu,prev,dir,&pos,ct);
            accept4(x,T,Y,U,&d,&acc,1,reps,M,mu);
        }
        threadIdx.x=0;
        eval4(x,g+b*6,&S,p,N,1,1,eps,amin,h,U,W,out,&shortok);
        final4(x,U,out,score+b,&acc,1,M,mu,steps,reps);
        out[31]=d;
    }
}
}

