// Expand one material block after orthogonal elimination of every
// undecided lens. Each input row is a prefix in *search* order.
// File is also used with tiny exhaustive fixtures. All costs are FP64.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

struct Record {
    double score;
    int parent, choice;
    bool operator<(Record const &b) const {
        if(score!=b.score)return score<b.score;
        if(parent!=b.parent)return parent<b.parent;
        return choice<b.choice;
    }
};
extern "C" int next_block(int n,int k,int take,const double*base,
 const double*vec,const double*choices,const double*price,int per,
 double*val,int*parent,int*idx,double*pruned,std::int64_t*stats) {
    if(n<1||k<1||take<1||per<1)return -1;
    const double inf=std::numeric_limits<double>::infinity();
    double cut=inf,discard=inf;
    std::int64_t examined=0,trim=0;
    std::priority_queue<Record> best;
    std::vector<Record> row;
    row.reserve(k);
    for(int i=0;i<n;i++){
        if(base[i]>cut){
            discard=std::min(discard,base[i]);continue;
        }
        double u=vec[3*i],v=vec[3*i+1],w=vec[3*i+2];
        row.clear();
        for(int j=0;j<k;j++){
            if(base[i]+price[j]>cut){
                discard=std::min(discard,base[i]+price[j]);break;
            }
            ++examined;
            double a=u+choices[3*j],b=v+choices[3*j+1],c=w+choices[3*j+2];
            double l=base[i]+price[j]+a*a+b*b+c*c;
            if(l<=cut)row.push_back({l,i,j});
            else discard=std::min(discard,l);
        }
        if((int)row.size()>per){
            std::nth_element(row.begin(),row.begin()+per,row.end());
            discard=std::min(discard,row[per].score);
            trim+=row.size()-per;
            row.resize(per);
        }
        for(auto const &r:row){
            if(r.score>cut){discard=std::min(discard,r.score);continue;}
            if((int)best.size()==take){
                discard=std::min(discard,best.top().score);best.pop();
            }
            best.push(r);
            if((int)best.size()==take)cut=best.top().score;
        }
    }
    int size=best.size();
    for(int i=size-1;i>=0;i--){
        auto p=best.top();best.pop();
        val[i]=p.score;parent[i]=p.parent;idx[i]=p.choice;
    }
    *pruned=discard;stats[0]=examined;stats[1]=trim;
    return size;
}
