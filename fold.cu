// Exact replay with a retained suffix. K is the folding interval.
// L is the number of additional, unmerged transitions after refresh.
template<int K,int L> __device__ void foldPlan(const int *p,const int *prev,int*o){
    constexpr unsigned full=(unsigned)((1ull<<B)-1);
    int i=threadIdx.x;
    if(i>=B)return;
    int parent=p[i];
    int depth=prev[13*B],clock=prev[13*B+1],shift=prev[13*B+3],skip=prev[13*B+5];
    int from=prev[2*B+parent];
    bool fold=depth==K+L;
    int checkpoint=0;
    #pragma unroll
    for(int j=0;j<K+L;j++){
        if(j<depth){
            int z=(j+1==depth)?prev[12*B+parent]:prev[(4+j+skip)*B+parent];
            o[(4+j)*B+i]=z;
            if(j==K-1)checkpoint=z%B;
        }
    }
    o[i]=from;
    o[B+i]=1u<<i;
    o[2*B+i]=fold?checkpoint:from;
    o[3*B+i]=fold&&(__ffs(__match_any_sync(full,checkpoint))-1==i);
    o[12*B+i]=clock*B+i;
    if(i==0){
        o[13*B]=fold?L+1:depth+1;
        o[13*B+1]=(clock+1)%(K+L+1);
        o[13*B+2]=depth;
        o[13*B+3]=fold?(shift+18)%19:shift;
        o[13*B+4]=shift;
        o[13*B+5]=fold?K:0;
    }
}
#define FOLD(k,l) extern "C" __global__ void fold##k##l(const int*p,const int*prev,int*o){foldPlan<k,l>(p,prev,o);}
FOLD(2,0)
FOLD(2,1)
FOLD(2,2)
FOLD(4,0)
FOLD(4,1)
FOLD(4,2)
FOLD(4,4)

extern "C" __global__ void recover_fold(const float4*state,const float*logs,const int*d,float4*out,const int*layer){
    int i=blockIdx.y;
    int u=blockIdx.x*128+threadIdx.x;
    int h=u/(D*32),v=u/32%D;
    float4 z=state[(d[2*B+i]+((*layer+d[13*B+3])%19)*B)*(W/4)+u];
    int depth=d[13*B],skip=d[13*B+5];
    for(int t=0;t<depth;t++){
        int entry=t==depth-1?d[12*B+i]:d[(4+skip+t)*B+i];
        z=apply_log(z,logs+(entry*H+h)*260,u%32,v);
    }
    out[i*(W/4)+u]=z;
}
