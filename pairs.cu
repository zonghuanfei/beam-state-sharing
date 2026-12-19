// Pack one peer and one shared depth in the high bits of d[B+i].
// The compact output has exactly the same number of bytes as the fixed plan.
template<int K,int policy> __device__ void pair_plan(const int *p,const int*prev,int*o){
    constexpr unsigned full=(unsigned)((1ull<<B)-1);
    int i=threadIdx.x;
    if(i>=B)return;
    int parent=p[i], depth=prev[13*B],clk=prev[13*B+1];
    int shift=prev[13*B+3], skip=prev[13*B+5];
    int from=prev[2*B+parent], begin=(prev[B+parent]>>16)&15;
    int checkpoint=0,boundary=0;
    bool fold=depth==2*K;
    unsigned members=0,bit=1u<<i;
    int path[2*K];
    #pragma unroll
    for(int j=0;j<2*K;j++){
        int z=-1;
        if(j<depth){
            z=(j+1==depth)?prev[12*B+parent]:prev[(4+j+skip)*B+parent];
            o[(4+j)*B+i]=z;
            if(j==K-1&&fold){
                checkpoint=z%B; members=__match_any_sync(full,z); boundary=K;
            }
            if(j>=K&&fold&&(policy==3||policy==4||policy==5)){
                unsigned m=__match_any_sync(full,z);
                if(m==members)boundary=j+1;
            }
        }
        path[j]=z;
    }
    int next=fold?boundary-K:begin;
    int peer=-1,join=begin;
    int limit=fold?K:depth;
    if(policy!=0 && policy!=5){
        #pragma unroll
        for(int j=2*K;j>=0;j--){
            if(j<=limit && (policy==2 || policy==3 || j==0)){
                int key=j?path[j-1]:from;
                unsigned same=__match_any_sync(full,key);
                unsigned open=__ballot_sync(full,peer<0);
                unsigned eligible=same&open;
                if(peer<0 && (j==0 || j>begin)){
                    unsigned lower=eligible&(bit-1), higher=eligible&~(bit|(bit-1));
                    if(__popc(lower)&1)peer=31-__clz(lower);
                    else if(higher)peer=__ffs(higher)-1;
                    if(peer>=0 && j)join=j;
                }
            }
        }
        if(policy==1 || policy==4){
            #pragma unroll
            for(int j=0;j<2*K;j++){
                int z=__shfl_sync(full,path[j],peer>=0?peer:i);
                if(peer>=0 && j<limit && z==path[j] && j>=begin)join=j+1;
            }
        }
    }
    o[i]=from;
    o[B+i]=begin+(boundary<<8)+(next<<16)+((peer+1)<<20)+(join<<26);
    o[2*B+i]=fold?checkpoint:from;
    o[3*B+i]=fold && (__ffs(members)-1==i);
    o[12*B+i]=clk*B+i;
    if(i==0){
        o[13*B]=fold?K+1:depth+1;
        o[13*B+1]=(clk+1)%(2*K+1);
        o[13*B+2]=depth;
        o[13*B+3]=fold?(shift+18)%19:shift;
        o[13*B+4]=shift;
        o[13*B+5]=fold?K:0;
    }
}
#define PAIR(k,m) extern "C" __global__ void pair##k##m(const int*p,const int*prev,int*o){pair_plan<k,m>(p,prev,o);}
PAIR(2,0) PAIR(2,1) PAIR(2,2) PAIR(2,3)
PAIR(4,0) PAIR(4,1) PAIR(4,2) PAIR(4,3) PAIR(4,4) PAIR(4,5)

__device__ __forceinline__ void replay(float4* s,int lo,int hi,const int *d,int c,int h,int lane,int off,const float*logs){
    #pragma unroll 1
    for(int t=lo;t<hi;t++){
        const float*r=logs+(d[(4+t)*B+c]*H+h)*260;
        float4 key=((const float4*)r)[lane];
        float decay=r[256];
        #pragma unroll
        for(int j=0;j<R;j++)s[j]=inject(scaled(s[j],decay),key,r[128+off+j]);
    }
}
extern "C" __global__ void duo(float4 *state, float *logs,const int *d,const int *layer,
    const float4 *q,const float4*k,const float*v,const float*a,const float*b,float*y){
    int i=blockIdx.y;
    int spec=d[B+i];
    int peer=((spec>>20)&63)-1;
    if(peer>=0&&peer<i)return;
    int begin=spec&15,join=spec>>26;
    int depth=d[13*B+2];
    int lane=threadIdx.x%32;
    int row=(blockIdx.x*4+threadIdx.x/32)*R;
    int h=row/D,off=row%D;
    int src=d[i]+((*layer+d[13*B+4])%19)*B;
    float4 x[R];
    #pragma unroll
    for(int j=0;j<R;j++)x[j]=state[(src*H*D+row+j)*32+lane];
    replay(x,begin,join,d,i,h,lane,off,logs);
    #pragma unroll 1
    for(int z0=0;z0<(peer<0?1:2);z0++){
        int c=z0?peer:i,end=(d[B+c]>>8)&15;
        float4 s[R];
        #pragma unroll
        for(int j=0;j<R;j++)s[j]=x[j];
        replay(s,join,end,d,c,h,lane,off,logs);
        if(d[3*B+c]){
            int dst=d[2*B+c]+((*layer+d[13*B+3])%19)*B;
            #pragma unroll
            for(int j=0;j<R;j++)state[(dst*H*D+row+j)*32+lane]=s[j];
        }
        replay(s,join>end?join:end,depth,d,c,h,lane,off,logs);
        int u=c*H+h;
        float *z=logs+(d[12*B+c]*H+h)*260;
        float4 key=k[u*32+lane],query=q[u*32+lane];
        float decay=a[u],beta=b[u];
        if(off==0){
            ((float4*)z)[lane]=key;
            if(lane==0)z[256]=decay;
        }
        #pragma unroll
        for(int j=0;j<R;j++){
            float4 tmp=scaled(s[j],decay);
            float diff=(v[u*D+off+j]-sum(dot4(tmp,key)))*beta;
            float4 update=inject(tmp,key,diff);
            float ans=sum(dot4(update,query));
            if(lane==0){z[128+off+j]=diff;y[u*D+off+j]=ans;}
        }
    }
}
