#ifndef B
#define B 16
#endif
#ifndef R
#define R 4
#endif
#define H 16
#define D 128
#define W (H*D*D)
typedef unsigned long long U64;
__device__ __forceinline__ int nth(U64 mask,int n){
    int pos=0;
    #pragma unroll
    for(int shift=32;shift>0;shift/=2){
        int z=__popcll(mask & ((1ull<<shift)-1));
        if(n>=z){pos+=shift;mask>>=shift;n-=z;}
    }
    return pos;
}
// Keep the outgoing map in desc[2*B:3*B]. No host reads of dynamic sizes.
template<int F> __device__ void plan(const int *parent,const int *old,int *desc){
    if(threadIdx.x>=B)return;
    constexpr unsigned full=(unsigned)((1ull<<B)-1);
    int i=threadIdx.x;
    int src=old[2*B+parent[i]];
    unsigned family=__match_any_sync(full,src);
    int rank=__popc(family&((1u<<i)-1)),n=__popc(family);
    U64 sources=1ull<<src;
    #pragma unroll
    for(int w=B/2;w;w>>=1)sources|=__shfl_xor_sync(full,sources,w);
    bool extra=rank!=0 || n>F;
    unsigned all=__ballot_sync(full,extra);
    int free_id=__popc(all&((1u<<i)-1));
    int dest=extra?nth(~sources,free_id):src;
    unsigned group=0;
    if(rank%F==0){
        unsigned tail=family&(0xffffffffu<<i);
        if(n<=F||n-rank<=F)group=tail;
        else{
            #pragma unroll
            for(int j=0;j<F;j++){unsigned z=tail&(-tail);group|=z;tail^=z;}
        }
    }
    desc[i]=src;desc[B+i]=group;desc[2*B+i]=dest;
}
#define NEWPLAN(n) extern "C" __global__ void plan##n(const int*p,const int*old,int*out){plan<n>(p,old,out);}
NEWPLAN(1)
NEWPLAN(2)
NEWPLAN(4)
NEWPLAN(32)
__device__ __forceinline__ float dot4(float4 x,float4 k){
    return __fmaf_rn(x.w,k.w,__fmaf_rn(x.z,k.z,__fmaf_rn(x.y,k.y,__fmul_rn(x.x,k.x))));
}
__device__ __forceinline__ float sum(float x){
    #pragma unroll
    for(int i=16;i>0;i/=2)x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
__device__ __forceinline__ float4 scaled(float4 x,float a){
    return make_float4(x.x*a,x.y*a,x.z*a,x.w*a);
}
__device__ __forceinline__ float4 inject(float4 x,float4 k,float v){
    return make_float4(__fmaf_rn(k.x,v,x.x),__fmaf_rn(k.y,v,x.y),__fmaf_rn(k.z,v,x.z),__fmaf_rn(k.w,v,x.w));
}
// Each warp exclusively owns a set of value rows across all children in its group.
template<int mode> __device__ __forceinline__ void advance(
        const float4 *old, float4 *out, const int *desc,
        const float4 *q,const float4 *k,const float *v,
        const float *decay,const float *beta,float*y){
    int i=blockIdx.y;
    unsigned peers=mode==2?(unsigned)desc[B+i]:(1u<<i);
    if(!peers)return;
    int slot=mode==0?i:desc[i];
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    int row=(blockIdx.x*4+warp)*R;
    int h=row/D,off=row%D;
    float4 s[R];
    #pragma unroll
    for(int j=0;j<R;j++)s[j]=old[(slot*H*D+row+j)*32+lane];
    do{
        int c=mode==2?__ffs(peers)-1:i;
        int dest=mode==2?desc[2*B+c]:c;
        int u=c*H+h;
        float a=decay[u],b=beta[u];
        float4 q0=q[u*32+lane],k0=k[u*32+lane];
        float values[R];
        #pragma unroll
        for(int j=0;j<R;j++){
            float4 base=scaled(s[j],a);
            float r=(v[u*D+off+j]-sum(dot4(base,k0)))*b;
            float4 next=inject(base,k0,r);
            out[(dest*H*D+row+j)*32+lane]=next;
            values[j]=sum(dot4(next,q0));
        }
        if(lane==0){
            #pragma unroll
            for(int j=0;j<R;j++)y[u*D+off+j]=values[j];
        }
        if(mode!=2)break;
        peers&=peers-1;
    }while(peers);
}
#define ADV(name,m) extern "C" __global__ void name( \
        const float4*s,float4*o,const int*d,const float4*q,const float4*k,const float*v, \
        const float*a,const float*b,float*y){advance<m>(s,o,d,q,k,v,a,b,y);}
ADV(in_place,0)
ADV(direct,1)
ADV(grouped,2)
extern "C" __global__ void reorder(const float4 *s,float4 *o,const int *parent){
    int j=blockIdx.x*128+threadIdx.x;
    o[blockIdx.y*(W/4)+j]=s[parent[blockIdx.y]*(W/4)+j];
}
