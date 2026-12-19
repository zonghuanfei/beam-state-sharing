// Requires beam.cu. Log entry = k[128], residual[128], decay, 3 pad floats.
// Modes 0 = write all to alternate bank, 1 = survivors to alternate bank,
// 2 = all siblings serialized within source, 3 = split the busiest sources first.
template<int K,int M> __device__ void selectPlan(const int *p,const int *prev,int *o){
    int i=threadIdx.x;
    if(i>=B)return;
    constexpr unsigned full=(unsigned)((1ull<<B)-1);
    int depth=prev[9*B],clock=prev[9*B+1],par=p[i],src=prev[2*B+par];
    int side=prev[9*B+3];
    unsigned bit=1u<<i;
    unsigned peers=bit;
    bool write=false;
    int dst=src;
    if(depth==K){
        unsigned family=__match_any_sync(full,par);
        bool leader=__ffs(family)-1==i;
        if(M<2){
            dst=B*(1-side)+(M==0?i:par);
            write=M==0||leader;
        }else{
            unsigned roots=__match_any_sync(full,src);
            int n=__popc(roots);
            bool owner=__ffs(roots)-1==i;
            unsigned owners=__ballot_sync(full,owner);
            unsigned heads=__ballot_sync(full,leader);
            int budget=B-__popc(heads);
            unsigned bits=1u<<src;
            #pragma unroll
            for(int w=B/2;w;w>>=1)bits|=__shfl_xor_sync(full,bits,w);
            bool split=false;
            if(M==3){
                int prior=0;
                #pragma unroll
                for(int j=0;j<B;j++){
                    int nj=__shfl_sync(full,n,j);
                    prior+=((owners>>j)&1) && (nj>n || (nj==n && j<__ffs(roots)-1));
                }
                split=(n>1 && prior<budget);
            }
            if(!split)peers=owner?roots:0;
            bool retain=owner&&!split;
            unsigned needs=__ballot_sync(full,leader&&!retain);
            int rank=__popc(needs&(bit-1));
            int chosen=retain?src:nth((U64)(~bits),rank);
            dst=__shfl_sync(full,chosen,__ffs(family)-1);
            write=leader;
        }
    }
    o[i]=src;o[B+i]=peers;o[2*B+i]=dst;o[3*B+i]=write;
    #pragma unroll
    for(int j=0;j<K;j++){
        if(j<depth)o[(4+j)*B+i]=(j==depth-1)?prev[8*B+par]:prev[(4+j)*B+par];
    }
    o[8*B+i]=clock*B+i;
    if(i==0){
        o[9*B]=depth==K?1:depth+1;
        o[9*B+1]=clock==K?0:clock+1;
        o[9*B+2]=depth;
        o[9*B+3]=(depth==K)?1-side:side;
    }
}
#define DECL(K,M) extern "C" __global__ void choose##K##_##M(const int*p,const int*prev,int*o){selectPlan<K,M>(p,prev,o);}
#define VARIANTS(K) DECL(K,0) DECL(K,1) DECL(K,2) DECL(K,3)
VARIANTS(1)
VARIANTS(2)
VARIANTS(4)
__device__ __forceinline__ float4 apply_log(float4 base,const float *r,int col,int v){
    return inject(scaled(base,r[256]),((const float4*)r)[col],r[128+v]);
}
extern "C" __global__ void advance_lag(
    float4 *state,float *logs,const int *d,
    const float4 *q,const float4*k,const float*v,
    const float*a,const float*b,float*y){
    int id=blockIdx.y;
    unsigned peers=d[B+id];
    if(!peers)return;
    int depth=d[9*B+2];
    int lane=threadIdx.x%32;
    int row=(blockIdx.x*4+threadIdx.x/32)*R;
    int h=row/D,off=row%D;
    int src=d[id];
    float4 x[R];
    #pragma unroll
    for(int j=0;j<R;j++)x[j]=state[(src*H*D+row+j)*32+lane];
    do{
        int c=__ffs(peers)-1;
        float4 s[R];
        #pragma unroll
        for(int j=0;j<R;j++)s[j]=x[j];
        #pragma unroll 1
        for(int t=0;t<depth;t++){
            const float *r=logs+(d[(4+t)*B+c]*H+h)*260;
            float4 key=((const float4*)r)[lane];
            float decay=r[256];
            #pragma unroll
            for(int j=0;j<R;j++)s[j]=inject(scaled(s[j],decay),key,r[128+off+j]);
        }
        if(d[3*B+c]){
            int dst=d[2*B+c];
            #pragma unroll
            for(int j=0;j<R;j++)state[(dst*H*D+row+j)*32+lane]=s[j];
        }
        int u=c*H+h;
        float *z=logs+(d[8*B+c]*H+h)*260;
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
        peers&=peers-1;
    }while(peers);
}
extern "C" __global__ void restore(const float4*state,const float*logs,const int*d,float4*out){
    int i=blockIdx.y;
    int u=blockIdx.x*128+threadIdx.x;
    int h=u/(D*32),v=u/32%D;
    float4 z=state[d[2*B+i]*(W/4)+u];
    int depth=d[9*B];
    for(int t=0;t<depth;t++){
        int entry=t==depth-1?d[8*B+i]:d[(4+t)*B+i];
        z=apply_log(z,logs+(entry*H+h)*260,u%32,v);
    }
    out[i*(W/4)+u]=z;
}
