// One CTA builds a forest of balanced binary reader groups for the entire network.
// Nodes at level L span 2^L readers. Only full nodes can consume a record once.
#define LIMIT 8
#define NODE (LIMIT+1)
#define ROOT ((NODE+4)*B)
#define CNT (ROOT+B)
#define DIV (B/32)
template<int L,bool ordered> __device__ void makeplan(const int* par,int* d){
    const int i=threadIdx.x;
    const int depth=d[CNT];
    const int parent=par[i];
    int path[LIMIT];
    #pragma unroll
    for(int j=0;j<LIMIT;j++)path[j]=(j<depth?d[j*B+parent]:-1);
    __syncthreads();
    #pragma unroll
    for(int j=0;j<LIMIT;j++)if(j<=depth)d[j*B+i]=(j==depth?i:path[j]);
    bool left=true;
    int height=depth;
    __shared__ unsigned bins[B][DIV];
    __shared__ int count;
    if(i==0){d[CNT]=depth+1;count=0;}
    #pragma unroll
    for(int s=0;s<L;s++){
        int other=-1,join=0;
        if(ordered){
            if(left){
                other=i^(1<<s);
                left=other>i;
            }
            __syncthreads();
            if(left){
                for(int j=0;j<depth;j++){
                    bool ok=true;
                    #pragma unroll
                    for(int x=1;x<(1<<(s+1));x++){
                        if(path[j]!=d[j*B+i+x])ok=false;
                    }
                    if(!ok)break;
                    join=j+1;
                }
            }
        }else{
            for(int j=depth;j>=0;j--){
                #pragma unroll
                for(int v=0;v<DIV;v++)bins[i][v]=0;
                __syncthreads();
                bool live=left && other<0 && j<=height;
                int group=j?path[j-1]:0;
                if(live)atomicOr(&bins[group][i/32],1u<<(i%32));
                __syncthreads();
                if(live){
                    int before=0,lo=-1,hi=B;
                    #pragma unroll
                    for(int v=0;v<DIV;v++){
                        unsigned w=bins[group][v];
                        unsigned a=(v<i/32?w:(v>i/32?0u:w&((1u<<(i%32))-1)));
                        unsigned b=(v>i/32?w:(v<i/32?0u:w&~((1u<<(i%32))|((1u<<(i%32))-1))));
                        before+=__popc(a);
                        if(a)lo=32*v+31-__clz(a);
                        if(b && hi==B)hi=32*v+__ffs(b)-1;
                    }
                    if(before&1){other=lo;left=false;}
                    else if(hi<B){other=hi;join=j;}
                }
                __syncthreads();
            }
        }
        if(left){height=join;d[(NODE+s)*B+i]=(join<<16)|other;}
    }
    __syncthreads();
    if(left){
        if(L==0||ordered)d[ROOT+(i>>L)]=i;
        else d[ROOT+atomicAdd(&count,1)]=i;
    }
}
#define PL(l) extern "C" __global__ void rank##l(const int*p,int*d){makeplan<l,true>(p,d);} \
extern "C" __global__ void tree##l(const int*p,int*d){makeplan<l,false>(p,d);}
PL(0) PL(1) PL(2) PL(3)
struct Reader {
    const int*d;
    float*log;
    const float4 *q,*k;
    const float *v,*a,*b;
    float*y;
    int dep,h,lane,off;
    __device__ __forceinline__ void replay(float4 *x,int i,int lo,int hi){
        #pragma unroll 1
        for(int j=lo;j<hi;j++){
            const float* u=log+((j*B+d[j*B+i])*H+h)*260;
            float4 key=((const float4*)u)[lane];
            float decay=u[256];
            #pragma unroll
            for(int r=0;r<R;r++)x[r]=inject(scaled(x[r],decay),key,u[128+off+r]);
        }
    }
    __device__ __forceinline__ void finish(float4 *s,int i){
        int u=i*H+h;
        float *out=log+(dep*B*H+u)*260;
        float4 key=k[u*32+lane],query=q[u*32+lane];
        float decay=a[u],beta=b[u];
        if(off==0){
            ((float4*)out)[lane]=key;
            if(!lane)out[256]=decay;
        }
        #pragma unroll
        for(int r=0;r<R;r++){
            float4 m=scaled(s[r],decay);
            float diff=(v[u*D+off+r]-sum(dot4(m,key)))*beta;
            float4 res=inject(m,key,diff);
            float ans=sum(dot4(res,query));
            if(!lane){out[128+off+r]=diff;y[u*D+off+r]=ans;}
        }
    }
    template<int L> __device__ __forceinline__ void walk(const float4*base,int i,int first){
        float4 x[R];
        #pragma unroll
        for(int r=0;r<R;r++)x[r]=base[r];
        int node=d[(NODE+L-1)*B+i],cut=node>>16;
        replay(x,i,first,cut);
        #pragma unroll 1
        for(int c=0;c<2;c++)walk<L-1>(x,c?(node&65535):i,cut);
    }
};
template<> __device__ __forceinline__ void Reader::walk<0>(const float4 *base,int i,int first){
    float4 x[R];
    #pragma unroll
    for(int r=0;r<R;r++)x[r]=base[r];
    replay(x,i,first,dep);
    finish(x,i);
}
template<int L> __device__ void compute(const float4 *base,float* log,const int *d,
     const float4*q,const float4*k,const float*v,const float*a,const float*b,float*y){
    int row=(blockIdx.x*4+threadIdx.x/32)*R;
    int lane=threadIdx.x&31;
    int i=d[ROOT+blockIdx.y];
    Reader rd={d,log,q,k,v,a,b,y,d[CNT]-1,row/D,lane,row%D};
    float4 x[R];
    #pragma unroll
    for(int j=0;j<R;j++)x[j]=base[(row+j)*32+lane];
    rd.walk<L>(x,i,0);
}
#define BODY(l) extern "C" __global__ void group##l(const float4*s,float*log,const int *d, \
    const float4*q,const float4*k,const float*v,const float*a,const float*b,float*y){compute<l>(s,log,d,q,k,v,a,b,y);}
BODY(0) BODY(1) BODY(2) BODY(3)
