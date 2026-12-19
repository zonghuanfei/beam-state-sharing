// A four-slot cyclic input buffer. Three prior generations remain live during this step.
// d can be the short-horizon recurrent plan or a separate three-tap ancestry index.
#define N4 1536
#define Q4 2056
#define IR (13*B)
#define NCNT (14*B)
extern "C" __global__ void taps(const int*parent,int*d){
    int i=threadIdx.x,p=parent[i],t=d[NCNT];
    int prev=d[p],prev2=d[B+p];
    __syncthreads();
    d[i]=p;d[B+i]=prev;d[2*B+i]=prev2;
    d[3*B+i]=p;d[4*B+i]=prev;d[5*B+i]=prev2;
    if(i==0)d[NCNT]=t+1;
}
__device__ __forceinline__ float4 addtap(float4 s,float4 x,float4 w){
    return make_float4(__fadd_rn(__fmul_rn(x.x,w.x),s.x),__fadd_rn(__fmul_rn(x.y,w.y),s.y),
                       __fadd_rn(__fmul_rn(x.z,w.z),s.z),__fadd_rn(__fmul_rn(x.w,w.w),s.w));
}
template<int D,int M> __device__ __forceinline__ void conv4(const int*d,const float4*raw,const float4*w,float4*hist,float4*out){
    const int lane=blockIdx.x*128+threadIdx.x;
    const int gid=blockIdx.y;
    const int t=d[NCNT]-1;
    int item[1<<D];item[0]=D?d[IR+gid]:gid;
    #pragma unroll
    for(int level=D-1;level>=0;level--){
        #pragma unroll
        for(int m=0;m<(1<<D);m++)
            if((m&((2<<level)-1))==0)item[m+(1<<level)]=d[(9+level)*B+item[m]]&65535;
    }
    float4 f[4],x[3];
    int last[3]={-1,-1,-1};
    #pragma unroll
    for(int j=0;j<4;j++)f[j]=w[j*N4+lane];
    #pragma unroll
    for(int m=0;m<(1<<D);m++){
        int i=item[m];
        float4 v=raw[i*Q4+lane];
        hist[(((t+3)&3)*B+i)*N4+lane]=v;
        float4 s=make_float4(v.x*f[3].x,v.y*f[3].y,v.z*f[3].z,v.w*f[3].w);
        #pragma unroll
        for(int j=0;j<3;j++){
            int idx=0;
            if(t>j){
                if(M==0)idx=d[(t-1-j)*B+i];
                else if(M==1)idx=d[(3+j)*B+i];
                else idx=d[(4+t-1-j)*B+i]%B;
            }
            if(m==0||last[j]!=idx)x[j]=hist[(((t+2-j)&3)*B+idx)*N4+lane];
            last[j]=idx;
            s=addtap(s,x[j],f[2-j]);
        }
        out[i*N4+lane]=s;
    }
}
#define CONV(name,D,M) extern "C" __global__ void name(const int*d,const float4*raw,const float4*w,float4*hist,float4*out){conv4<D,M>(d,raw,w,hist,out);}
CONV(indexed,0,0) CONV(reuse1,1,0) CONV(reuse2,2,0) CONV(reuse3,3,0)
CONV(detach,0,1)
