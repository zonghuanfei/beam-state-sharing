// Full-state and ReplaySSM native decode kernels update a private slot in place.
// One child of a parent reuses its slot; only additional children need copies.
// All state reads finish before the first in-place model update.
#define NC (16*8*257)
extern "C" __global__ void layout(const int*p,const int*old,int*out,int*slots,int*position,signed char*flush,const long long*step){
    plan<32>(p,old,out);
    int i=threadIdx.x;
    if(i>=B)return;
    slots[i]=out[2*B+i]+1;
    int cursor=(*step-32)%9;
    if(cursor<0)cursor=0;
    position[i]=cursor;flush[i]=cursor==8;
}
extern "C" __global__ void branch(float4 *m,float4 *history,const int*d,const int*pos){
    int i=blockIdx.y%B;
    int layer=blockIdx.y/B;
    int src=d[i],dst=d[2*B+i];
    if(src==dst)return;
    int v=blockIdx.x*128+threadIdx.x;
    #pragma unroll
    for(int j=0;j<16;j++){
        int k=v+4096*j;
        m[((layer+1)*B+dst)*(W/4)+k]=m[((layer+1)*B+src)*(W/4)+k];
    }
    if(history!=m&&*pos){
        for(int j=v;j<NC/4;j+=4096){
            history[(layer*(B+1)+dst+1)*(NC/4)+j]=history[(layer*(B+1)+src+1)*(NC/4)+j];
        }
    }
}
