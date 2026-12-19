// Rolling descriptor reuses the original p43 planner. The new global clock resides
// in the decoder. Slot identity is needed for the latest three records only.
template<bool paired> __device__ void rollConv(
 const int*d,const float4*raw,const float4*w,float4*hist,float4*out,const long long*step){
    int i=blockIdx.y;
    int j=paired?((d[B+i]>>20)&63)-1:-1;
    if(j>=0 && j<i)return;
    int t=int(*step)&3;
    int dep=d[13*B+2];
    int lane=blockIdx.x*128+threadIdx.x;
    float4 f[4],v[3];
    int prev[3];
    #pragma unroll
    for(int z=0;z<4;z++)f[z]=w[z*N4+lane];
    #pragma unroll
    for(int m=0;m<(paired?2:1);m++){
        int beam=m?j:i;
        if(beam>=0){
            float4 r=raw[beam*Q4+lane];
            hist[(((t+3)&3)*B+beam)*N4+lane]=r;
            float4 s=make_float4(r.x*f[3].x,r.y*f[3].y,r.z*f[3].z,r.w*f[3].w);
            #pragma unroll
            for(int k=0;k<3;k++){
                int id=dep>k?d[(4+dep-1-k)*B+beam]%B:0;
                if(!m||prev[k]!=id)v[k]=hist[(((t+2-k)&3)*B+id)*N4+lane];
                prev[k]=id;
                s=addtap(s,v[k],f[2-k]);
            }
            out[beam*N4+lane]=s;
        }
    }
}
#define LINK(name,b) extern "C" __global__ void name(const int*d,const float4*raw,const float4*w,float4*hist,float4*out,const long long*step){rollConv<b>(d,raw,w,hist,out,step);}
LINK(linked,false)
LINK(sibling,true)
