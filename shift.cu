// Control: fused convolution and beam gather with conventional three-row writeback.
// Rotate a single spare layer across the GDN stack to avoid in-place conflicts.
extern "C" __global__ void shifted(const int*parent,const float4*raw,const float4*w,
                                  float4*base,float4*out,const long long*step,const int*layer){
    int t=(*step<32)?0:int(*step-32);
    int src=(*layer+18*t)%19,dst=(src+18)%19;
    int x=blockIdx.x*128+threadIdx.x,i=blockIdx.y;
    float4*prev=base+(src*B+parent[i])*3*N4+x;
    float4*next=base+(dst*B+i)*3*N4+x;
    float4 r=raw[i*Q4+x],f=w[3*N4+x];
    float4 s=make_float4(r.x*f.x,r.y*f.y,r.z*f.z,r.w*f.w);
    float4 a=prev[N4*2],b=prev[N4],c=prev[0];
    s=addtap(s,a,w[2*N4+x]);
    s=addtap(s,b,w[N4+x]);
    s=addtap(s,c,w[x]);
    next[0]=b;next[N4]=a;next[2*N4]=r;
    out[i*N4+x]=s;
}
