// Single-request, fixed-horizon decode after P prompt tokens. Workspace is in the
// masked end of the preallocated dense KV array. All values must be finite.
extern "C" __global__ void ancestry(const int*parent,int*d,const long long*index){
    int i=threadIdx.x;
    if(i>=B)return;
    int t=int(*index)-P;
    if(t<0||t>=T)return;
    int q=parent[i];
    for(int j=0;j<t;j++){
        int k=d[j*B+q];
        __syncthreads();
        d[j*B+i]=k;
    }
    d[t*B+i]=i;
}
extern "C" __global__ void stitch(float4*mem,const float4*k,const float4*v,const int*d,const long long*index){
    int i=blockIdx.y;
    int t=int(*index)-P;
    if(t<0||t>=T)return;
    int j=blockIdx.x/2, h=(blockIdx.x%2)*2+threadIdx.x/64,a=threadIdx.x%64;
    int kv=h>=2;
    float4 *dst=mem+(i*4+h)*C*64+a;
    if(j==0){
        float4 z=kv?v[i*1280+(h-2)*64+a]:k[i*128+h*64+a];
        dst[(P+t)*64]=z;
        if(t+1<T)dst[(C-1-t)*64]=z;
    }
    if(t==0){
        if(i && j<P)dst[j*64]=mem[(h*C+j)*64+a];
    }else if(j<t){
        int parent=d[j*B+i];
        dst[(P+j)*64]=mem[((parent*4+h)*C+C-1-j)*64+a];
    }
}
