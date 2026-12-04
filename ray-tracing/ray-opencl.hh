#ifndef RAY_OPENCL_HH
#define RAY_OPENCL_HH

inline constexpr const char *ray_source = R"(
uint random_bits(uint* state) {
    uint x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

float uniform(uint* state) {
    return (random_bits(state) >> 8)*0x1p-24f;
}

float3 random_on_sphere(uint* state) {
    float4 x;
    float length_sq;
    do {
        x.x = 2*uniform(state)-1;
        x.y = 2*uniform(state)-1;
        x.z = 2*uniform(state)-1;
        x.w = 2*uniform(state)-1;
        length_sq = dot(x,x);
    } while (length_sq>=1 || length_sq==0);
    return (float3)(2*(x.y*x.w+x.x*x.z), 2*(x.z*x.w-x.x*x.y),
                     x.x*x.x+x.w*x.w-x.y*x.y-x.z*x.z)/length_sq;
}

float3 trace(float3 origin, float3 direction, global const float4* spheres,
             int sphere_count, uint* rng) {
    float factor = 1;
    for (int depth=0; depth<50; ++depth) {
        float nearest = MAXFLOAT;
        int hit = -1;
        const float a = dot(direction,direction);
        for (int i=0; i<sphere_count; ++i) {
            const float4 sphere = spheres[i];
            const float3 oc = origin-sphere.xyz;
            const float b = dot(oc,direction);
            const float c = dot(oc,oc)-sphere.w*sphere.w;
            const float disc = b*b-a*c;
            if (disc>0) {
                const float d = sqrt(disc);
                float t = (-b-d)/a;
                if (t<=1e-3f) { t = (-b+d)/a; }
                if (t>1e-3f && t<nearest) { nearest = t; hit = i; }
            }
        }
        if (hit<0) { break; }
        const float4 sphere = spheres[hit];
        origin += nearest*direction;
        direction = (origin-sphere.xyz)/sphere.w+random_on_sphere(rng);
        factor *= 0.5f;
    }
    const float t = 0.5f*(normalize(direction).y + 1);
    return factor*mix((float3)(1), (float3)(0.5f,0.7f,1),t);
}

kernel void render(global float* pixels, global const float4* spheres, int sphere_count,
                    int width, int height, int rays, uint frame,
                    float4 origin, float4 corner, float4 horizontal, float4 vertical) {
    const size_t i = get_global_id(0);
    if (i>=(size_t)width*height) { return; }
    uint seed = (uint)i ^ (frame*0x9e3779b9u);
    seed = (seed^(seed>>16))*0x7feb352du;
    seed = (seed^(seed>>15))*0x846ca68bu;
    seed = (seed^(seed>>16)) | 1u;
    const int x = i%width, y = i/width;
    float3 sum = (float3)(0);
    for (int ray=0; ray<rays; ++ray) {
        float u = (x+uniform(&seed))/width;
        float v = (y+uniform(&seed))/height;
        const float3 dir = corner.xyz + u*horizontal.xyz + v*vertical.xyz;
        sum += trace(origin.xyz,dir,spheres,sphere_count,&seed);
    }
    vstore3(sqrt(sum/rays),i,pixels);
}
)";
#endif
