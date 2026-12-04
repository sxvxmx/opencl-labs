#ifndef SPH_OPENCL_HH
#define SPH_OPENCL_HH

inline constexpr const char *sph_source = R"(
#define TILE 64

typedef struct {
    float2 position;
    float2 velocity;
    float2 force;
    float density;
    float pressure;
} Particle;

kernel void compute_density_and_pressure(global Particle* particles, int count,
                                         float radius, float density_factor,
                                         float gas_const, float rest_density) {
    const int i = get_global_id(0), lane = get_local_id(0);
    const float2 position = i<count ? particles[i].position : (float2)(0);
    const float radius_sq = radius*radius;
    local float2 neighbors[TILE];
    float sum = 0;
    for (int base=0; base<count; base+=TILE) {
        if (base+lane<count) { neighbors[lane] = particles[base+lane].position; }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j=0; j<min(TILE,count-base); ++j) {
            const float2 delta = neighbors[j]-position;
            const float q = fmax(0.0f,radius_sq-dot(delta,delta));
            sum += density_factor*q*q*q;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i<count) {
        particles[i].density = sum;
        particles[i].pressure = gas_const*(sum-rest_density);
    }
}

kernel void compute_forces(global Particle* particles, int count, float radius,
                           float pressure_factor, float viscosity_factor, float2 gravity) {
    const int i = get_global_id(0), lane = get_local_id(0);
    const float2 position = i<count ? particles[i].position : (float2)(0);
    const float2 velocity = i<count ? particles[i].velocity : (float2)(0);
    const float pressure = i<count ? particles[i].pressure : 0;
    const float radius_sq = radius*radius;
    local float2 positions[TILE], velocities[TILE], density_pressure[TILE];
    float2 pressure_force = (float2)(0), viscosity_force = (float2)(0);
    for (int base=0; base<count; base+=TILE) {
        if (base+lane<count) {
            const int j = base+lane;
            positions[lane] = particles[j].position;
            velocities[lane] = particles[j].velocity;
            density_pressure[lane] = (float2)(particles[j].density,particles[j].pressure);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j=0; j<min(TILE,count-base); ++j) {
            const float2 delta = positions[j]-position;
            const float distance_sq = dot(delta,delta);
            if (i!=base+j && distance_sq>0 && distance_sq<radius_sq) {
                const float distance = sqrt(distance_sq);
                const float2 dp = density_pressure[j];
                const float q = radius-distance;
                pressure_force += delta * (pressure_factor*(pressure+dp.y)*q*q/(distance*dp.x));
                viscosity_force += (velocities[j]-velocity)*(viscosity_factor*q/dp.x);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i<count) {
        particles[i].force = pressure_force+viscosity_force+gravity*particles[i].density;
    }
}

kernel void compute_positions(global Particle* particles, int count,
                              float time_step, float radius, float damping, float2 extent) {
    const int i = get_global_id(0);
    if (i>=count) { return; }
    Particle p = particles[i];
    p.velocity += time_step*p.force/p.density;
    p.position += time_step*p.velocity;
    if (p.position.x<radius || p.position.x>extent.x-radius) { p.velocity.x *= damping; }
    if (p.position.y<radius || p.position.y>extent.y-radius) { p.velocity.y *= damping; }
    p.position = clamp(p.position,(float2)(radius),extent-radius);
    particles[i] = p;
}
)";
#endif
