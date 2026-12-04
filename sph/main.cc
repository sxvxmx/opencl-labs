#include <chrono>
#include <cstddef>
#include <type_traits>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include <GL/glew.h>
#include <GL/glut.h>

#include "opengl.hh"
#include "vector.hh"
#include "sph-opencl.hh"
#include "../opencl-device.hh"

using clock_type = std::chrono::high_resolution_clock;
using float_duration = std::chrono::duration<float>;
using vec2 = Vector<float, 2>;

// Original code: https://github.com/cerrno/mueller-sph
constexpr const float kernel_radius = 16;
constexpr const float particle_mass = 65;
constexpr const float poly6 = 315.f / (65.f * float(M_PI) * std::pow(kernel_radius, 9));
constexpr const float spiky_grad = -45.f / (float(M_PI) * std::pow(kernel_radius, 6));
constexpr const float visc_laplacian = 45.f / (float(M_PI) * std::pow(kernel_radius, 6));
constexpr const float gas_const = 2000.f;
constexpr const float rest_density = 1000.f;
constexpr const float visc_const = 250.f;
constexpr float time_step = 0.0008f;
constexpr float damping = -0.5f;
constexpr const vec2 G(0.f, 12000 * -9.8f);

struct Particle {

    vec2 position;
    vec2 velocity;
    vec2 force;
    float density = 0;
    float pressure = 0;

    Particle() = default;
    inline explicit Particle(vec2 x) : position(x) {}
};

std::vector<Particle> particles;
bool particles_dirty = true;

void generate_particles() {
    std::random_device dev;
    std::default_random_engine prng(dev());
    float jitter = 1;
    std::uniform_real_distribution<float> dist_x(-jitter, jitter);
    std::uniform_real_distribution<float> dist_y(-jitter, jitter);
    float x0 = window_width * 0.25f;
    float x1 = window_width * 0.75f;
    float y0 = window_height * 0.20f;
    float y1 = window_height * 1.00f;
    float step = 1.5f * kernel_radius;
    for (float x = x0; x < x1; x += step) {
        for (float y = y0; y < y1; y += step) {
            particles.emplace_back(vec2{x + dist_x(prng), y + dist_y(prng)});
        }
    }
    particles_dirty = true;
    std::clog << "No. of particles: " << particles.size() << std::endl;
}

void compute_density_and_pressure() {
    const auto kernel_radius_squared = kernel_radius * kernel_radius;
#pragma omp parallel for schedule(static)
    for (auto &a : particles) {
        float sum = 0;
        for (auto &b : particles) {
            auto sd = square(b.position - a.position);
            if (sd < kernel_radius_squared) {
                const float q = kernel_radius_squared - sd;
                sum += particle_mass * poly6 * q * q * q;
            }
        }
        a.density = sum;
        a.pressure = gas_const * (a.density - rest_density);
    }
}

void compute_forces() {
#pragma omp parallel for schedule(static)
    for (auto &a : particles) {
        vec2 pressure_force(0.f, 0.f);
        vec2 viscosity_force(0.f, 0.f);
        for (auto &b : particles) {
            if (&a == &b) {
                continue;
            }
            auto delta = b.position - a.position;
            const float distance_sq = square(delta);
            if (distance_sq > 0 && distance_sq < kernel_radius * kernel_radius) {
                const float r = std::sqrt(distance_sq);
                const float q = kernel_radius - r;
                pressure_force += -(delta / r) * particle_mass * (a.pressure + b.pressure) /
                                  (2.f * b.density) * spiky_grad * (q * q);
                viscosity_force += visc_const * particle_mass * (b.velocity - a.velocity) /
                                   b.density * visc_laplacian * q;
            }
        }
        vec2 gravity_force = G * a.density;
        a.force = pressure_force + viscosity_force + gravity_force;
    }
}

void compute_positions() {
    const float eps = kernel_radius;
#pragma omp parallel for
    for (auto &p : particles) {
        p.velocity += time_step * p.force / p.density;
        p.position += time_step * p.velocity;
        if (p.position(0) - eps < 0.0f) {
            p.velocity(0) *= damping;
            p.position(0) = eps;
        }
        if (p.position(0) + eps > window_width) {
            p.velocity(0) *= damping;
            p.position(0) = window_width - eps;
        }
        if (p.position(1) - eps < 0.0f) {
            p.velocity(1) *= damping;
            p.position(1) = eps;
        }
        if (p.position(1) + eps > window_height) {
            p.velocity(1) *= damping;
            p.position(1) = window_height - eps;
        }
    }
}

void on_display() {
    if (no_screen) {
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    }
    glClear(GL_COLOR_BUFFER_BIT);
    glLoadIdentity();
    gluOrtho2D(0, window_width, 0, window_height);
    glColor4f(0.2f, 0.6f, 1.0f, 1);
    glBegin(GL_POINTS);
    for (const auto &particle : particles) {
        glVertex2f(particle.position(0), particle.position(1));
    }
    glEnd();
    glutSwapBuffers();
    if (no_screen) {
        glReadBuffer(GL_RENDERBUFFER);
    }
    recorder.record_frame();
    if (no_screen) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }
}

struct SphGpu {
    OpenCLDevice device{sph_source};
    cl::Kernel density{device.program, "compute_density_and_pressure"};
    cl::Kernel forces{device.program, "compute_forces"};
    cl::Kernel positions{device.program, "compute_positions"};
    cl::Buffer buffer;
    int count = 0;

    static cl_float2 xy(float x, float y) { return cl_float2{{x, y}}; }

    SphGpu() {
        static_assert(std::is_standard_layout<Particle>::value &&
                          std::is_trivially_copyable<Particle>::value,
                      "Particle must permit raw transfers");
        static_assert(sizeof(Particle) == 8 * sizeof(float) &&
                          offsetof(Particle, velocity) == 2 * sizeof(float) &&
                          offsetof(Particle, force) == 4 * sizeof(float) &&
                          offsetof(Particle, density) == 6 * sizeof(float) &&
                          offsetof(Particle, pressure) == 7 * sizeof(float),
                      "Particle layout must match OpenCL");
        density.setArg(2, kernel_radius);
        density.setArg(3, particle_mass * poly6);
        density.setArg(4, gas_const);
        density.setArg(5, rest_density);
        forces.setArg(2, kernel_radius);
        forces.setArg(3, -particle_mass * spiky_grad / 2.f);
        forces.setArg(4, visc_const * particle_mass * visc_laplacian);
        forces.setArg(5, xy(G(0), G(1)));
        positions.setArg(2, time_step);
        positions.setArg(3, kernel_radius);
        positions.setArg(4, damping);
    }

    void upload() {
        count = particles.size();
        buffer = cl::Buffer(device.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                            size_t(count) * sizeof(Particle), particles.data());
        for (auto *kernel : {&density, &forces, &positions}) {
            kernel->setArg(0, buffer);
            kernel->setArg(1, count);
        }
    }

    void step() {
        const size_t lanes = 64;
        positions.setArg(5, xy(window_width, window_height));
        for (auto *kernel : {&density, &forces, &positions}) {
            device.queue.enqueueNDRangeKernel(*kernel, cl::NullRange,
                                              cl::NDRange(round_work_items(count, lanes)),
                                              cl::NDRange(lanes));
        }
        device.queue.enqueueReadBuffer(buffer, CL_TRUE, 0, size_t(count) * sizeof(Particle),
                                       particles.data());
    }
};

void step_cpu() {
    compute_density_and_pressure();
    compute_forces();
    compute_positions();
}

void print_frame(float dt) {
    std::clog << std::setw(20) << dt << std::setw(20) << 1.f / dt << '\n';
}

void on_idle_cpu() {
    if (particles.empty()) {
        generate_particles();
    }
    const auto start = clock_type::now();
    step_cpu();
    print_frame(float_duration(clock_type::now() - start).count());
    glutPostRedisplay();
}

void on_idle_gpu() {
    static SphGpu gpu;
    if (particles.empty()) {
        generate_particles();
    }
    if (particles_dirty) {
        gpu.upload();
        particles_dirty = false;
    }
    const auto start = clock_type::now();
    gpu.step();
    print_frame(float_duration(clock_type::now() - start).count());
    glutPostRedisplay();
}

void save_snapshot() {
    std::vector<char> image(size_t(window_width) * window_height * 3, char(230));
    const int radius = kernel_radius / 2;
    for (const auto &particle : particles) {
        const auto &position = particle.position;
        if (!std::isfinite(position(0)) || !std::isfinite(position(1))) {
            throw std::runtime_error("Non-finite particle position");
        }
        const int px = int(std::lround(position(0))), py = int(std::lround(position(1)));
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dx = -radius; dx <= radius; ++dx) {
                const int x = px + dx, y = py + dy;
                if (dx * dx + dy * dy <= radius * radius && x >= 0 && x < window_width && y >= 0 &&
                    y < window_height) {
                    const size_t index = 3 * (size_t(window_height - 1 - y) * window_width + x);
                    image[index] = 51;
                    image[index + 1] = char(153);
                    image[index + 2] = char(255);
                }
            }
        }
    }
    std::ofstream out("out.ppm", std::ios::binary);
    out << "P6\n" << window_width << ' ' << window_height << "\n255\n";
    out.write(image.data(), image.size());
    if (!out) {
        throw std::runtime_error("Could not write out.ppm");
    }
    std::ofstream points("positions.csv");
    points << "x,y\n" << std::setprecision(9);
    for (const auto &particle : particles) {
        points << particle.position(0) << ',' << particle.position(1) << '\n';
    }
    if (!points) {
        throw std::runtime_error("Could not write positions.csv");
    }
}

void on_keyboard(unsigned char c, int x, int y) {
    switch (c) {
    case ' ':
        generate_particles();
        break;
    case 'r':
    case 'R':
        particles.clear();
        generate_particles();
        break;
    }
}

void print_column_names() {
    std::clog << std::setw(20) << "Frame duration";
    std::clog << std::setw(20) << "Frames per second";
    std::clog << '\n';
}

void benchmark(bool gpu, int count, int frames) {
    const int columns = int(std::ceil(std::sqrt(count * 0.83)));
    const int rows = (count + columns - 1) / columns;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> jitter(-0.2f, 0.2f);
    particles.reserve(count);
    for (int i = 0; i < count; ++i) {
        const float x = 200.f + (i % columns + 0.5f) * 400.f / columns + jitter(rng);
        const float y = 100.f + (i / columns + 0.5f) * 480.f / rows + jitter(rng);
        particles.emplace_back(vec2{x, y});
    }
    std::unique_ptr<SphGpu> opencl;
    if (gpu) {
        opencl = std::make_unique<SphGpu>();
        opencl->upload();
    }
    std::clog << "No. of particles: " << count << '\n';
    print_column_names();
    for (int frame = 0; frame < frames; ++frame) {
        const auto start = clock_type::now();
        if (gpu) {
            opencl->step();
        } else {
            step_cpu();
        }
        print_frame(float_duration(clock_type::now() - start).count());
    }
    save_snapshot();
}

int main(int argc, char *argv[]) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "cpu";
        if (mode == "bench" && argc == 5) {
            const std::string backend = argv[2];
            const int count = std::stoi(argv[3]), frames = std::stoi(argv[4]);
            if ((backend != "cpu" && backend != "gpu") || count < 1 || count > 100000 ||
                frames < 1) {
                throw std::invalid_argument("Usage: sph bench cpu|gpu PARTICLES FRAMES");
            }
            benchmark(backend == "gpu", count, frames);
            return 0;
        }
        if (argc > 2 || (mode != "cpu" && mode != "gpu")) {
            throw std::invalid_argument(
                "Usage: sph [cpu|gpu], or sph bench cpu|gpu PARTICLES FRAMES");
        }
        glutInit(&argc, argv);
        glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH | GLUT_MULTISAMPLE);
        glutInitWindowSize(window_width, window_height);
        glutCreateWindow("SPH");
        glutDisplayFunc(on_display);
        glutReshapeFunc(on_reshape);
        glutIdleFunc(mode == "gpu" ? on_idle_gpu : on_idle_cpu);
        glutKeyboardFunc(on_keyboard);
        glewInit();
        init_opengl(kernel_radius);
        print_column_names();
        glutMainLoop();
        return 0;
    } catch (const cl::Error &error) {
        std::cerr << error.what() << " (" << error.err() << ")\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
    }
    return 1;
}
