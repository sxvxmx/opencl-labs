#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

#include "color.hh"
#include "ray.hh"
#include "scene.hh"
#include "theora.hh"
#include "random.hh"
#include "ray-opencl.hh"
#include "../opencl-device.hh"

using clock_type = std::chrono::steady_clock;
using microseconds = std::chrono::microseconds;

const Sphere scene[] = {Sphere{vec(0.f, 0.f, -1.f), 0.5f},
                        Sphere{vec(0.f, -1000.5f, -1.f), 1000.f}};

vec trace(ray r, const Object_group &objects) {
    float factor = 1;
    for (int depth = 0; depth < 50; ++depth) {
        if (Hit hit = objects.hit(r, 1e-3f, std::numeric_limits<float>::max())) {
            r = ray(hit.point, hit.normal + random_in_unit_sphere());
            factor *= 0.5f;
        } else {
            break;
        }
    }
    float t = 0.5f * (unit(r.direction())(1) + 1.0f);
    return factor * ((1.0f - t) * vec(1.0f, 1.0f, 1.0f) + t * vec(0.5f, 0.7f, 1.0f));
}

struct RenderOptions {
    int width = 600, height = 400, frames = 60, rays = 100;
};

template <class Render>
void render_movie(const char *version, const RenderOptions &options, Render render) {
    const int width = options.width, height = options.height;
    Pixel_matrix<float> pixels(width, height);
    thx::screen_recorder recorder("out.ogv", width, height);
    Camera camera;
    std::clog << std::setw(20) << "Time step" << std::setw(20) << "No. of steps" << std::setw(20)
              << (std::string(version) + " time (us)") << '\n';
    microseconds total{};
    for (int frame = 1; frame <= options.frames; ++frame) {
        const auto start = clock_type::now();
        render(camera, pixels, frame);
        const auto dt = std::chrono::duration_cast<microseconds>(clock_type::now() - start);
        total += dt;
        std::clog << std::setw(20) << frame << std::setw(20) << options.frames << std::setw(20)
                  << dt.count() << '\n';
        recorder.record_frame(pixels);
        camera.move(vec{0.f, 0.f, 0.1f});
    }
    std::ofstream out("out.ppm");
    out << pixels;
    if (!out) {
        throw std::runtime_error("Could not write out.ppm");
    }
    std::clog << "Ray-tracing time: " << total.count() << " us\n";
    std::clog << "Movie time: " << options.frames / 60.f << " s\n";
}

void ray_tracing_cpu(const RenderOptions &options) {
    Object_group objects;
    for (const auto &sphere : scene) {
        objects.add(std::make_unique<Sphere>(sphere));
    }
    render_movie("OpenMP", options, [&](const Camera &camera, Pixel_matrix<float> &pixels, int) {
#pragma omp parallel for schedule(static)
        for (int j = 0; j < options.height; ++j) {
            std::uniform_real_distribution<float> distribution(0.f, 1.f);
            for (int i = 0; i < options.width; ++i) {
                vec sum;
                for (int k = 0; k < options.rays; ++k) {
                    const float u = (i + distribution(prng)) / options.width;
                    const float v = (j + distribution(prng)) / options.height;
                    sum += trace(camera.make_ray(u, v), objects);
                }
                const auto rgb = pow(sum / float(options.rays), 0.5f);
                pixels(i, j) = {rgb(0), rgb(1), rgb(2)};
            }
        }
    });
}

cl_float4 pack(const vec &v, float w = 0) {
    return cl_float4{{v(0), v(1), v(2), w}};
}

void ray_tracing_gpu(const RenderOptions &options) {
    OpenCLDevice opencl(ray_source);
    std::vector<cl_float4> spheres;
    for (const auto &s : scene) {
        spheres.push_back(pack(s.origin(), s.radius()));
    }
    cl::Buffer device_scene(opencl.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                            spheres.size() * sizeof(cl_float4), spheres.data());
    static_assert(sizeof(Color<float>) == 3 * sizeof(float), "RGB layout must match vstore3");
    const size_t count = size_t(options.width) * options.height;
    cl::Buffer device_pixels(opencl.context, CL_MEM_WRITE_ONLY, count * sizeof(Color<float>));
    cl::Kernel render(opencl.program, "render");
    render.setArg(0, device_pixels);
    render.setArg(1, device_scene);
    render.setArg(2, int(spheres.size()));
    render.setArg(3, options.width);
    render.setArg(4, options.height);
    render.setArg(5, options.rays);
    render_movie(
        "OpenCL", options, [&](const Camera &camera, Pixel_matrix<float> &pixels, int frame) {
            const ray corner = camera.make_ray(0, 0);
            render.setArg(6, cl_uint(frame));
            render.setArg(7, pack(corner.origin()));
            render.setArg(8, pack(corner.direction()));
            render.setArg(9, pack(camera.make_ray(1, 0).direction() - corner.direction()));
            render.setArg(10, pack(camera.make_ray(0, 1).direction() - corner.direction()));
            opencl.queue.enqueueNDRangeKernel(
                render, cl::NullRange, cl::NDRange(round_work_items(count, 128)), cl::NDRange(128));
            opencl.queue.enqueueReadBuffer(device_pixels, CL_TRUE, 0, count * sizeof(Color<float>),
                                           &pixels[0]);
        });
}

int main(int argc, char **argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "cpu";
        RenderOptions options;
        if (argc > 2) {
            options.width = std::stoi(argv[2]);
        }
        if (argc > 3) {
            options.height = std::stoi(argv[3]);
        }
        if (argc > 4) {
            options.frames = std::stoi(argv[4]);
        }
        if (argc > 5) {
            options.rays = std::stoi(argv[5]);
        }
        if ((mode != "cpu" && mode != "gpu") || argc > 6 || options.width < 1 ||
            options.height < 1 || options.width > 8192 || options.height > 8192 ||
            options.frames < 1 || options.rays < 1) {
            throw std::invalid_argument(
                "Usage: ray-tracing [cpu|gpu] [width] [height] [frames] [rays]");
        }
        if (mode == "gpu") {
            ray_tracing_gpu(options);
        } else {
            ray_tracing_cpu(options);
        }
        return 0;
    } catch (const cl::Error &error) {
        std::cerr << error.what() << " (" << error.err() << ")\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
    }
    return 1;
}
