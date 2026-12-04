#ifndef OPENCL_DEVICE_HH
#define OPENCL_DEVICE_HH

#define CL_HPP_ENABLE_EXCEPTIONS
#define CL_HPP_TARGET_OPENCL_VERSION 120
#define CL_HPP_MINIMUM_OPENCL_VERSION 120
#if defined(__APPLE__)
#include <OpenCL/cl.hpp>
#else
#include <CL/opencl.hpp>
#endif

#include <iostream>
#include <stdexcept>
#include <vector>

struct OpenCLDevice {
    cl::Context context;
    cl::CommandQueue queue;
    cl::Program program;

    explicit OpenCLDevice(const char *source) {
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);
        for (const auto &platform : platforms) {
            std::vector<cl::Device> devices;
            try {
                platform.getDevices(CL_DEVICE_TYPE_GPU, &devices);
            } catch (const cl::Error &error) {
                if (error.err() == CL_DEVICE_NOT_FOUND) {
                    continue;
                }
                throw;
            }
            if (devices.empty()) {
                continue;
            }
            const auto &device = devices.front();
            context = cl::Context(device);
            queue = cl::CommandQueue(context, device);
            program = cl::Program(context, source);
            try {
                program.build({device});
            } catch (const cl::Error &) {
                std::cerr << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device) << '\n';
                throw;
            }
            std::clog << "OpenCL device: " << device.getInfo<CL_DEVICE_NAME>() << '\n';
            return;
        }
        throw std::runtime_error("No OpenCL GPU found");
    }
};

inline size_t round_work_items(size_t count, size_t multiple) {
    return (count + multiple - 1) / multiple * multiple;
}

#endif
