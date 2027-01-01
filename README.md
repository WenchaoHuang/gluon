# Gluon: Modern C++20 Bindings for NVIDIA OptiX

[![License](https://img.shields.io/github/license/WenchaoHuang/Gluon)](LICENSE)
[![Commit Activity](https://img.shields.io/github/commit-activity/y/WenchaoHuang/Gluon/main)](https://github.com/WenchaoHuang/Gluon/commits/main)

> [!WARNING]
> Gluon is under active development. The API is not yet stable, and breaking changes may be introduced while the design is refined.

## Overview

Gluon is a C++20 wrapper around NVIDIA OptiX. It provides RAII-managed OptiX objects, typed geometry build inputs, acceleration-structure helpers, pipeline construction, shader binding table records, and denoiser integration.

Gluon builds on [Nucleus](https://github.com/WenchaoHuang/Nucleus) for CUDA devices, streams, allocators, arrays, images, and device spans. The public namespace is `gluon`; Nucleus uses `ns`.

[![A glowing violet coil connects a cyan quark to an amber quark](docs/images/gluon_exchange.jpg)](#gluon-exchange)

[Render Gluon Exchange](#gluon-exchange) · [OptiX shaders](examples/gluon_exchange/exchange.cu) · [CUDA display pass](examples/gluon_exchange/develop.cu)

## Features

- RAII-managed OptiX device contexts, modules, program groups, pipelines, and acceleration structures
- Reusable pipeline compiler with per-module and per-link options
- Geometry acceleration structures for triangles, custom AABBs, curves, and spheres
- Instance acceleration structures and OptiX instance helpers
- Typed BuildInput wrappers that infer buffer format, element count, stride, and index size
- Raw byte-span BuildInput overloads for padded, interleaved, or application-defined layouts
- Owned host-side device-address and geometry-flag arrays with safe copy semantics
- GAS and IAS rebuilds and refits with cached input descriptors
- Shader binding tables with record counts and strides inferred from typed device spans
- Typed pipeline launch parameters
- OptiX denoiser support, including version-dependent temporal and upscaling modes

## Requirements

- A CUDA-capable NVIDIA GPU
- CUDA Toolkit with C++20 compiler support
- NVIDIA OptiX SDK headers, supplied by the `deps/optix-dev` submodule by default
- CMake 3.18 or newer for the library
- CMake 3.27 or newer when building the included OptiX-IR examples or tests
- A C++20 compiler supported by the installed CUDA Toolkit
- Nucleus available as a CMake target named `nucleus`

OptiX feature availability follows the SDK version used to compile Gluon. Curves require OptiX 7.1 or newer, and sphere primitives require OptiX 7.5 or newer.

## Getting Started

Create a workspace containing Nucleus and Gluon, and clone Gluon together with its OptiX header submodule:

```bash
mkdir gluon-workspace
cd gluon-workspace
git clone https://github.com/WenchaoHuang/Nucleus.git
git clone --recurse-submodules https://github.com/WenchaoHuang/Gluon.git
```

Gluon currently expects Nucleus to be added to the same CMake build before Gluon. A minimal parent project can use the following layout:

```text
workspace/
├── CMakeLists.txt
├── Nucleus/
└── Gluon/
```

```cmake
cmake_minimum_required(VERSION 3.18)
project(MyRayTracer LANGUAGES CXX CUDA)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_subdirectory(Nucleus)
add_subdirectory(Gluon)

add_executable(my_ray_tracer main.cpp)
target_link_libraries(my_ray_tracer PRIVATE Gluon::gluon)
```

Configure and build the parent project:

```bash
cmake -S . -B build
cmake --build build --config Release
```

The OptiX include directory defaults to `Gluon/deps/optix-dev/include`. Override it when using another SDK location:

```bash
cmake -S . -B build -DOPTIX_INCLUDE=/path/to/OptiX/include
```

Gluon provides these CMake options:

| Option | Default | Description |
| --- | --- | --- |
| `GLUON_BUILD_SHARED_LIB` | `ON` | Build Gluon as a shared library |
| `GLUON_BUILD_EXAMPLES` | `OFF` | Build the example applications |
| `GLUON_BUILD_TESTS` | `OFF` | Build the test executable |

The library currently targets CUDA architecture `75`. A parent project can override it after adding Gluon:

```cmake
set_property(TARGET gluon PROPERTY CUDA_ARCHITECTURES 86)
```

## Basic Usage

### Device context and pipeline

Use one `PipelineCompiler` for modules, built-in intersections and pipelines that share compile options. Here `LaunchParams` is the structure shared with the ray programs and `ray_tracing_optixir` is an embedded OptiX-IR byte array generated with `bin2c`.

```cpp
#include <nucleus/device.h>
#include <nucleus/stream.h>
#include <nucleus/runtime.h>
#include <gluon/device_context.h>
#include <gluon/pipeline_compiler.h>

auto device = ns::Runtime::device(0);
auto context = gluon::DeviceContext::create(device);
auto allocator = device->default_allocator();
auto& stream = device->default_stream();

gluon::PipelineCompiler<LaunchParams> compiler(context, {
	.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS,
	.pipelineLaunchParamsVariableName = "launch_params"
});

auto module = compiler.create_module(ray_tracing_optixir);
auto raygen = gluon::Program::raygen(module->entry("__raygen__main"));
auto miss = gluon::Program::miss(module->entry("__miss__main"));
auto hit = gluon::Program::hitgroup({}, {}, module->entry("__closesthit__main"));

auto pipeline = compiler.link({ raygen, miss, hit }, { .maxTraceDepth = 1 });
```

The compiler copies the options and launch parameter name. Set `pipelineLaunchParamsVariableName` to `nullptr` or `""` to disable launch parameters. On OptiX 9.1 and newer, `PipelineCompiler<LaunchParams>` sets `pipelineLaunchParamsSizeInBytes` to `sizeof(LaunchParams)`. Use `PipelineCompiler<>` to keep the supplied size.

`compiler.create_module(code)` infers the byte count of an embedded array. For PTX or OptiX IR loaded at runtime, use `compiler.create_module(data, byte_count)`. Both forms accept `OptixModuleCompileOptions` as the last argument. Each `link()` call can use its own `OptixPipelineLinkOptions`. You can reuse programs across links and keep the linked pipelines after the compiler goes out of scope.

Create program groups with the static factories on `gluon::Program`. `Program::hitgroup(is, ah, ch)` takes the intersection, any-hit and closest-hit entries in that order. Pass `{}` for each unused stage. Each program group retains the modules for all its entries, so you can mix modules and pass temporary entries directly. For spheres and curves, use `compiler.builtin_intersection(type)` or pass a full `OptixBuiltinISOptions` for motion, build flags and endcaps. See the [Phong example](examples/phong_scene/main.cpp) for built-in and custom intersections.

### Shader binding table

`program->record()` returns a host-side `SbtRecord<>` containing the program header. `program->record(data)` infers `SbtRecord<T>` from the supplied data and copies it into the record. Use `program->header()` to access the header separately. Keep host records alive until their upload completes.

`gluon::ShaderBindingTable` takes a fixed-size device span of one `SbtRecord<T>` for ray generation and exception programs. Use `array.span<1>()` for the first record or `array.subspan<1>(index)` to select a record by index. For miss, hitgroup, and callable programs, the table infers the record count and stride from a fixed-size or dynamic span.

```cpp
#include <nucleus/array.h>
#include <gluon/shader_binding_table.h>

using Record = gluon::SbtRecord<>;
const Record records[] = { raygen->record(), miss->record(), hit->record() };
ns::Array<Record> table(allocator, 3);
stream.copy(table.span(), records);

gluon::ShaderBindingTable sbt;
sbt.set_raygen_record(table.subspan<1>(0));
sbt.set_miss_records(table.subspan(1, 1));
sbt.set_hitgroup_records(table.subspan(2));

pipeline.launch(stream, params.cspan<1>(), sbt, width, height).sync();
```

Pass a fixed-size device span of one launch parameter structure, such as `params.cspan<1>()`. For a pipeline compiled without launch parameters, use `pipeline.launch(stream, sbt, width, height)`. Both overloads return the stream.

Every launch requires a ray generation record. Pass `nullptr` to clear an exception, miss, hitgroup, or callable binding that the launch will not use. A zero-length span also clears a record array.

The application owns the record buffers. Keep them alive until the launch completes and rebind any section whose address or count changes.

`gluon::ShaderBindingTable` publicly inherits from `OptixShaderBindingTable` and initializes all fields to zero. Pass either type directly to `Pipeline::launch()`, or pass `&sbt` to `optixLaunch()`.

### Typed triangle build input

Typed setters infer the OptiX format, element count, and stride from the device-span element type:

```cpp
#include <nucleus/array.h>
#include <nucleus/scratch_arena.h>
#include <gluon/accel_struct.h>
#include <gluon/build_inputs.h>

ns::Array<float3> vertices(allocator, vertex_count);
ns::Array<unsigned int> indices(allocator, index_count);

gluon::BuildInputTriangles build_input;
build_input.set_vertex_buffer(vertices.span());
build_input.set_index_buffer(indices.span());

ns::ScratchArena scratch(allocator);
gluon::AccelStructTriangle gas(context);
gas.build(stream, allocator, scratch, {build_input});
```

For both GAS and IAS, omitting `BuildOptions` gives a zero-byte header, `OPTIX_BUILD_FLAG_NONE`, and zero-initialized motion options. The `build_flags` field accepts an unsigned bitmask. To enable refitting and favor fast tracing, pass `{ .build_flags = OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE }` as the last argument. Gluon warns and ignores `OPTIX_BUILD_FLAG_ALLOW_COMPACTION` while preserving the other flags.

For scalar triangle indices, the element count must be divisible by three. Gluon groups the values into index triplets and selects the matching OptiX index format. Signed and unsigned integer storage is accepted intentionally; signed values keep their bit pattern and are interpreted through the corresponding unsigned OptiX format.

GAS and IAS operations use caller-owned scratch memory. Each `build()`, `rebuild()`, or `refit()` reuses the entire arena and grows it as needed. Share one arena across sequential operations on the same stream. Use events to order access across streams, and wait for outstanding work before clearing or destroying the arena. The acceleration structure owns its output buffer independently.

`rebuild()` and `refit()` return `true` once the operation is submitted to the stream. GPU execution can still be in progress. Both return `false` before the first build. A refit also returns `false` if the structure was built without `OPTIX_BUILD_FLAG_ALLOW_UPDATE`. Skipped operations preserve the cached inputs. OptiX errors throw `OptixResult`, including `OPTIX_ERROR_INVALID_OPERATION` when a rebuild exceeds the output capacity.

An IAS takes its instance count from the device span. Omit the span or pass a zero-length span to `rebuild()` or `refit()` to reuse the last successfully submitted address and count. Keep the instance buffer alive while in use. A refit must preserve the instance count and topology.

The same typed pattern is available for the other primitive families:

```cpp
gluon::BuildInputSpheres spheres;
spheres.set_vertex_buffer(center_buffer.span());
spheres.set_radius_buffer(radius_buffer.span());

gluon::BuildInputCurves curves;
curves.set_curve_type(OPTIX_PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE);
curves.set_vertex_buffer(control_point_buffer.span());
curves.set_width_buffer(width_buffer.span());
curves.set_index_buffer(segment_index_buffer.span());

gluon::BuildInputAabbs custom_primitives;
custom_primitives.set_aabb_buffer(aabb_buffer.span());
```

### Instance transforms

`gluon::make_instance()` returns an `OptixInstance` with an identity transform, visibility mask `0xff`, and zero ID, SBT offset, and flags. Both helpers work in host code and CUDA kernels.

```cpp
#include <gluon/instance.h>

auto instance = gluon::make_instance(gas.handle());
const gluon::Mat3x4 transform = { {
	{ 1, 0, 0, 2 },
	{ 0, 1, 0, 0 },
	{ 0, 0, 1, 0 }
} };
gluon::set_transform(instance, transform);
```

The three rows map object coordinates to world coordinates. The last column supplies the translation. For an IAS built with `OPTIX_BUILD_FLAG_ALLOW_UPDATE`, a CUDA kernel can update each instance's transform in place. Call `ias.refit(stream, scratch)` on the same stream after the kernel.

### Typed GAS headers

To store per-GAS metadata, share a trivially copyable header type between the host and the hit program. Set `header_size` to the size of that type. Gluon handles the padding before the OptiX data.

```cpp
gas.build(stream, allocator, scratch, {build_input}, { .header_size = sizeof(GeomData) });
stream.copy(gas.gas_header<GeomData>(), &geom_data, 1);
```

Keep `geom_data` alive until the copy completes. With OptiX 8.1 or newer, include `<gluon/accel_struct.cuh>` and call `gluon::gas_header<GeomData>()` in an intersection, any-hit, or closest-hit program to get a `const GeomData*`. Use `gas.gas_header_buffer()` for custom byte layouts.

### Explicit buffer layouts

Raw overloads accept device byte spans while preserving explicit format, count, stride, and element-size control. This is useful for padded or interleaved storage:

```cpp
const dev::Span<const ns::byte> motion_vertex_buffers[] = {
    ns::as_bytes(vertex_buffer_0.span()),
    ns::as_bytes(vertex_buffer_1.span()),
};

gluon::BuildInputTriangles build_input;
build_input.set_vertex_buffers(
    motion_vertex_buffers,
    gluon::VertexFormat::Float3,
    vertex_count,
    vertex_stride_in_bytes);
```

BuildInput objects own the host-side arrays required by OptiX, including the arrays of device addresses and geometry flags. They do **not** own the referenced GPU allocations; those buffers must remain valid while the acceleration structure is built, rebuilt, or refitted.

### Geometry flags and SBT offsets

For triangles, spheres, and AABBs, `set_geometry_flags(unsigned int flags, unsigned int num_sbt_records = 1)` applies one mask to every SBT record. Use `|` to combine flags. For example, a triangle input can disable both any-hit programs and face culling.

```cpp
constexpr unsigned int mask = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT | OPTIX_GEOMETRY_FLAG_DISABLE_TRIANGLE_FACE_CULLING;
build_input.set_geometry_flags(mask, material_count);
```

The `ns::Span<const unsigned int>` overload copies one mask per record and sets the record count from the span length. A C array and a braced list both work.

```cpp
const unsigned int flags[] = { OPTIX_GEOMETRY_FLAG_NONE, mask };
build_input.set_geometry_flags(flags);

// Equivalent two-record binding.
build_input.set_geometry_flags({ OPTIX_GEOMETRY_FLAG_NONE, mask });
```

Curve inputs use a single mask for their one SBT record. Setting the SBT index-offset buffer leaves the record count unchanged.

```cpp
build_input.set_sbt_index_offsets(material_index_buffer.span());
```

### Native OptiX descriptors

`native()` returns a lightweight OptiX descriptor whose host pointers refer to storage owned by the BuildInput object:

```cpp
OptixBuildInputTriangleArray native = build_input.native();
```

The returned host pointers remain valid only while the source BuildInput is alive and has not been modified. The concrete GAS classes avoid this lifetime hazard by storing copies of their BuildInput wrappers.

### Denoising

Use `gluon::DenoiseParams` to pass image views to `launch()`. For a single image, supply four `ns::Array2D<gluon::Color4f>` buffers with matching dimensions. The default `blend_factor` is zero, which gives the fully denoised image.

```cpp
#include <nucleus/array_2d.h>
#include <gluon/denoiser.h>

auto denoiser = context->create_denoiser();
denoiser->preallocate(allocator, gluon::Denoiser::Normal, input.width(), input.height());
denoiser->launch(stream, {
	.output = output.span(),
	.input = input.cspan(),
	.albedo = albedo.cspan(),
	.normal = normal.cspan()
});
```

Keep the buffers alive until the stream finishes. For temporal models, supply `flow` on every frame. Start with zero motion vectors and an empty `prev_output`. Call `next_frame()` once per new frame and pass the previous denoised image as `prev_output`. For 2x upscaling, both output buffers have twice the input width and height.

## Examples

### Gluon Exchange

[Gluon Exchange](examples/gluon_exchange/main.cpp) animates a pulse moving between two quarks. The luminous coil is a stylized way to depict the exchange. Its shape and colors are artistic choices.

The example builds two acceleration structures once, one for spheres and one for quadratic B-splines. Instance offsets select their hit records. Rays collect light through overlapping strands and stop at a quark. CUDA then adds depth-tested sparks, bloom and tone mapping on the same Nucleus stream.

From the parent workspace above, build the example with OptiX 7.5 or newer. The common runtime directory keeps the executable and shared libraries together.

```sh
cmake -S . -B build -DGLUON_BUILD_EXAMPLES=ON
cmake --build build --config Release --target gluon_exchange
```

On Windows with Visual Studio, run `build\bin\Release\gluon_exchange.exe` for the live preview. Press **Space** to pause or resume and **Esc** to quit. Pass a frame number on any platform to write `gluon_exchange.ppm` in the current directory. Frame `0` reproduces the preview above and frame `60` shows the scene two seconds later. Without arguments, non-Windows builds write frame zero.

The `--render` option streams a 12-second loop as 360 raw BGRA frames. Run this in **Command Prompt** from the workspace to encode the animation with FFmpeg.

```bat
build\bin\Release\gluon_exchange.exe --render | ffmpeg -f rawvideo -pix_fmt bgra -s 1536x768 -r 30 -i pipe:0 -c:v libx264 -crf 15 -pix_fmt yuv420p gluon_exchange.mp4
```

### Other examples

- `examples/phong_scene` builds one scene containing triangle, sphere, curve, and custom-AABB GAS objects, assembles an IAS and SBT, launches a shading pipeline, and displays or writes the result.
- `examples/collision_detection` builds a large custom-primitive GAS and runs an OptiX collision-counting pipeline.

The example CMake targets compile ray programs as OptiX IR and convert the generated data into headers with `bin2c`.

## Project Status

Gluon currently exposes the core building blocks needed by the included examples, but it is not yet a stable or complete high-level rendering framework. BuildInput validation, API consistency, and internal implementation reuse are still being refined.

## License

Gluon is distributed under the terms of the [MIT License](LICENSE).
