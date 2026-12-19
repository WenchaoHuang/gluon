/**
 *	Copyright (c) 2026 Wenchao Huang <physhuangwenchao@gmail.com>
 *
 *	Permission is hereby granted, free of charge, to any person obtaining a copy
 *	of this software and associated documentation files (the "Software"), to deal
 *	in the Software without restriction, including without limitation the rights
 *	to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *	copies of the Software, and to permit persons to whom the Software is
 *	furnished to do so, subject to the following conditions:
 *
 *	The above copyright notice and this permission notice shall be included in all
 *	copies or substantial portions of the Software.
 *
 *	THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *	IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *	FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *	AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *	LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *	OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *	SOFTWARE.
 */

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string_view>
#include <thread>
#include <vector>

#include <nucleus/array.h>
#include <nucleus/stream.h>
#include <nucleus/device.h>
#include <nucleus/logger.h>
#include <nucleus/runtime.h>
#include <nucleus/surface.h>
#include <nucleus/texture.h>
#include <nucleus/image_2d.h>

#include <gluon/pipeline.h>
#include <gluon/sbt_record.h>
#include <gluon/accel_struct.h>
#include <gluon/build_inputs.h>
#include <gluon/device_context.h>

#include "launch_params.h"
#include "exchange.optixir.h"

#ifdef _WIN32
	#include <io.h>
	#include <fcntl.h>
	#define EZWIN32_IMPLEMENTATION
	#include "easywin32.h"
#endif


void develop(ns::Stream & stream, const LaunchParams & params, ns::Surface2D<float4> & surface,
			 ns::Texture2D<float4> & texture, dev::Span<uchar4> pixels);


// Rotate the camera around the exchange axis. All geometry stays in the same two GAS objects.
static void set_camera(LaunchParams & params, float phase)
{
	const float yaw = 0.47f + 0.10f * sinf(phase);
	const float roll = 0.21f + 0.15f * sinf(phase + 0.4f);
	const float3 axis{ 1, 0, 0 };
	const float3 vertical{ 0, cosf(phase), sinf(phase) };
	const float3 depth{ 0, -sinf(phase), cosf(phase) };
	const float3 horizontal = axis * cosf(yaw) - depth * sinf(yaw);
	params.right = horizontal * cosf(roll) - vertical * sinf(roll);
	params.up = horizontal * sinf(roll) + vertical * cosf(roll);
	params.back = axis * sinf(yaw) + depth * cosf(yaw);
	const float2 left = project(params, axis * -separation);
	const float2 right = project(params, axis * separation);
	params.center = { (left.x + right.x) * 0.5f, (left.y + right.y) * 0.5f };
	params.phase = phase;
	params.progress = 0.5f + 0.42f * asinf(0.99f * sinf(phase)) / asinf(0.99f);
	params.packet = filament(params.progress, 0);
}


static OptixInstance instance(OptixTraversableHandle handle, unsigned int hit_record)
{
	OptixInstance result = {};
	result.transform[0] = result.transform[5] = result.transform[10] = 1.0f;
	result.visibilityMask = 255;
	result.instanceId = hit_record;
	result.sbtOffset = hit_record;
	result.traversableHandle = handle;
	return result;
}


int main(int argc, char ** argv)
{
	constexpr int duration = 12, fps = 30;
	const bool render = argc > 1 && std::string_view(argv[1]) == "--render";
	if (render)
	{
		// Leave stdout exclusively for the BGRA video stream.
		ns::Logger::instance()->register_callback([](const char *, int, const char *, ns::Logger::Level, const char * message)
		{
			std::fprintf(stderr, "%s\n", message);
		});
#ifdef _WIN32
		_setmode(_fileno(stdout), _O_BINARY);
#endif
	}

	auto device = ns::Runtime::device(0);
	auto context = gluon::DeviceContext::create(device);
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();

	// Each built-in intersection program gets its own closest-hit shader.
	OptixPipelineCompileOptions options = {};
	options.pipelineLaunchParamsVariableName = "launch_params";
	options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
	options.numPayloadValues = 4;
	options.numAttributeValues = 2;
	options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE | OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_QUADRATIC_BSPLINE;

	auto module = context->create_module(exchange_optixir, options);
	auto raygen = gluon::Program::raygen(module->entry("__raygen__camera"));
	auto miss = gluon::Program::miss(module->entry("__miss__space"));
	auto intersection = [&](OptixPrimitiveType type)
	{
		OptixBuiltinISOptions builtin = {};
		builtin.builtinISModuleType = type;
		return context->get_builtin_IS_entry(builtin, options);
	};
	auto sphere_is = intersection(OPTIX_PRIMITIVE_TYPE_SPHERE);
	auto curve_is = intersection(OPTIX_PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE);
	auto quark = gluon::Program::hitgroup(sphere_is, {}, module->entry("__closesthit__quark"));
	auto coil = gluon::Program::hitgroup(curve_is, {}, module->entry("__closesthit__coil"));
	gluon::Pipeline pipeline(context, { raygen, miss, quark, coil }, options);

	// The two quarks share a radius and a single hit record.
	const float3 centers[] = { { -separation, 0, 0 }, { separation, 0, 0 } };
	ns::Array<float3> positions(allocator, 2);
	ns::Array<float> radii(allocator, 1);
	stream.copy(positions.span(), centers).copy(radii.data(), &radius, 1);
	gluon::BuildInputSpheres spheres;
	spheres.set_vertex_buffer(positions.cspan()).set_radius_buffer(radii.cspan(), true);
	gluon::AccelStructSphere sphere_gas(context);
	sphere_gas.build(stream, allocator, { spheres }, {});

	// A quadratic segment reads three consecutive points. Skip two indices at each strand boundary.
	std::vector<float3> points;
	std::vector<float> widths;
	std::vector<unsigned int> indices;
	for (int s = 0; s < strands; ++s)
	{
		for (int i = 0; i < segments + 2; ++i)
		{
			if (i < segments)
				indices.push_back(static_cast<unsigned int>(points.size()));
			points.push_back(filament((i - 0.5f) / segments, s));
			widths.push_back(s == 0 ? 0.0046f : 0.0014f);
		}
	}

	ns::Array<float3> vertices(allocator, points.size());
	ns::Array<float> thickness(allocator, widths.size());
	ns::Array<unsigned int> starts(allocator, indices.size());
	stream.copy(vertices.span(), points).copy(thickness.span(), widths).copy(starts.span(), indices);
	gluon::BuildInputCurves curves;
	curves.set_curve_type(OPTIX_PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE);
	curves.set_vertex_buffers(vertices.cspan()).set_width_buffer(thickness.cspan()).set_index_buffer(starts.cspan());
	gluon::AccelStructCurve curve_gas(context);
	curve_gas.build(stream, allocator, { curves }, {});

	const OptixInstance instances[] = { instance(sphere_gas.handle(), 0), instance(curve_gas.handle(), 1) };
	ns::Array<OptixInstance> objects(allocator, 2);
	stream.copy(objects.span(), instances);
	gluon::InstAccelStruct scene(context);
	scene.build(stream, allocator, objects.cspan(), objects.size(), {});

	// The IAS offsets select the sphere and curve records relative to hitgroupRecordBase.
	using Record = gluon::SbtRecord<>;
	const Record records[] = { { raygen->header() }, { miss->header() }, { quark->header() }, { coil->header() } };
	ns::Array<Record> table(allocator, 4);
	stream.copy(table.span(), records);
	OptixShaderBindingTable sbt = {};
	sbt.raygenRecord = reinterpret_cast<CUdeviceptr>(table.data());
	sbt.missRecordBase = reinterpret_cast<CUdeviceptr>(table.data() + 1);
	sbt.missRecordStrideInBytes = sizeof(Record);
	sbt.missRecordCount = 1;
	sbt.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(table.data() + 2);
	sbt.hitgroupRecordStrideInBytes = sizeof(Record);
	sbt.hitgroupRecordCount = 2;

	ns::Array<LaunchParams> params(allocator, 1);
	ns::Array<float4> image(allocator, width * height);
	ns::Image2D<float4> bloom(allocator, width / 4, height / 4);
	ns::Surface2D<float4> surface(bloom);
	ns::Sampler sampler;
	sampler.s_rgb = false;
	sampler.address_mode[0] = sampler.address_mode[1] = ns::AddressMode::Clamp;
	ns::Texture2D<float4> texture(bloom, sampler);
	ns::Array<uchar4> pixels(allocator, image.size());
	std::vector<uchar4> frame(pixels.size());

	LaunchParams camera = {};
	camera.traversable = scene.handle();
	camera.image = image.span();
	auto draw = [&](double seconds)
	{
		set_camera(camera, tau * float(std::fmod(seconds, duration) / duration));
		stream.copy(params.data(), &camera, 1);
		pipeline.launch(stream, params.cspan(), sbt, width, height);
		develop(stream, camera, surface, texture, pixels.span());
		stream.copy(frame, pixels.cspan()).sync();
	};

	if (render)
	{
		for (int i = 0; i < duration * fps; ++i)
		{
			draw(double(i) / fps);
			if (std::fwrite(frame.data(), sizeof(uchar4), frame.size(), stdout) != frame.size())
				return 1;
		}
		return std::fflush(stdout) == 0 ? 0 : 1;
	}

#ifdef _WIN32
	if (argc == 1)
	{
		std::vector<EzColorRGB> preview(frame.size());
		bool paused = false;
		EzWindow window;
		window.open("Gluon  |  Gluon Exchange", width, height);
		window.onPaint = [&]()
		{
			window.drawBitmap(preview.data(), width, height);
			return 0;
		};
		window.onClose = [&]() { window.close(); return 0; };
		window.onKeyboardPress = [&](EzKey key, EzKeyAction action)
		{
			if (action == EzKeyAction::Press && key == EzKey::Escape)
				window.close();
			if (action == EzKeyAction::Press && key == EzKey::Space)
				paused = !paused;
			return 0;
		};
		window.centerToScreen();
		window.show();
		window.setFocus();

		using Clock = std::chrono::steady_clock;
		auto last = Clock::now();
		double seconds = 0;
		while (window.isOpen())
		{
			window.processEvents();
			if (!window.isOpen())
				break;
			const auto now = Clock::now();
			if (!paused)
			{
				seconds += std::chrono::duration<double>(now - last).count();
				draw(seconds);
				// EasyWin32's top-down 24-bit DIB expects BGR.
				for (size_t i = 0; i < frame.size(); ++i)
					preview[i] = { frame[i].x, frame[i].y, frame[i].z };
				window.requestRedraw();
			}
			last = now;
			std::this_thread::sleep_until(now + std::chrono::microseconds(16667));
		}
		return 0;
	}
#endif

	const int index = argc > 1 ? std::atoi(argv[1]) : 0;
	draw(double(index) / fps);
	std::ofstream file("gluon_exchange.ppm", std::ios::binary);
	file << "P6\n" << width << ' ' << height << "\n255\n";
	for (auto pixel : frame)
		file.put(static_cast<char>(pixel.z)).put(static_cast<char>(pixel.y)).put(static_cast<char>(pixel.x));
	file.close();
	return file ? 0 : 1;
}
