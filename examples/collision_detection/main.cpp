/**
 *	Copyright (c) 2025 Wenchao Huang <physhuangwenchao@gmail.com>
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

#include <random>
#include <stdlib.h>

#include <nucleus/array.h>
#include <nucleus/stream.h>
#include <nucleus/device.h>
#include <nucleus/runtime.h>
#include <nucleus/scoped_timer.h>

#include <gluon/pipeline.h>
#include <gluon/accel_struct.h>
#include <gluon/device_context.h>
#include "collision_pipeline.optixir.h"
#include "launch_params.h"

/*********************************************************************************
***********************************    main    ***********************************
*********************************************************************************/

int main()
{
	//	host data
	float radius = 1e-2f;
	size_t count = 1000000;
	std::default_random_engine	e;
	std::uniform_real_distribution<float> d;
	std::vector<ns::float3_16a>		leaf_pos(count);
	std::vector<gluon::Aabb>			leaf_aabb(count);

	for (size_t i = 0; i < leaf_pos.size(); i++)
	{
		auto p = ns::float3_16a{ d(e), d(e), d(e) };
		leaf_pos[i] = p;
		leaf_aabb[i].lower.x = p.x - radius;
		leaf_aabb[i].lower.y = p.y - radius;
		leaf_aabb[i].lower.z = p.z - radius;
		leaf_aabb[i].upper.x = p.x + radius;
		leaf_aabb[i].upper.y = p.y + radius;
		leaf_aabb[i].upper.z = p.z + radius;
	}
	
	//	context
	auto device = ns::Runtime::device(0);
	auto device_ctx = gluon::DeviceContext::create(device);
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();

	//	pipeline
	OptixModuleCompileOptions module_compile_options = {};
	OptixPipelineCompileOptions pipeline_compile_options = {};
	pipeline_compile_options.pipelineLaunchParamsVariableName = "launch_params";
	pipeline_compile_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
	auto module = device_ctx->create_module(collision_pipeline_optixir, pipeline_compile_options, module_compile_options);

	auto miss_prog = gluon::Program::miss(module->entry("__miss__"));
	auto raygen_prog = gluon::Program::raygen(module->entry("__raygen__"));
	auto intersection_prog = gluon::Program::hitgroup(module->entry("__intersection__"), {}, {});

	gluon::Pipeline pipeline(device_ctx, { raygen_prog, intersection_prog, miss_prog }, pipeline_compile_options);

	//	device data
	ns::Array<int>						dev_count(allocator, 1);
	ns::Array<gluon::SbtRecord<>>		dev_hit_record(allocator, 1);
	ns::Array<gluon::SbtRecord<>>		dev_miss_record(allocator, 1);
	ns::Array<gluon::SbtRecord<>>		dev_raygen_record(allocator, 1);
	ns::Array<LaunchParams>				dev_launch_params(allocator, 1);
	ns::Array<ns::float3_16a>			vert_pos(allocator, leaf_pos.size());
	ns::Array<gluon::Aabb>				aabb_buffer(allocator, leaf_aabb.size());
	stream.memcpy(aabb_buffer.data(), leaf_aabb.data(), leaf_aabb.size());
	stream.memcpy(vert_pos.data(), leaf_pos.data(), leaf_pos.size());

	//	accel-struct
	gluon::AccelStructAabb accel_struct(device_ctx);
	gluon::BuildInputAabbs build_input;
	build_input.set_aabb_buffer(aabb_buffer.span());

	gluon::AccelStruct::BuildOptions build_options = { .header_size = 200 };

	accel_struct.build(stream, allocator, { build_input }, build_options);

	//	launch parameters
	LaunchParams host_launch_params = {};
	host_launch_params.radius = radius;
	host_launch_params.count = dev_count;
	host_launch_params.vertices = vert_pos;
	host_launch_params.traversable = accel_struct.handle();

	//	Upload data
	stream.memcpy(dev_launch_params.data(), &host_launch_params,  1);
	stream.memcpy(&dev_miss_record.data()->header, &miss_prog->header(), 1);
	stream.memcpy(&dev_raygen_record.data()->header, &raygen_prog->header(), 1);
	stream.memcpy(&dev_hit_record.data()->header, &intersection_prog->header(), 1);

	//	SBT
	OptixShaderBindingTable sbt = {};
	sbt.raygenRecord = (CUdeviceptr)dev_raygen_record.data();
	sbt.hitgroupRecordBase = (CUdeviceptr)dev_hit_record.data();
	sbt.hitgroupRecordStrideInBytes = sizeof(gluon::SbtRecord<>);
	sbt.hitgroupRecordCount = 1;
	sbt.missRecordBase = (CUdeviceptr)dev_miss_record.data();
	sbt.missRecordStrideInBytes = sizeof(gluon::SbtRecord<>);
	sbt.missRecordCount = 1;

	std::future<std::chrono::nanoseconds> future_time_cost;
	stream.memset(dev_count.data(), 0, dev_count.size_bytes()).sync();
	{
		ns::ScopedTimer scopedTimer(stream);

		pipeline.launch<LaunchParams>(stream, dev_launch_params, sbt, (int)count);

		future_time_cost = scopedTimer.get_future();
	}
	double time_cost = future_time_cost.get().count() * 1e-3;

	//	Download data
	int host_count = 0;
	stream.memcpy(&host_count, dev_count.data(), dev_count.size()).sync();

	//	Print result
	float guess = 2.0f / 3.0f * 3.14159f * (count * radius) * (count * radius) * radius;
	printf("\n guess count = %d, count = %d, ratio = %f, time = %fus.\n\n", (int)guess, host_count, host_count / float(guess), time_cost);

	system("pause");

	return 0;
}
