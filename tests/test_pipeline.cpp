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
#pragma once

#include <nucleus/array.h>
#include <nucleus/stream.h>
#include <nucleus/device.h>
#include <nucleus/runtime.h>
#include <nucleus/scratch_arena.h>

#include <gluon/pipeline.h>
#include <gluon/accel_struct.h>
#include <gluon/device_context.h>

#include <utility>

#include "launch_params.h"
#include "rt_program.optixir.h"

/*********************************************************************************
******************************    test_pipeline    *******************************
*********************************************************************************/

void test_pipeline()
{
	auto device = ns::Runtime::device(0);
	auto context = gluon::DeviceContext::create(device, 4, true);
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();

	assert(context->device() == device);

	OptixPipelineCompileOptions pipeline_compile_options = {};
	pipeline_compile_options.pipelineLaunchParamsVariableName = "launch_params";
	pipeline_compile_options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE;

	auto dev_prop = context->properties();
	auto module = context->create_module(rt_program_optixir, pipeline_compile_options);

	auto entry0 = module->entry("");							//	error: empty function name
	auto entry1 = module->entry("xxxxx");						//	error: invalid function name
	auto entry_rg = module->entry("__raygen__");
	auto entry_ex = module->entry("__exception__");
	auto entry_dc = module->entry("__direct_callable__");
	auto entry_cc = module->entry("__continuation_callable__");
	auto entry_is = module->entry("__intersection__");
	auto entry_ch = module->entry("__closesthit__");
	auto entry_ah = module->entry("__anyhit__");
	auto entry_ms = module->entry("__miss__");

	assert(!entry0.module);
	assert(!entry1.module);
	assert(entry_rg.module);
	assert(entry_ch.module);
	assert(entry_ms.module);

	auto program_ms = gluon::Program::miss(entry_ms);
	auto program_rg = gluon::Program::raygen(entry_rg);
	auto program_ex = gluon::Program::exception(entry_ex);
	auto program_hg = gluon::Program::hitgroup(entry_is, entry_ah, entry_ch);
	auto program_cg = gluon::Program::callables(entry_dc, entry_cc);
	auto program_ch = gluon::Program::hitgroup({}, {}, entry_ch);

	OptixBuiltinISOptions builtin_IS_options = {};
	builtin_IS_options.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_SPHERE;
	auto builtin_is = context->get_builtin_IS_entry(builtin_IS_options, pipeline_compile_options);
	auto program_bi = gluon::Program::hitgroup(builtin_is, {}, entry_ch);

	assert(builtin_is.module);
	assert(program_rg != nullptr);
	assert(program_ms != nullptr);
	assert(program_ex != nullptr);
	assert(program_hg != nullptr);
	assert(program_cg != nullptr);
	assert(program_ch != nullptr);
	assert(program_bi != nullptr);

	using Record = gluon::SbtRecord<>;
	using DataRecord = gluon::SbtRecord<int>;
	const Record records[] = { { program_ex->header() }, { program_ms->header() }, { program_cg->header() } };
	const DataRecord data_records[] = {
		{ program_rg->header(), 17 },
		{ program_rg->header(), 42 },
		{ program_ch->header(), 0 },
		{ program_bi->header(), 1 }
	};

	ns::Array<int>				output(allocator, 1);
	ns::Array<LaunchParams>		launch_params(allocator, 1);
	ns::Array<Record>			dev_records(allocator, 3);
	ns::Array<DataRecord>		dev_data_records(allocator, 4);
	const LaunchParams params = { output.span() };
	stream.copy(dev_records.span(), records);
	stream.copy(launch_params.data(), &params, 1);
	stream.copy(dev_data_records.span(), data_records);

	constexpr gluon::ShaderBindingTable empty_sbt;
	static_assert(empty_sbt.raygenRecord == 0 && empty_sbt.exceptionRecord == 0);
	static_assert(empty_sbt.missRecordBase == 0 && empty_sbt.missRecordStrideInBytes == 0 && empty_sbt.missRecordCount == 0);
	static_assert(empty_sbt.hitgroupRecordBase == 0 && empty_sbt.hitgroupRecordStrideInBytes == 0 && empty_sbt.hitgroupRecordCount == 0);
	static_assert(empty_sbt.callablesRecordBase == 0 && empty_sbt.callablesRecordStrideInBytes == 0 && empty_sbt.callablesRecordCount == 0);

	gluon::ShaderBindingTable sbt;
	sbt.set_miss_records(dev_records.subspan(1, 1));
	sbt.set_exception_record(dev_records.cspan<1>());
	sbt.set_callable_records(dev_records.subspan(2));
	sbt.set_raygen_record(dev_data_records.span<1>());
	sbt.set_hitgroup_records(dev_data_records.subspan(2));

	assert(sbt.raygenRecord == reinterpret_cast<CUdeviceptr>(dev_data_records.data()));
	assert(sbt.exceptionRecord == reinterpret_cast<CUdeviceptr>(dev_records.data()));
	assert(sbt.missRecordBase == reinterpret_cast<CUdeviceptr>(dev_records.data() + 1));
	assert(sbt.missRecordStrideInBytes == sizeof(Record));
	assert(sbt.missRecordCount == 1);
	assert(sbt.hitgroupRecordBase == reinterpret_cast<CUdeviceptr>(dev_data_records.data() + 2));
	assert(sbt.hitgroupRecordStrideInBytes == sizeof(DataRecord));
	assert(sbt.hitgroupRecordCount == 2);
	assert(sbt.callablesRecordBase == reinterpret_cast<CUdeviceptr>(dev_records.data() + 2));
	assert(sbt.callablesRecordStrideInBytes == sizeof(Record));
	assert(sbt.callablesRecordCount == 1);

	gluon::Pipeline pipeline(context, { program_rg, program_ms }, pipeline_compile_options);
	gluon::Pipeline replacement(context, { program_rg, program_ch, program_ms, program_bi, program_ex, program_cg }, pipeline_compile_options);

	auto & assigned = (pipeline = std::move(replacement));
	assert(&assigned == &pipeline);
	assert(!replacement);
	assert(pipeline);

	pipeline = std::move(assigned);
	assert(pipeline);

	int result = 0;
	pipeline.launch<LaunchParams>(stream, launch_params, sbt, 1).copy(&result, output.data(), 1).sync();
	assert(result == 17);

	// The ray generation program reads its own record without tracing rays or invoking callables.
	sbt.set_miss_records(nullptr);
	sbt.set_hitgroup_records(nullptr);
	sbt.set_callable_records(nullptr);
	sbt.set_exception_record(nullptr);
	sbt.set_raygen_record(dev_data_records.subspan<1>(1));
	assert(sbt.raygenRecord == reinterpret_cast<CUdeviceptr>(dev_data_records.data() + 1));
	assert(sbt.exceptionRecord == 0);
	assert(sbt.missRecordBase == 0);
	assert(sbt.missRecordStrideInBytes == 0);
	assert(sbt.missRecordCount == 0);
	assert(sbt.hitgroupRecordBase == 0);
	assert(sbt.hitgroupRecordStrideInBytes == 0);
	assert(sbt.hitgroupRecordCount == 0);
	assert(sbt.callablesRecordBase == 0);
	assert(sbt.callablesRecordStrideInBytes == 0);
	assert(sbt.callablesRecordCount == 0);

	const OptixShaderBindingTable & native_sbt = sbt;
	pipeline.launch(stream, launch_params.cspan(), native_sbt, 1).copy(&result, output.data(), 1).sync();
	assert(result == 42);

	pipeline = {};
	assert(!pipeline);

#if OPTIX_VERSION >= 80100
	//	Trace one ray through a sphere whose header spans two OptiX alignment units.
	const ns::float3 center = { 0, 0, 0 };
	const float radius = 1.0f;
	ns::Array<ns::float3> centers(allocator, 1);
	ns::Array<float> radii(allocator, 1);
	stream.copy(centers.data(), &center, 1).copy(radii.data(), &radius, 1);

	gluon::BuildInputSpheres spheres;
	spheres.set_vertex_buffer(centers.cspan()).set_radius_buffer(radii.cspan());
	gluon::AccelStruct::BuildOptions options = {};
	options.header_size = sizeof(GasHeader);
	ns::ScratchArena scratch(allocator);
	gluon::AccelStructSphere gas(context);
	gas.build(stream, allocator, scratch, { spheres }, options);
	assert(gas.header_size() == 2 * OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT);
	const GasHeader header = { 73, {} };
	stream.copy(gas.gas_header<GasHeader>(), &header, 1);

	auto trace = gluon::Program::raygen(module->entry("__raygen__gas_header"));
	OptixPipelineLinkOptions link_options = {};
	link_options.maxTraceDepth = 1;
	gluon::Pipeline header_pipeline(context, { trace, program_ms, program_bi }, pipeline_compile_options, link_options);
	using TraceRecord = gluon::SbtRecord<OptixTraversableHandle>;
	const TraceRecord record = { trace->header(), gas.handle() };
	ns::Array<TraceRecord> dev_trace(allocator, 1);
	stream.copy(dev_trace.data(), &record, 1);
	sbt.set_raygen_record(dev_trace.cspan<1>());
	sbt.set_miss_records(dev_records.subspan(1, 1));
	sbt.set_hitgroup_records(dev_data_records.subspan(3, 1));
	header_pipeline.launch(stream, launch_params.cspan(), sbt, 1).copy(&result, output.data(), 1).sync();
	assert(result == header.value);
#endif
}
