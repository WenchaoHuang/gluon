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

#include <gluon/accel_struct.h>
#include <gluon/device_context.h>
#include <gluon/pipeline_compiler.h>

#include <string>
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

	//	Use the compilers after the original name and all source compilers have been destroyed.
	gluon::PipelineCompiler<LaunchParams> compiler(context);
	gluon::PipelineCompiler<> untyped(context);
	{
		std::string params_name = "launch_params";
		OptixPipelineCompileOptions compile_options = {};
		compile_options.pipelineLaunchParamsVariableName = params_name.c_str();
		compile_options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE;

		const gluon::PipelineCompiler<LaunchParams> typed_source(context, compile_options);
		auto copy = typed_source;
		compiler = std::move(copy);

#if OPTIX_VERSION >= 90100
		compile_options.pipelineLaunchParamsSizeInBytes = sizeof(LaunchParams);
#endif
		gluon::PipelineCompiler<> untyped_source(context, compile_options);
		auto moved = std::move(untyped_source);
		untyped = moved;
		params_name[0] = 'x';
	}

	auto module = compiler.create_module(rt_program_optixir);
	auto intersection_module = untyped.create_module(rt_program_optixir, sizeof(rt_program_optixir));

	auto entry0 = module->entry("");							//	error: empty function name
	auto entry1 = module->entry("xxxxx");						//	error: invalid function name
	auto entry_rg = module->entry("__raygen__");
	auto entry_dc = module->entry("__direct_callable__");
	auto entry_cc = module->entry("__continuation_callable__");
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
	auto program_ex = gluon::Program::exception(module->entry("__exception__"));
	auto program_hg = gluon::Program::hitgroup(intersection_module->entry("__intersection__"), entry_ah, entry_ch);
	auto program_cg = gluon::Program::callables(entry_dc, entry_cc);
	auto program_ch = gluon::Program::hitgroup({}, {}, entry_ch);

	OptixBuiltinISOptions builtin_is_options = {};
	builtin_is_options.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_SPHERE;
	auto program_bi = gluon::Program::hitgroup(compiler.builtin_intersection(builtin_is_options), {}, entry_ch);

	assert(program_rg != nullptr);
	assert(program_ms != nullptr);
	assert(program_ex != nullptr);
	assert(program_hg != nullptr);
	assert(program_cg != nullptr);
	assert(program_ch != nullptr);
	assert(program_bi != nullptr);

	//	The hitgroup keeps its separate intersection module alive until the group is destroyed.
	std::weak_ptr<gluon::Module> intersection_ref = intersection_module;
	intersection_module.reset();
	assert(!intersection_ref.expired());
	program_hg.reset();
	assert(intersection_ref.expired());

	using Record = gluon::SbtRecord<>;
	using DataRecord = gluon::SbtRecord<int>;
	const Record records[] = { program_ex->record(), program_ms->record(), program_cg->record() };
	const DataRecord data_records[] = {
		program_rg->record(17),
		program_rg->record(42),
		program_ch->record(0),
		program_bi->record(1)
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

	auto pipeline = untyped.link({ program_rg, program_ms });
	auto replacement = compiler.link({ program_rg, program_ch, program_ms, program_bi, program_ex, program_cg });

	auto & assigned = (pipeline = std::move(replacement));
	assert(&assigned == &pipeline);
	assert(!replacement);
	assert(pipeline);

	pipeline = std::move(assigned);
	assert(pipeline);

	int result = 0;
	pipeline.launch(stream, launch_params.cspan<1>(), sbt, 1).copy(&result, output.data(), 1).sync();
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
	pipeline.launch(stream, launch_params.cspan<1>(), native_sbt, 1).copy(&result, output.data(), 1).sync();
	assert(result == 42);

	pipeline = {};
	assert(!pipeline);

	//	Pass the output buffer through the ray generation record for a pipeline without launch parameters.
	gluon::PipelineCompiler<> no_params_compiler(context);
	auto no_params_module = no_params_compiler.create_module(rt_program_optixir);
	auto no_params_raygen = gluon::Program::raygen(no_params_module->entry("__raygen__no_params"));
	auto no_params_pipeline = no_params_compiler.link({ no_params_raygen });
	const auto output_record = no_params_raygen->record(output.span());
	ns::Array<gluon::SbtRecord<dev::Span<int>>> dev_output_record(allocator, 1);
	stream.copy(dev_output_record.data(), &output_record, 1);
	sbt.set_raygen_record(dev_output_record.cspan<1>());
	no_params_pipeline.launch(stream, sbt, 1).copy(&result, output.data(), 1).sync();
	assert(result == 91);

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
	auto header_pipeline = compiler.link({ trace, program_ms, program_bi }, { .maxTraceDepth = 1 });
	using TraceRecord = gluon::SbtRecord<OptixTraversableHandle>;
	const auto record = trace->record(gas.handle());
	ns::Array<TraceRecord> dev_trace(allocator, 1);
	stream.copy(dev_trace.data(), &record, 1);
	sbt.set_raygen_record(dev_trace.cspan<1>());
	sbt.set_miss_records(dev_records.subspan(1, 1));
	sbt.set_hitgroup_records(dev_data_records.subspan(3, 1));
	header_pipeline.launch(stream, launch_params.cspan<1>(), sbt, 1).copy(&result, output.data(), 1).sync();
	assert(result == header.value);
#endif
}
