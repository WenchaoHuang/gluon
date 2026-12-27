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

#include "accel_struct.h"
#include "device_context.h"
#include <nucleus/logger.h>
#include <nucleus/utility.h>
#include <nucleus/stream.h>
#include <optix_stubs.h>

GLUON_USING_NAMESPACE

/*********************************************************************************
*******************************    AccelStruct    ********************************
*********************************************************************************/

AccelStruct::AccelStruct(std::shared_ptr<DeviceContext> device_ctx) : device_ctx_(device_ctx), traversable_(0), header_size_(0)
{
	build_options_ = OptixAccelBuildOptions{};
}


OptixResult AccelStruct::submit_build(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const OptixBuildInput> build_inputs,
									 const OptixAccelBuildOptions & options, const OptixAccelBufferSizes & sizes, dev::Span<ns::byte> output)
{
	constexpr size_t alignment = OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT;
	const size_t bytes = options.operation == OPTIX_BUILD_OPERATION_UPDATE ? sizes.tempUpdateSizeInBytes : sizes.tempSizeInBytes;

	//	Allow for padding when the arena's base address is not aligned for OptiX.
	if (bytes != 0)
		scratch.reserve(bytes + alignment - 1);

	scratch.reuse();

	auto tmp = scratch.allocate_bytes(bytes, alignment);

	OptixTraversableHandle traversable = 0;

	OptixResult err = optixAccelBuild(device_ctx_->handle(), stream.handle(), &options, build_inputs.data(), (uint32_t)build_inputs.size(),
									  (CUdeviceptr)tmp.data(), tmp.size_bytes(), (CUdeviceptr)output.data(), output.size_bytes(), &traversable, nullptr, 0);

	if (err == OPTIX_SUCCESS)
		traversable_ = traversable;

	return err;
}


void AccelStruct::build(ns::Stream & stream, ns::AllocPtr allocator, ns::ScratchArena & scratch, ns::Span<const OptixBuildInput> build_inputs, BuildOptions build_options)
{
	//	Compaction is intentionally not supported (see class doc for rationale).
	//	Strip the flag and warn if the caller passed it anyway.
	if (build_options.build_flags & OPTIX_BUILD_FLAG_ALLOW_COMPACTION)
	{
		build_options.build_flags = OptixBuildFlags(build_options.build_flags & ~OPTIX_BUILD_FLAG_ALLOW_COMPACTION);

		NS_WARNING_LOG("OPTIX_BUILD_FLAG_ALLOW_COMPACTION is not supported and will be ignored.");
	}

	OptixAccelBufferSizes accel_buffer_sizes = {};
	OptixAccelBuildOptions optix_build_options = {};

	optix_build_options.buildFlags = build_options.build_flags;
	optix_build_options.operation = OPTIX_BUILD_OPERATION_BUILD;
	optix_build_options.motionOptions = build_options.motion_options;

	OptixResult err = optixAccelComputeMemoryUsage(device_ctx_->handle(), &optix_build_options, build_inputs.data(), (uint32_t)build_inputs.size(), &accel_buffer_sizes);

	if (err == OPTIX_SUCCESS)
	{
		build_options.header_size = ns::align_up(build_options.header_size, OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT);

		const size_t output_size = build_options.header_size + accel_buffer_sizes.outputSizeInBytes;

		//	Keep the previous output and its layout together until OptiX accepts the build.
		const bool replace_output = output_buffer_.allocator() != allocator || output_buffer_.size_bytes() != output_size;

		ns::Array<ns::byte> new_output;

		if (replace_output)
			new_output.reallocate(allocator, output_size);

		auto & output = replace_output ? new_output : output_buffer_;

		err = this->submit_build(stream, scratch, build_inputs, optix_build_options, accel_buffer_sizes, output.subspan(build_options.header_size));

		if (err == OPTIX_SUCCESS && replace_output)
			output_buffer_.swap(new_output);
	}

	if (err != OPTIX_SUCCESS)
	{
		NS_ERROR_LOG("Failed to build acceleration structure: %s.", optixGetErrorString(err));

		throw err;
	}

	num_sbt_records_ = count_sbt_records(build_inputs);
	header_size_ = build_options.header_size;
	build_options_ = optix_build_options;
	buffer_sizes_ = accel_buffer_sizes;
}


bool AccelStruct::rebuild(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const OptixBuildInput> build_inputs)
{
	if (this->empty())
		return false;

	OptixAccelBufferSizes accel_buffer_sizes = buffer_sizes_;

	if (build_inputs.empty())
	{
		build_inputs = cached_build_inputs_;
	}
	else
	{
		OptixResult err = optixAccelComputeMemoryUsage(device_ctx_->handle(), &build_options_, build_inputs.data(), (uint32_t)build_inputs.size(), &accel_buffer_sizes);

		if (err != OPTIX_SUCCESS)
		{
			NS_ERROR_LOG("Failed to query acceleration structure memory requirements: %s.", optixGetErrorString(err));

			throw err;
		}

		if (accel_buffer_sizes.outputSizeInBytes > this->output_capacity())
		{
			NS_ERROR_LOG("Rebuild requires %zu output bytes, but only %zu are available. Call build() to resize the output buffer.",
						 accel_buffer_sizes.outputSizeInBytes, this->output_capacity());

			throw OPTIX_ERROR_INVALID_OPERATION;
		}
	}

	OptixResult err = this->submit_build(stream, scratch, build_inputs, build_options_, accel_buffer_sizes, output_buffer_.subspan(header_size_));

	if (err != OPTIX_SUCCESS)
	{
		NS_ERROR_LOG("Failed to rebuild acceleration structure: %s.", optixGetErrorString(err));

		throw err;
	}

	num_sbt_records_ = count_sbt_records(build_inputs);
	buffer_sizes_ = accel_buffer_sizes;
	return true;
}


bool AccelStruct::refit(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const OptixBuildInput> build_inputs)
{
	if (!this->allow_update())
	{
		NS_WARNING_LOG("Acceleration structure is non-updatable!");
		return false;
	}

	if (this->empty())
		return false;

	OptixAccelBuildOptions options = build_options_;
	options.operation = OPTIX_BUILD_OPERATION_UPDATE;

	OptixResult err = this->submit_build(stream, scratch, build_inputs, options, buffer_sizes_, output_buffer_.subspan(header_size_));

	if (err != OPTIX_SUCCESS)
	{
		NS_ERROR_LOG("Failed to refit acceleration structure: %s.", optixGetErrorString(err));

		throw err;
	}

	return true;
}


unsigned int AccelStruct::count_sbt_records(ns::Span<const OptixBuildInput> build_inputs)
{
	unsigned int count = 0;

	for (const auto & input : build_inputs)
	{
		switch (input.type)
		{
			case OPTIX_BUILD_INPUT_TYPE_TRIANGLES:
				count += input.triangleArray.numSbtRecords;
				break;
			case OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES:
			#if OPTIX_VERSION >= 70100
				count += input.customPrimitiveArray.numSbtRecords;
			#else
				count += input.aabbArray.numSbtRecords;
			#endif
				break;
			#if OPTIX_VERSION >= 70100
			case OPTIX_BUILD_INPUT_TYPE_CURVES:
				//	All primitives in a curve build input share one SBT record.
				++count;
				break;
			#endif
			#if OPTIX_VERSION >= 70500
			case OPTIX_BUILD_INPUT_TYPE_SPHERES:
				count += input.sphereArray.numSbtRecords;
				break;
			#endif
			default:
				break;
		}
	}
	return count;
}
