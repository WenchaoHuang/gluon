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


void AccelStruct::build(ns::Stream & stream, ns::AllocPtr allocator, ns::Span<const OptixBuildInput> build_inputs, BuildOptions build_options)
{
	//	Compaction is intentionally not supported (see class doc for rationale).
	//	Strip the flag and warn if the caller passed it anyway.
	if (build_options.build_flags & OPTIX_BUILD_FLAG_ALLOW_COMPACTION)
	{
		build_options.build_flags = OptixBuildFlags(build_options.build_flags & ~OPTIX_BUILD_FLAG_ALLOW_COMPACTION);

		NS_WARNING_LOG("OPTIX_BUILD_FLAG_ALLOW_COMPACTION is not supported and will be ignored.");
	}

	OptixTraversableHandle traversable = 0;
	OptixAccelBufferSizes accel_buffer_sizes = {};
	OptixAccelBuildOptions optix_build_options = {};

	optix_build_options.buildFlags = build_options.build_flags;
	optix_build_options.operation = OPTIX_BUILD_OPERATION_BUILD;
	optix_build_options.motionOptions = build_options.motion_options;

	OptixResult err = optixAccelComputeMemoryUsage(device_ctx_->handle(), &optix_build_options, build_inputs.data(), (uint32_t)build_inputs.size(), &accel_buffer_sizes);

	if (err == OPTIX_SUCCESS)
	{
		build_options.header_size = ns::align_up(build_options.header_size, OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT);

		const size_t tmp_size = NS_MAX(accel_buffer_sizes.tempSizeInBytes, accel_buffer_sizes.tempUpdateSizeInBytes);
		const size_t output_size = build_options.header_size + accel_buffer_sizes.outputSizeInBytes;

		//	Keep the previous buffers and their layout together until OptiX accepts the build.
		const bool replace_tmp = tmp_buffer_.allocator() != allocator || tmp_buffer_.size_bytes() != tmp_size;
		const bool replace_output = output_buffer_.allocator() != allocator || output_buffer_.size_bytes() != output_size;

		ns::Array<ns::byte> new_tmp, new_output;

		if (replace_tmp)
			new_tmp.reallocate(allocator, tmp_size);

		if (replace_output)
			new_output.reallocate(allocator, output_size);

		auto tmp = replace_tmp ? new_tmp.data() : tmp_buffer_.data();
		auto output = replace_output ? new_output.data() : output_buffer_.data();

		err = optixAccelBuild(device_ctx_->handle(), stream.handle(), &optix_build_options, build_inputs.data(), (uint32_t)build_inputs.size(),
							  (CUdeviceptr)tmp, tmp_size, CUdeviceptr(output + build_options.header_size),
							  accel_buffer_sizes.outputSizeInBytes, &traversable, nullptr, 0);

		if (err == OPTIX_SUCCESS)
		{
			if (replace_tmp)
				tmp_buffer_.swap(new_tmp);

			if (replace_output)
				output_buffer_.swap(new_output);
		}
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
	traversable_ = traversable;
}


bool AccelStruct::rebuild(ns::Stream & stream, ns::Span<const OptixBuildInput> build_inputs)
{
	if (this->empty())
		return false;

	ns::Array<ns::byte> new_tmp;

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

		//	Reserve enough scratch for both the rebuild and subsequent refits.
		const size_t tmp_size = NS_MAX(accel_buffer_sizes.tempSizeInBytes, accel_buffer_sizes.tempUpdateSizeInBytes);

		if (tmp_size > tmp_buffer_.size_bytes())
			new_tmp.reallocate(tmp_buffer_.allocator(), tmp_size);
	}

	OptixTraversableHandle traversable = 0;

	auto & tmp = new_tmp.empty() ? tmp_buffer_ : new_tmp;

	OptixResult err = optixAccelBuild(device_ctx_->handle(), stream.handle(), &build_options_, build_inputs.data(), (uint32_t)build_inputs.size(),
									  (CUdeviceptr)tmp.data(), tmp.size_bytes(), CUdeviceptr(output_buffer_.data() + header_size_),
									  this->output_capacity(), &traversable, nullptr, 0);

	if (err != OPTIX_SUCCESS)
	{
		NS_ERROR_LOG("Failed to rebuild acceleration structure: %s.", optixGetErrorString(err));

		throw err;
	}

	if (!new_tmp.empty())
		tmp_buffer_.swap(new_tmp);

	num_sbt_records_ = count_sbt_records(build_inputs);
	buffer_sizes_ = accel_buffer_sizes;
	traversable_ = traversable;
	return true;
}


bool AccelStruct::refit(ns::Stream & stream, ns::Span<const OptixBuildInput> build_inputs)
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

	OptixTraversableHandle traversable = 0;
	OptixResult err = optixAccelBuild(device_ctx_->handle(), stream.handle(), &options, build_inputs.data(), (uint32_t)build_inputs.size(),
									  (CUdeviceptr)tmp_buffer_.data(), tmp_buffer_.size_bytes(), CUdeviceptr(output_buffer_.data() + header_size_),
									  this->output_capacity(), &traversable, nullptr, 0);

	if (err != OPTIX_SUCCESS)
	{
		NS_ERROR_LOG("Failed to refit acceleration structure: %s.", optixGetErrorString(err));

		throw err;
	}

	traversable_ = traversable;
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
