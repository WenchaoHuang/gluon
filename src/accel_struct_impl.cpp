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

PHOTON_USING_NAMESPACE

/*********************************************************************************
*******************************    AccelStruct    ********************************
*********************************************************************************/

AccelStruct::AccelStruct(std::shared_ptr<DeviceContext> device_ctx) : device_ctx_(device_ctx), traversable_(0), header_size_(0)
{
	build_options_ = OptixAccelBuildOptions{};
}


void AccelStruct::build(ns::Stream & stream, ns::AllocPtr allocator, const std::vector<OptixBuildInput> & build_inputs, BuildOptions build_options)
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

		tmp_buffer_.reallocate(allocator, NS_MAX(accel_buffer_sizes.tempSizeInBytes, accel_buffer_sizes.tempUpdateSizeInBytes));

		//!	First \p header_size bytes for storing user data.
		output_buffer_.reallocate(allocator, build_options.header_size + accel_buffer_sizes.outputSizeInBytes);

		err = optixAccelBuild(device_ctx_->handle(), stream.handle(), &optix_build_options, build_inputs.data(), (uint32_t)build_inputs.size(),
							  (CUdeviceptr)tmp_buffer_.data(), tmp_buffer_.size_bytes(), CUdeviceptr(output_buffer_.data() + build_options.header_size),
							  output_buffer_.size_bytes() - build_options.header_size, &traversable_, nullptr, 0);
	}

	if (err != OPTIX_SUCCESS)
	{
		NS_ERROR_LOG("Failed to build acceleration structure: %s.", optixGetErrorString(err));

		throw err;
	}

	header_size_ = build_options.header_size;
	build_options_ = optix_build_options;
}


void AccelStruct::rebuild(ns::Stream & stream, const std::vector<OptixBuildInput> & build_inputs)
{
	if (traversable_ != 0)
	{
		OptixResult err = OPTIX_SUCCESS;

		build_options_.operation = OPTIX_BUILD_OPERATION_BUILD;

		err = optixAccelBuild(device_ctx_->handle(), stream.handle(), &build_options_, build_inputs.data(), (uint32_t)build_inputs.size(),
							  (CUdeviceptr)tmp_buffer_.data(), tmp_buffer_.size_bytes(), CUdeviceptr(output_buffer_.data() + header_size_),
							  output_buffer_.size_bytes() - header_size_, &traversable_, nullptr, 0);

		if (err != OPTIX_SUCCESS)
		{
			NS_ERROR_LOG("Failed to rebuild acceleration structure: %s.", optixGetErrorString(err));

			throw err;
		}
	}
}


void AccelStruct::refit(ns::Stream & stream, const std::vector<OptixBuildInput> & build_inputs)
{
	OptixResult err = OPTIX_SUCCESS;

	if (this->allow_update() && (traversable_ != 0))
	{
		build_options_.operation = OPTIX_BUILD_OPERATION_UPDATE;

		err = optixAccelBuild(device_ctx_->handle(), stream.handle(), &build_options_, build_inputs.data(), (uint32_t)build_inputs.size(),
							  (CUdeviceptr)tmp_buffer_.data(), tmp_buffer_.size_bytes(), CUdeviceptr(output_buffer_.data() + header_size_),
							  output_buffer_.size_bytes() - header_size_, &traversable_, nullptr, 0);

		if (err != OPTIX_SUCCESS)
		{
			NS_ERROR_LOG("Failed to refit acceleration structure: %s.", optixGetErrorString(err));

			throw err;
		}
	}
	else if (!this->allow_update())
	{
		NS_WARNING_LOG("Acceleration structure is non-updatable!");
	}
}
