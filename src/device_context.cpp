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
#include "pipeline_impl.h"
#include "denoiser_impl.h"
#include "device_context.h"

#include <nucleus/device.h>
#include <nucleus/logger.h>

#include <optix_stubs.h>
#include <optix_function_table_definition.h>

#if OPTIX_VERSION < 70000
	#error "Requires Optix version >= 7.0.0!"
#endif

PHOTON_USING_NAMESPACE

/*********************************************************************************
*********************************    optixLog    *********************************
*********************************************************************************/

static void optixLog(unsigned int level, const char * tag, const char * msg, [[maybe_unused]] void * user_data)
{
	switch (level)
	{
		case 1:		NS_ASSERT_LOG("[%s]: %s", tag, msg);		NS_ASSERT(false);		break;
		case 2:		NS_ERROR_LOG("[%s]: %s", tag, msg);									break;
		case 3:		NS_WARNING_LOG("[%s]: %s", tag, msg);								break;
		case 4:		NS_INFO_LOG("[%s]: %s", tag, msg);									break;
		default:																		break;
	}
};

/*********************************************************************************
******************************    DeviceContext    *******************************
*********************************************************************************/

DeviceContext::DeviceContext(ns::Device * device, int log_level, [[maybe_unused]] bool validation_mode) : device_(device), context_(nullptr), dev_prop_({})
{
	OptixResult err = optixInit();

	if (err == OPTIX_SUCCESS)
	{
		device->init();

		OptixDeviceContextOptions					device_ctx_options = {};
	#if OPTIX_VERSION >= 70200
		device_ctx_options.validationMode			= validation_mode ? OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL : OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_OFF;
	#endif
		device_ctx_options.logCallbackLevel			= NS_MIN(NS_MAX(0, log_level), 4);	//!	0 -> Disable, 1 -> Fatal, 2 -> Error, 3 -> Warning, 4 -> Info.
		device_ctx_options.logCallbackFunction		= optixLog;
		device_ctx_options.logCallbackData			= device;

		err = optixDeviceContextCreate(nullptr, &device_ctx_options, &context_);

		if (err == OPTIX_SUCCESS)
		{
		#if (OPTIX_VERSION >= 70000)
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_RTCORE_VERSION, &dev_prop_.version, sizeof(DeviceProp::version));
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_SBT_OFFSET, &dev_prop_.maxSbtOffset, sizeof(DeviceProp::maxSbtOffset));
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_TRACE_DEPTH, &dev_prop_.maxTraceDepth, sizeof(DeviceProp::maxTraceDepth));
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCE_ID, &dev_prop_.maxInstanceID, sizeof(DeviceProp::maxInstanceID));
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCES_PER_IAS, &dev_prop_.maxInstancesPerIAS, sizeof(DeviceProp::maxInstancesPerIAS));
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_PRIMITIVES_PER_GAS, &dev_prop_.maxPrimitivesPerGAS, sizeof(DeviceProp::maxPrimitivesPerGAS));
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_SBT_RECORDS_PER_GAS, &dev_prop_.maxSbtRecordsPerGAS, sizeof(DeviceProp::maxSbtRecordsPerGAS));
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_TRAVERSABLE_GRAPH_DEPTH, &dev_prop_.maxTraversableGraphDepth, sizeof(DeviceProp::maxTraversableGraphDepth));
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_LIMIT_NUM_BITS_INSTANCE_VISIBILITY_MASK, &dev_prop_.numBitsInstanceVisiblityMask, sizeof(DeviceProp::numBitsInstanceVisiblityMask));
		#endif
		#if (OPTIX_VERSION >= 80100)
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING, &dev_prop_.shaderExecutionReordering, sizeof(DeviceProp::shaderExecutionReordering));
		#endif
		#if (OPTIX_VERSION >= 90000)
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_CLUSTER_ACCEL, &dev_prop_.clusterAccel, sizeof(DeviceProp::clusterAccel));
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_COOP_VEC, &dev_prop_.cooperativeVector, sizeof(DeviceProp::cooperativeVector));
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_CLUSTER_VERTICES, &dev_prop_.maxClusterVertices, sizeof(DeviceProp::maxClusterVertices));
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_CLUSTER_TRIANGLES, &dev_prop_.maxClusterTriangles, sizeof(DeviceProp::maxClusterTriangles));
			optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_STRUCTURED_GRID_RESOLUTION, &dev_prop_.maxStructuredGridResolution, sizeof(DeviceProp::maxStructuredGridResolution));
		#endif

			NS_INFO_LOG("Creating Optix context on device(%d) successfully, RT-Core version: %d.", device->id(), dev_prop_.version);

			return;
		}
	}

	NS_ERROR_LOG("Failed to create Optix context on device(%d): %s.", device->id(), optixGetErrorString(err));

	throw err;
}


std::shared_ptr<Module> DeviceContext::create_module(const unsigned char * ptx_str, size_t ptx_size,
													 const OptixPipelineCompileOptions & pipeline_compile_options,
													 const OptixModuleCompileOptions & module_compile_options)
{
	OptixModule module = nullptr;

#if OPTIX_VERSION >= 70700
	OptixResult err = optixModuleCreate(context_, &module_compile_options, &pipeline_compile_options, (const char*)ptx_str, ptx_size, nullptr, nullptr, &module);
#else
	OptixResult result = optixModuleCreateFromPTX(context_, &module_compile_options, &pipeline_compile_options, (const char*)ptx_str, ptx_size, nullptr, nullptr, &module);
#endif

	if (err == OPTIX_SUCCESS)
	{
		return std::make_shared<ModuleImpl>(this->shared_from_this(), module);
	}

	NS_ERROR_LOG("%s.", optixGetErrorString(err));

	throw err;
}


ProgramEntry DeviceContext::get_builtin_IS_entry(OptixBuiltinISOptions builtin_options, const OptixPipelineCompileOptions & pipeline_compile_options)
{
	OptixModule builtin_module = nullptr;

	OptixModuleCompileOptions module_compile_options = {};

	OptixResult err = optixBuiltinISModuleGet(context_, &module_compile_options, &pipeline_compile_options, &builtin_options, &builtin_module);

	if (err != OPTIX_SUCCESS)
	{
		NS_ERROR_LOG("%s.", optixGetErrorString(err));

		return ProgramEntry(nullptr, "");
	}

	// Wrap the builtin module in a ModuleImpl for lifetime management
	auto module = std::make_shared<ModuleImpl>(this->shared_from_this(), builtin_module);

	return ProgramEntry(module, "__builtin_intersection__");
}


std::unique_ptr<InstAccelStruct> DeviceContext::create_inst_accel_struct()
{
	return std::make_unique<InstAccelStruct>(this->shared_from_this());
}


std::unique_ptr<AccelStructAabb> DeviceContext::create_accel_struct_aabb()
{
	return std::make_unique<AccelStructAabb>(this->shared_from_this());
}


std::unique_ptr<AccelStructCurve> DeviceContext::create_accel_struct_curve()
{
	return std::make_unique<AccelStructCurve>(this->shared_from_this());
}


std::unique_ptr<AccelStructSphere> DeviceContext::create_accel_struct_sphere()
{
	return std::make_unique<AccelStructSphere>(this->shared_from_this());
}


std::unique_ptr<AccelStructTriangle> DeviceContext::create_accel_struct_triangle()
{
	return std::make_unique<AccelStructTriangle>(this->shared_from_this());
}


std::unique_ptr<Denoiser> DeviceContext::create_denoiser()
{
	return std::make_unique<DenoiserImpl>(this->shared_from_this());
}


DeviceContext::~DeviceContext()
{
	if (context_ != nullptr)
	{
		OptixResult err = optixDeviceContextDestroy(context_);

		NS_ERROR_LOG_IF(err != OPTIX_SUCCESS, "%s.", optixGetErrorString(err));
	}
}
