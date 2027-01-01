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

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <optix_device.h>
#include "launch_params.h"
#include <gluon/macros.h>
#include <gluon/accel_struct.cuh>

__RT_CONSTANT__ LaunchParams launch_params = {};

/*********************************************************************************
*********************************    kernels    **********************************
*********************************************************************************/

__RT_KERNEL__ void __raygen__()
{
	launch_params.output[optixGetLaunchIndex().x] = *reinterpret_cast<const int*>(optixGetSbtDataPointer());
}


__RT_KERNEL__ void __raygen__no_params()
{
	auto output = *reinterpret_cast<const dev::Span<int>*>(optixGetSbtDataPointer());

	output[optixGetLaunchIndex().x] = 91;
}


#if OPTIX_VERSION >= 80100
__RT_KERNEL__ void __raygen__gas_header()
{
	const auto gas = *reinterpret_cast<const OptixTraversableHandle*>(optixGetSbtDataPointer());
	optixTrace(gas, float3{ 0, 0, -2 }, float3{ 0, 0, 1 }, 0.0f, 4.0f, 0.0f, 255,
			   OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0);
}
#endif


__RT_KERNEL__ void __anyhit__()
{

}


__RT_KERNEL__ void __closesthit__()
{
#if OPTIX_VERSION >= 80100
	launch_params.output[0] = gluon::gas_header<GasHeader>()->value;
#endif
}


__RT_KERNEL__ void __intersection__()
{

}


__RT_KERNEL__ void __direct_callable__()
{

}


__RT_KERNEL__ void __continuation_callable__()
{

}


__RT_KERNEL__ void __exception__()
{

}


__RT_KERNEL__ void __miss__()
{

}