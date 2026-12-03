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

#include <nucleus/array.h>
#include <nucleus/device.h>
#include <nucleus/stream.h>
#include <nucleus/runtime.h>

#include <gluon/accel_struct.h>
#include <gluon/device_context.h>

/*********************************************************************************
****************************    test_accel_struct    *****************************
*********************************************************************************/

void test_accel_struct()
{
	auto device = ns::Runtime::device(0);
	auto device_ctx = gluon::DeviceContext::create(device);
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();

	//	Accel structs can be directly constructed by passing a device context.
	auto inst_accel_struct = std::make_unique<gluon::InstAccelStruct>(device_ctx);
	auto accel_struct_aabb = std::make_unique<gluon::AccelStructAabb>(device_ctx);
	auto accel_struct_triangle = std::make_unique<gluon::AccelStructTriangle>(device_ctx);

	assert(inst_accel_struct != nullptr);
	assert(accel_struct_aabb != nullptr);
	assert(accel_struct_triangle != nullptr);
#if OPTIX_VERSION >= 70100
	auto accel_struct_curve = std::make_unique<gluon::AccelStructCurve>(device_ctx);
	assert(accel_struct_curve != nullptr);
#endif
#if OPTIX_VERSION >= 70500
	auto accel_struct_sphere = std::make_unique<gluon::AccelStructSphere>(device_ctx);
	assert(accel_struct_sphere != nullptr);
#endif
}
