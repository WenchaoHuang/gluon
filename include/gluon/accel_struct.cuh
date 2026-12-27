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

#include "macros.h"
#include <nucleus/utility.h>
#include <type_traits>
#include <optix.h>

#ifndef __CUDACC__
	#error This file should be included in *.cu files only!
#endif

namespace GLUON_NAMESPACE
{
#if OPTIX_VERSION >= 80100
	/**
	 *	@brief		Returns the header of the GAS containing the current hit.
	 *	@note		Available in intersection, any-hit and closest-hit programs.
	 *	@note		Build the GAS with BuildOptions::header_size set to sizeof(Type).
	 */
	template<typename Type> __device__ __forceinline__ const Type * gas_header()
	{
		static_assert(std::is_trivially_copyable_v<Type>, "GAS headers must be trivially copyable.");
		static_assert(alignof(Type) <= OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT, "GAS header alignment exceeds the OptiX buffer alignment.");

		constexpr size_t offset = ns::align_up(sizeof(Type), OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT);

		const auto ptr = optixGetGASPointerFromHandle(optixGetGASTraversableHandle());

		return reinterpret_cast<const Type*>(ptr - offset);
	}
#endif
}
