/**
 *	Copyright (c) 2026 Wenchao Huang <physhuangwenchao@gmail.com>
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

#include "fwd.h"
#include <optix_types.h>

namespace GLUON_NAMESPACE
{
	/*****************************************************************************
	*******************************    Instance    *******************************
	*****************************************************************************/

	/**
	 *	@brief		Create an instance with an identity transform and visibility mask 0xff.
	 *	@note		The instance ID, SBT offset and flags default to zero.
	 */
	[[nodiscard]] NS_CUDA_CALLABLE_INLINE OptixInstance make_instance(OptixTraversableHandle handle) noexcept
	{
		OptixInstance instance = {};
		instance.transform[0] = instance.transform[5] = instance.transform[10] = 1.0f;
		instance.traversableHandle = handle;
		instance.visibilityMask = 0xff;
		return instance;
	}


	//!	@brief		Set the row-major 3x4 object-to-world transform, with translation in the last column.
	NS_CUDA_CALLABLE_INLINE void set_transform(OptixInstance & instance, const Mat3x4 & transform) noexcept
	{
		for (int i = 0; i < 3; ++i)
		{
			const auto & row = transform.rows[i];
			instance.transform[4 * i + 0] = row.x;
			instance.transform[4 * i + 1] = row.y;
			instance.transform[4 * i + 2] = row.z;
			instance.transform[4 * i + 3] = row.w;
		}
	}
}
