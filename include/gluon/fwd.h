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
#include <nucleus/fwd.h>
#include <nucleus/version.h>
#include <nucleus/vector_types.h>

/*********************************************************************************
***************************    Forward Declarations    ***************************
*********************************************************************************/

namespace GLUON_NAMESPACE
{
	class Module;
	class Program;
	class Pipeline;
	class Denoiser;
	class DeviceContext;
	struct ProgramEntry;
	struct DenoiseParams;
	struct ShaderBindingTable;
	template<typename Params = void> class PipelineCompiler;

	class AccelStruct;
	class InstAccelStruct;
	class GeomAccelStruct;
	class AccelStructAabb;
	class AccelStructCurve;
	class AccelStructSphere;
	class AccelStructTriangle;

	class BuildInputAabbs;
	class BuildInputCurves;
	class BuildInputSpheres;
	class BuildInputTriangles;

	struct NS_ALIGN(16) Color4f { float r, g, b, a; };
	struct NS_ALIGN(16) Mat3x4 { ns::float4 rows[3]; };
	struct NS_ALIGN(16) Mat4x4 { ns::float4 rows[4]; };
	struct NS_ALIGN(8) Aabb { ns::float3 lower, upper; };

	inline constexpr ns::Version VERSION{ GLUON_VERSION_MAJOR, GLUON_VERSION_MINOR, GLUON_VERSION_PATCH };

	/*****************************************************************************
	******************************    Type alias    ******************************
	*****************************************************************************/

	using SharedContext = std::shared_ptr<DeviceContext>;
}
