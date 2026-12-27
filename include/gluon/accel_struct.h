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

#include "fwd.h"
#include "build_inputs.h"
#include <nucleus/span.h>
#include <nucleus/array.h>
#include <nucleus/dev_span.h>
#include <nucleus/vector_types.h>
#include <optix.h>

//	Backward compatibility: OptixBuildInputAabbArray was renamed to
//	OptixBuildInputCustomPrimitiveArray in OptiX 7.1.
#if OPTIX_VERSION < 70100
	typedef OptixBuildInputAabbArray		OptixBuildInputCustomPrimitiveArray;
#endif

namespace GLUON_NAMESPACE
{
	/*****************************************************************************
	*****************************    AccelStruct    ******************************
	*****************************************************************************/

	/**
	 *	@brief		Base class for acceleration structures.
	 * 
	 *	@details	Manages GPU buffer state and implements `build` / `rebuild` / `refit` logic
	 *				shared by all concrete subclasses.
	 *	
	 *	A note on compaction (`OPTIX_BUILD_FLAG_ALLOW_COMPACTION`):
	 *	Compaction would reduce GAS memory footprint by ~30-50% for static geometry,
	 *	but introduces significant API and implementation complexity:
	 *	- Requires a CPU-GPU sync after `optixAccelBuild` to read the compacted size,
	 *	  breaking the async build pipeline.
	 *	- Is mutually exclusive with `OPTIX_BUILD_FLAG_ALLOW_UPDATE`, meaning it
	 *	  cannot be used with refit workflows (skinned meshes, particles, etc.).
	 *	- Has no measurable effect on traversal performance.
	 *	- Adds an extra GPU buffer and doubles the number of code paths in `build` / `rebuild` / `refit`.
	 *	
	 *	For these reasons, compaction is intentionally omitted from this wrapper.
	 *	The single output buffer path keeps the implementation lean and the build
	 *	pipeline fully asynchronous.
	 */
	class AccelStruct
	{
		NS_NONCOPYABLE(AccelStruct)

	public:

		//	Construct with the device context that owns this structure.
		GLUON_API explicit AccelStruct(std::shared_ptr<class DeviceContext> device_ctx);

	public:

		//	Struct encapsulating build options for acceleration structure construction.
		struct BuildOptions
		{
			size_t					header_size;
			OptixBuildFlags			build_flags;
			OptixMotionOptions		motion_options;
		};

		//	Returns true if the acceleration structure has not been built yet.
		bool empty() const { return traversable_ == 0; }

		//!	Returns the aligned size of the user header in bytes.
		size_t header_size() const { return header_size_; }

		//!	Returns the native OptiX traversable handle.
		OptixTraversableHandle handle() const { return traversable_; }

		//!	Returns the build scratch bytes reported by the last successful build().
		size_t build_scratch_size() const { return buffer_sizes_.tempSizeInBytes; }

		//!	Returns the OptiX output bytes required by the last successful build(), excluding the user header.
		size_t required_output_size() const { return buffer_sizes_.outputSizeInBytes; }

		//!	Returns the refit scratch bytes reported by the last successful build(), or zero if updates were disabled.
		size_t update_scratch_size() const { return buffer_sizes_.tempUpdateSizeInBytes; }

		//!	Returns the allocated output capacity in bytes, excluding the aligned user header.
		size_t output_capacity() const { return output_buffer_.size_bytes() - header_size_; }

		//!	Returns the device context associated with this acceleration structure.
		std::shared_ptr<class DeviceContext> device_context() const { return device_ctx_; }

		//!	Returns true if the acceleration structure was built with update support.
		bool allow_update() const { return (build_options_.buildFlags & OPTIX_BUILD_FLAG_ALLOW_UPDATE) != 0; }

		/**
		 *	@brief		Device pointer to the header buffer of a GAS (Geometry Acceleration Structure).
		 *
		 *	@details	This returns a pointer to the metadata header associated with the GAS.
		 *				The header region is placed before the OptiX acceleration data and is designed
		 *				for user-defined information such as primitive offsets, material indices,
		 *				or any custom per-GAS data layout.
		 *
		 *	@details	Memory layout example (including alignment considerations):
		 *				|------ user header buffer ------|--------- GAS output buffer --------- ... |
		 *				       ^ returned pointer                   ^BVH and geometry data
		 *
		 *	@note		The size of the header region will be aligned up to `OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT`.
		 *				That means the actual offset to the GAS acceleration data may be larger than the
		 *				raw header struct size and should be computed accordingly.
		 *
		 *	@note		This header is **intended to be accessed and interpreted by the application**,
		 *				and its structure is defined by the user. It can be used directly on device-side
		 *				kernels without copying back to host.
		 *
		 *	@example	auto geoBuffer = reinterpret_cast<const GeoBuffer*>(optixGetGASPointerFromHandle(optixGetGASTraversableHandle()) - headerSizeInBytes);
		 *	@note		API `optixGetGASPointerFromHandle` requires `OPTIX_VERSION >= 8.1.0`.
		 *
		 */
		dev::Span<unsigned char> gas_header_buffer()
		{
			return (header_size_ != 0) ? dev::Span<unsigned char>(output_buffer_.data(), header_size_) : dev::Span<unsigned char>(nullptr, 0);
		}

	protected:

		//!	Internal build helper called by each concrete subclass build() method.
		GLUON_API void build(ns::Stream & stream, ns::AllocPtr allocator, const std::vector<OptixBuildInput> & build_inputs, BuildOptions build_options);

		//!	Rebuilds the acceleration structure in-place using the existing buffers.
		GLUON_API void rebuild(ns::Stream & stream, const std::vector<OptixBuildInput> & build_inputs);

		/**
		 *	@brief		Refits the acceleration structure without changing topology.
		 *	@warning	Only the device pointers and/or their buffer content may be changed.
		 */
		GLUON_API void refit(ns::Stream & stream, const std::vector<OptixBuildInput> & build_inputs);

		//!	@brief		Counts the total number of SBT records declared by all build inputs.
		static unsigned int count_sbt_records(const std::vector<OptixBuildInput> & build_inputs);

		size_t											header_size_;
		ns::Array<ns::byte>								tmp_buffer_;
		ns::Array<ns::byte>								output_buffer_;
		OptixTraversableHandle							traversable_;
		OptixAccelBuildOptions							build_options_;
		OptixAccelBufferSizes							buffer_sizes_{};
		unsigned int									num_sbt_records_ = 0;
		std::vector<OptixBuildInput>					cached_build_inputs_;
		const std::shared_ptr<class DeviceContext>		device_ctx_;
	};

	/*****************************************************************************
	***************************    GeomAccelStruct    ****************************
	*****************************************************************************/

	//!	Base class for geometry acceleration structures (GAS).
	class GeomAccelStruct : public AccelStruct
	{

	public:

		//!	Construct with the device context that owns this GAS.
		explicit GeomAccelStruct(std::shared_ptr<class DeviceContext> device_ctx) : AccelStruct(std::move(device_ctx)) {}

		//!	Returns the total number of SBT records declared by all GAS build inputs, or zero before build.
		unsigned int num_sbt_records() const { return num_sbt_records_; }
	};

	/*****************************************************************************
	*************************    AccelStructTriangle    **************************
	*****************************************************************************/

	//!	@brief		Concrete GAS for built-in triangle primitives.
	class AccelStructTriangle : public GeomAccelStruct
	{

	public:

		//!	@brief	Constructs an empty triangle GAS associated with the given device context.
		explicit AccelStructTriangle(std::shared_ptr<class DeviceContext> device_ctx) : GeomAccelStruct(std::move(device_ctx)) {}

		//!	@brief	Builds the triangle GAS from the supplied build inputs.
		void build(ns::Stream & stream, ns::AllocPtr allocator, ns::Span<const BuildInputTriangles> build_inputs, BuildOptions build_options)
		{
			triangle_build_inputs_.assign(build_inputs.begin(), build_inputs.end());

			AccelStruct::build(stream, allocator, this->prepare_build_inputs(), build_options);
		}

		//!	@brief	Rebuilds the triangle GAS from the supplied build inputs.
		void rebuild(ns::Stream & stream, ns::Span<const BuildInputTriangles> build_inputs = {})
		{
			if (!build_inputs.empty())
				triangle_build_inputs_.assign(build_inputs.begin(), build_inputs.end());

			AccelStruct::rebuild(stream, this->prepare_build_inputs());
		}

		//!	@brief	Refits the triangle GAS from the supplied build inputs.
		void refit(ns::Stream & stream, ns::Span<const BuildInputTriangles> build_inputs = {})
		{
			if (!build_inputs.empty())
				triangle_build_inputs_.assign(build_inputs.begin(), build_inputs.end());

			AccelStruct::refit(stream, this->prepare_build_inputs());
		}

	private:

		//!	@brief	Helper function to convert triangle build inputs to the generic `OptixBuildInput` format.
		const std::vector<OptixBuildInput> & prepare_build_inputs()
		{
			cached_build_inputs_.resize(triangle_build_inputs_.size());

			for (size_t i = 0; i < cached_build_inputs_.size(); i++)
			{
				cached_build_inputs_[i] = {};
				cached_build_inputs_[i].type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
				cached_build_inputs_[i].triangleArray = triangle_build_inputs_[i].native();
			}
			return cached_build_inputs_;
		}

		std::vector<BuildInputTriangles>	triangle_build_inputs_;
	};

	/*****************************************************************************
	***************************    AccelStructAabb    ****************************
	*****************************************************************************/

	//	Concrete GAS for custom AABB (user-defined intersection) primitives.
	class AccelStructAabb : public GeomAccelStruct
	{

	public:

		//!	@brief	Constructs an empty AABB GAS associated with the given device context.
		explicit AccelStructAabb(std::shared_ptr<class DeviceContext> device_ctx) : GeomAccelStruct(std::move(device_ctx)) {}

		//!	@brief	Builds the AABB GAS from the supplied build inputs.
		void build(ns::Stream & stream, ns::AllocPtr allocator, ns::Span<const BuildInputAabbs> build_inputs, BuildOptions build_options)
		{
			aabb_build_inputs_.assign(build_inputs.begin(), build_inputs.end());

			AccelStruct::build(stream, allocator, this->prepare_build_inputs(), build_options);
		}

		//!	@brief	Rebuilds the AABB GAS from the supplied build inputs.
		void rebuild(ns::Stream & stream, ns::Span<const BuildInputAabbs> build_inputs = {})
		{
			if (!build_inputs.empty())
				aabb_build_inputs_.assign(build_inputs.begin(), build_inputs.end());

			AccelStruct::rebuild(stream, this->prepare_build_inputs());
		}

		//!	@brief	Refits the AABB GAS from the supplied build inputs.
		void refit(ns::Stream & stream, ns::Span<const BuildInputAabbs> build_inputs = {})
		{
			if (!build_inputs.empty())
				aabb_build_inputs_.assign(build_inputs.begin(), build_inputs.end());

			AccelStruct::refit(stream, this->prepare_build_inputs());
		}

	private:

		//!	@brief	Helper function to convert custom primitive build inputs to the generic `OptixBuildInput` format.
		const std::vector<OptixBuildInput> & prepare_build_inputs()
		{
			cached_build_inputs_.resize(aabb_build_inputs_.size());

			for (size_t i = 0; i < cached_build_inputs_.size(); i++)
			{
				cached_build_inputs_[i] = {};
				cached_build_inputs_[i].type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
			#if OPTIX_VERSION >= 70100
				cached_build_inputs_[i].customPrimitiveArray = aabb_build_inputs_[i].native();
			#else
				cached_build_inputs_[i].aabbArray = aabb_build_inputs_[i].native();
			#endif
			}
			return cached_build_inputs_;
		}

		std::vector<BuildInputAabbs>	aabb_build_inputs_;
	};

	/*****************************************************************************
	***************************    AccelStructCurve    ***************************
	*****************************************************************************/
	
#if OPTIX_VERSION >= 70100
	/**
	 *	@note		Requires Optix version >= 7.1.0
	 */
	//	Concrete GAS for built-in curve primitives.
	class AccelStructCurve : public GeomAccelStruct
	{

	public:

		//!	@brief	Constructs an empty curve GAS associated with the given device context.
		explicit AccelStructCurve(std::shared_ptr<class DeviceContext> device_ctx) : GeomAccelStruct(std::move(device_ctx)) {}

		//!	@brief	Builds the curve GAS from the supplied build inputs.
		void build(ns::Stream & stream, ns::AllocPtr allocator, ns::Span<const BuildInputCurves> build_inputs, BuildOptions build_options)
		{
			curve_build_inputs_.assign(build_inputs.begin(), build_inputs.end());

			AccelStruct::build(stream, allocator, this->prepare_build_inputs(), build_options);
		}

		//!	@brief	Rebuilds the curve GAS from the supplied build inputs.
		void rebuild(ns::Stream & stream, ns::Span<const BuildInputCurves> build_inputs = {})
		{
			if (!build_inputs.empty())
				curve_build_inputs_.assign(build_inputs.begin(), build_inputs.end());

			AccelStruct::rebuild(stream, this->prepare_build_inputs());
		}

		//!	@brief	Refits the curve GAS from the supplied build inputs.
		void refit(ns::Stream & stream, ns::Span<const BuildInputCurves> build_inputs = {})
		{
			if (!build_inputs.empty())
				curve_build_inputs_.assign(build_inputs.begin(), build_inputs.end());

			AccelStruct::refit(stream, this->prepare_build_inputs());
		}

	private:

		//!	@brief	Helper function to convert curve build inputs to the generic `OptixBuildInput` format.
		const std::vector<OptixBuildInput> & prepare_build_inputs()
		{
			cached_build_inputs_.resize(curve_build_inputs_.size());

			for (size_t i = 0; i < cached_build_inputs_.size(); i++)
			{
				cached_build_inputs_[i] = {};
				cached_build_inputs_[i].type = OPTIX_BUILD_INPUT_TYPE_CURVES;
				cached_build_inputs_[i].curveArray = curve_build_inputs_[i].native();
			}
			return cached_build_inputs_;
		}

		std::vector<BuildInputCurves>		curve_build_inputs_;
	};
#endif

	/*****************************************************************************
	**************************    AccelStructSphere    ***************************
	*****************************************************************************/

#if OPTIX_VERSION >= 70500
	/**
	 *	@note		Requires Optix version >= 7.5.0
	 */
	//	Concrete GAS for built-in sphere primitives.
	class AccelStructSphere : public GeomAccelStruct
	{

	public:

		//!	@brief	Constructs an empty sphere GAS associated with the given device context.
		explicit AccelStructSphere(std::shared_ptr<class DeviceContext> device_ctx) : GeomAccelStruct(std::move(device_ctx)) {}

		//!	@brief	Builds the sphere GAS from the supplied build inputs.
		void build(ns::Stream & stream, ns::AllocPtr allocator, ns::Span<const BuildInputSpheres> build_inputs, BuildOptions build_options)
		{
			sphere_build_inputs_.assign(build_inputs.begin(), build_inputs.end());

			AccelStruct::build(stream, allocator, this->prepare_build_inputs(), build_options);
		}

		//!	@brief	Rebuilds the sphere GAS from the supplied build inputs.
		void rebuild(ns::Stream & stream, ns::Span<const BuildInputSpheres> build_inputs = {})
		{
			if (!build_inputs.empty())
				sphere_build_inputs_.assign(build_inputs.begin(), build_inputs.end());

			AccelStruct::rebuild(stream, this->prepare_build_inputs());
		}

		//!	@brief	Refits the sphere GAS from the supplied build inputs.
		void refit(ns::Stream & stream, ns::Span<const BuildInputSpheres> build_inputs = {})
		{
			if (!build_inputs.empty())
				sphere_build_inputs_.assign(build_inputs.begin(), build_inputs.end());

			AccelStruct::refit(stream, this->prepare_build_inputs());
		}

	private:

		//!	@brief	Helper function to convert sphere build inputs to the generic `OptixBuildInput` format.
		const std::vector<OptixBuildInput> & prepare_build_inputs()
		{
			cached_build_inputs_.resize(sphere_build_inputs_.size());

			for (size_t i = 0; i < cached_build_inputs_.size(); i++)
			{
				cached_build_inputs_[i] = {};
				cached_build_inputs_[i].type = OPTIX_BUILD_INPUT_TYPE_SPHERES;
				cached_build_inputs_[i].sphereArray = sphere_build_inputs_[i].native();
			}
			return cached_build_inputs_;
		}

		std::vector<BuildInputSpheres>		sphere_build_inputs_;
	};
#endif

	/*****************************************************************************
	***************************    InstAccelStruct    ****************************
	*****************************************************************************/

	//	Concrete IAS (Instance Acceleration Structure).
	class InstAccelStruct : public AccelStruct
	{

	public:

		//!	@brief	Constructs an empty IAS associated with the given device context.
		explicit InstAccelStruct(std::shared_ptr<class DeviceContext> device_ctx) : AccelStruct(std::move(device_ctx)) {}

		//!	@brief	Uploads the current host-side instance data and then builds the IAS.
		void build(ns::Stream & stream, ns::AllocPtr allocator, dev::Span<const OptixInstance> instances, size_t num_instances, BuildOptions build_options)
		{
			AccelStruct::build(stream, allocator, this->makeBuildInput(instances, num_instances), build_options);
		}

		//!	@brief	Uploads the current host-side instance data and then rebuilds the IAS.
		void rebuild(ns::Stream & stream, dev::Span<const OptixInstance> instances, size_t num_instances)
		{
			AccelStruct::rebuild(stream, this->makeBuildInput(instances, num_instances));
		}

		//!	@brief	Uploads the current host-side instance data and then refits the IAS.
		void refit(ns::Stream & stream, dev::Span<const OptixInstance> instances, size_t num_instances)
		{
			AccelStruct::refit(stream, this->makeBuildInput(instances, num_instances));
		}

	private:

		//!	@brief	Helper function to convert instance build input to the generic `OptixBuildInput` format.
		std::vector<OptixBuildInput> & makeBuildInput(dev::Span<const OptixInstance> instances, size_t num_instances)
		{
			cached_build_inputs_.resize(1);
			cached_build_inputs_[0].type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
			cached_build_inputs_[0].instanceArray.instances = (CUdeviceptr)instances.data();
			cached_build_inputs_[0].instanceArray.numInstances = static_cast<unsigned int>(num_instances);
			cached_build_inputs_[0].instanceArray.instanceStride = sizeof(OptixInstance);
			return cached_build_inputs_;
		}
	};
}
