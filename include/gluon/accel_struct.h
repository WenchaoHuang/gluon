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
#include <nucleus/scratch_arena.h>
#include <nucleus/vector_types.h>
#include <type_traits>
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
	 *	@note		Rebuild and refit return true when submitted to the stream. Both return false
	 *				for an empty structure. Refit also returns false if updates were disabled.
	 *				OptiX errors throw OptixResult.
	 *	@note		Rebuild preserves the output allocation and user header. Scratch grows as needed.
	 *				If the new output would exceed output_capacity(), rebuild throws
	 *				OPTIX_ERROR_INVALID_OPERATION. Use build() to allocate a larger output buffer.
	 *	@note		For both GAS and IAS, rebuild and refit with an empty input span reuse
	 *				the last successfully submitted inputs.
	 *				The application owns the GPU buffers referenced by those inputs.
	 *	@note		Build, rebuild and refit reuse the entire caller-provided ScratchArena.
	 *				Keep its storage alive until the GPU finishes. Order reuse on the same stream
	 *				or use events across streams. Growth can replace the underlying allocation.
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
			size_t					header_size = 0;
			OptixBuildFlags			build_flags = OPTIX_BUILD_FLAG_NONE;
			OptixMotionOptions		motion_options = {};
		};

		//	Returns true if the acceleration structure has not been built yet.
		bool empty() const { return traversable_ == 0; }

		//!	Returns the aligned size of the user header in bytes.
		size_t header_size() const { return header_size_; }

		//!	Returns the native OptiX traversable handle.
		OptixTraversableHandle handle() const { return traversable_; }

		//!	Returns the build scratch bytes for the last successfully submitted build or rebuild.
		size_t build_scratch_size() const { return buffer_sizes_.tempSizeInBytes; }

		//!	Returns the OptiX output bytes required by the last build or rebuild, excluding the user header.
		size_t required_output_size() const { return buffer_sizes_.outputSizeInBytes; }

		//!	Returns the refit scratch bytes for the current layout, or zero if updates were disabled.
		size_t update_scratch_size() const { return this->allow_update() ? buffer_sizes_.tempUpdateSizeInBytes : 0; }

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
		 *	@see		GeomAccelStruct::gas_header() for a typed view of this buffer.
		 *
		 */
		dev::Span<unsigned char> gas_header_buffer()
		{
			return (header_size_ != 0) ? dev::Span<unsigned char>(output_buffer_.data(), header_size_) : dev::Span<unsigned char>(nullptr, 0);
		}

	protected:

		//!	Internal build helper called by each concrete subclass build() method.
		GLUON_API void build(ns::Stream & stream, ns::AllocPtr allocator, ns::ScratchArena & scratch, ns::Span<const OptixBuildInput> build_inputs, BuildOptions build_options);

		//!	Rebuilds in-place and returns true if submitted. An empty span reuses the cached inputs.
		GLUON_API bool rebuild(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const OptixBuildInput> build_inputs);

		/**
		 *	@brief		Refits the acceleration structure without changing topology.
		 *	@return		True if the refit was submitted.
		 *	@warning	Only the device pointers and/or their buffer content may be changed.
		 */
		GLUON_API bool refit(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const OptixBuildInput> build_inputs);

		//!	@brief		Counts the total number of SBT records declared by all build inputs.
		static unsigned int count_sbt_records(ns::Span<const OptixBuildInput> build_inputs);

		size_t											header_size_;
		ns::Array<ns::byte>								output_buffer_;
		OptixTraversableHandle							traversable_;
		OptixAccelBuildOptions							build_options_;
		OptixAccelBufferSizes							buffer_sizes_{};
		unsigned int									num_sbt_records_ = 0;
		std::vector<OptixBuildInput>					cached_build_inputs_;
		const std::shared_ptr<class DeviceContext>		device_ctx_;

	private:

		//!	Submit a build or update using the scratch space required for this operation.
		OptixResult submit_build(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const OptixBuildInput> build_inputs,
								 const OptixAccelBuildOptions & options, const OptixAccelBufferSizes & sizes, dev::Span<ns::byte> output);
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

		/**
		 *	@brief		Returns the device pointer to the GAS header, or nullptr if no header was reserved.
		 *	@note		Set BuildOptions::header_size to sizeof(Type) and use the same type in the hit program.
		 *	@see		gluon::gas_header() in accel_struct.cuh.
		 */
		template<typename Type> Type * gas_header() noexcept
		{
			static_assert(std::is_trivially_copyable_v<Type>, "GAS headers must be trivially copyable.");
			static_assert(alignof(Type) <= OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT, "GAS header alignment exceeds the OptiX buffer alignment.");

			return reinterpret_cast<Type*>(this->gas_header_buffer().data());
		}

	protected:

		//	Native descriptors point into the copied inputs. Commit both vectors together after submission.
		template<typename Type> void build_geometry(ns::Stream & stream, ns::AllocPtr allocator, ns::ScratchArena & scratch, std::vector<Type> & cached, ns::Span<const Type> inputs, BuildOptions options)
		{
			std::vector<Type> pending(inputs.begin(), inputs.end());
			auto native = prepare_build_inputs(pending);

			AccelStruct::build(stream, allocator, scratch, native, options);
			cached.swap(pending);
			cached_build_inputs_.swap(native);
		}

		template<typename Type> bool rebuild_geometry(ns::Stream & stream, ns::ScratchArena & scratch, std::vector<Type> & cached, ns::Span<const Type> inputs)
		{
			if (inputs.empty())
				return AccelStruct::rebuild(stream, scratch, {});

			std::vector<Type> pending(inputs.begin(), inputs.end());
			auto native = prepare_build_inputs(pending);
			const bool submitted = AccelStruct::rebuild(stream, scratch, native);

			if (submitted)
			{
				cached.swap(pending);
				cached_build_inputs_.swap(native);
			}
			return submitted;
		}

		template<typename Type> bool refit_geometry(ns::Stream & stream, ns::ScratchArena & scratch, std::vector<Type> & cached, ns::Span<const Type> inputs)
		{
			if (inputs.empty())
				return AccelStruct::refit(stream, scratch, cached_build_inputs_);

			std::vector<Type> pending(inputs.begin(), inputs.end());
			auto native = prepare_build_inputs(pending);
			const bool submitted = AccelStruct::refit(stream, scratch, native);

			if (submitted)
			{
				cached.swap(pending);
				cached_build_inputs_.swap(native);
			}
			return submitted;
		}

	private:

		template<typename Type> static std::vector<OptixBuildInput> prepare_build_inputs(const std::vector<Type> & inputs)
		{
			std::vector<OptixBuildInput> native(inputs.size());
			for (size_t i = 0; i < inputs.size(); i++)
			{
				if constexpr (std::is_same_v<Type, BuildInputTriangles>)
				{
					native[i].type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
					native[i].triangleArray = inputs[i].native();
				}
				else if constexpr (std::is_same_v<Type, BuildInputAabbs>)
				{
					native[i].type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
				#if OPTIX_VERSION >= 70100
					native[i].customPrimitiveArray = inputs[i].native();
				#else
					native[i].aabbArray = inputs[i].native();
				#endif
				}
			#if OPTIX_VERSION >= 70100
				else if constexpr (std::is_same_v<Type, BuildInputCurves>)
				{
					native[i].type = OPTIX_BUILD_INPUT_TYPE_CURVES;
					native[i].curveArray = inputs[i].native();
				}
			#endif
			#if OPTIX_VERSION >= 70500
				else if constexpr (std::is_same_v<Type, BuildInputSpheres>)
				{
					native[i].type = OPTIX_BUILD_INPUT_TYPE_SPHERES;
					native[i].sphereArray = inputs[i].native();
				}
			#endif
			}
			return native;
		}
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
		void build(ns::Stream & stream, ns::AllocPtr allocator, ns::ScratchArena & scratch, ns::Span<const BuildInputTriangles> build_inputs, BuildOptions build_options = {})
		{
			this->build_geometry(stream, allocator, scratch, triangle_build_inputs_, build_inputs, build_options);
		}

		//!	@brief	Rebuilds the triangle GAS from the supplied build inputs.
		bool rebuild(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const BuildInputTriangles> build_inputs = {})
		{
			return this->rebuild_geometry(stream, scratch, triangle_build_inputs_, build_inputs);
		}

		//!	@brief	Refits the triangle GAS from the supplied build inputs.
		bool refit(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const BuildInputTriangles> build_inputs = {})
		{
			return this->refit_geometry(stream, scratch, triangle_build_inputs_, build_inputs);
		}

	private:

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
		void build(ns::Stream & stream, ns::AllocPtr allocator, ns::ScratchArena & scratch, ns::Span<const BuildInputAabbs> build_inputs, BuildOptions build_options = {})
		{
			this->build_geometry(stream, allocator, scratch, aabb_build_inputs_, build_inputs, build_options);
		}

		//!	@brief	Rebuilds the AABB GAS from the supplied build inputs.
		bool rebuild(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const BuildInputAabbs> build_inputs = {})
		{
			return this->rebuild_geometry(stream, scratch, aabb_build_inputs_, build_inputs);
		}

		//!	@brief	Refits the AABB GAS from the supplied build inputs.
		bool refit(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const BuildInputAabbs> build_inputs = {})
		{
			return this->refit_geometry(stream, scratch, aabb_build_inputs_, build_inputs);
		}

	private:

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
		void build(ns::Stream & stream, ns::AllocPtr allocator, ns::ScratchArena & scratch, ns::Span<const BuildInputCurves> build_inputs, BuildOptions build_options = {})
		{
			this->build_geometry(stream, allocator, scratch, curve_build_inputs_, build_inputs, build_options);
		}

		//!	@brief	Rebuilds the curve GAS from the supplied build inputs.
		bool rebuild(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const BuildInputCurves> build_inputs = {})
		{
			return this->rebuild_geometry(stream, scratch, curve_build_inputs_, build_inputs);
		}

		//!	@brief	Refits the curve GAS from the supplied build inputs.
		bool refit(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const BuildInputCurves> build_inputs = {})
		{
			return this->refit_geometry(stream, scratch, curve_build_inputs_, build_inputs);
		}

	private:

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
		void build(ns::Stream & stream, ns::AllocPtr allocator, ns::ScratchArena & scratch, ns::Span<const BuildInputSpheres> build_inputs, BuildOptions build_options = {})
		{
			this->build_geometry(stream, allocator, scratch, sphere_build_inputs_, build_inputs, build_options);
		}

		//!	@brief	Rebuilds the sphere GAS from the supplied build inputs.
		bool rebuild(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const BuildInputSpheres> build_inputs = {})
		{
			return this->rebuild_geometry(stream, scratch, sphere_build_inputs_, build_inputs);
		}

		//!	@brief	Refits the sphere GAS from the supplied build inputs.
		bool refit(ns::Stream & stream, ns::ScratchArena & scratch, ns::Span<const BuildInputSpheres> build_inputs = {})
		{
			return this->refit_geometry(stream, scratch, sphere_build_inputs_, build_inputs);
		}

	private:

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

		//!	@brief	Builds the IAS from device-side instances.
		void build(ns::Stream & stream, ns::AllocPtr allocator, ns::ScratchArena & scratch, dev::Span<const OptixInstance> instances, BuildOptions build_options = {})
		{
			std::vector<OptixBuildInput> inputs{ this->make_build_input(instances) };
			AccelStruct::build(stream, allocator, scratch, inputs, build_options);
			cached_build_inputs_.swap(inputs);
		}

		//!	@brief	Rebuilds the IAS in-place, reusing the cached instance span by default.
		bool rebuild(ns::Stream & stream, ns::ScratchArena & scratch, dev::Span<const OptixInstance> instances = {})
		{
			if (instances.size() == 0)
				return AccelStruct::rebuild(stream, scratch, {});

			const auto input = this->make_build_input(instances);
			const bool submitted = AccelStruct::rebuild(stream, scratch, { input });

			if (submitted)
				cached_build_inputs_[0] = input;

			return submitted;
		}

		//!	@brief	Refits the IAS with the same instance count, reusing the cached instance span by default.
		bool refit(ns::Stream & stream, ns::ScratchArena & scratch, dev::Span<const OptixInstance> instances = {})
		{
			if (instances.size() == 0)
				return AccelStruct::refit(stream, scratch, cached_build_inputs_);

			const auto input = this->make_build_input(instances);
			const bool submitted = AccelStruct::refit(stream, scratch, { input });

			if (submitted)
				cached_build_inputs_[0] = input;

			return submitted;
		}

	private:

		//!	@brief	Helper function to convert instance build input to the generic `OptixBuildInput` format.
		OptixBuildInput make_build_input(dev::Span<const OptixInstance> instances)
		{
			OptixBuildInput input = {};
			input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
			input.instanceArray.instances = (CUdeviceptr)instances.data();
			input.instanceArray.numInstances = static_cast<unsigned int>(instances.size());
			input.instanceArray.instanceStride = sizeof(OptixInstance);
			return input;
		}
	};
}
