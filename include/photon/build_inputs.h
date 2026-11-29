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
#include <vector>
#include <optix.h>
#include <concepts>
#include <algorithm>
#include <type_traits>
#include <nucleus/span.h>
#include <nucleus/device_span.h>
#include <nucleus/vector_traits.h>

namespace PHOTON_NAMESPACE
{
	/*****************************************************************************
	*******************************    Concepts    *******************************
	*****************************************************************************/

	//!	@brief		Matches the floating-point vector layouts supported by OptiX triangle vertices.
	template<typename Type> concept VertexType = ns::float2_like<Type> || ns::float3_like<Type>;


	//!	@brief		Matches floating-point curve control-point layouts, including padded float4 points.
	template<typename Type> concept CurveVertexType = ns::float3_like<Type> || ns::float4_like<Type>;


	/**
	 *	@brief		Concept that matches raw integer types suitable for SBT index buffers.
	 *	@note		OptiX supports 8-bit, 16-bit, and 32-bit singed and unsigned integer index buffers.
	 */
	template<typename Type> concept IndexType =
		std::is_same_v<Type, char>			|| std::is_same_v<Type, short>			|| std::is_same_v<Type, int> ||
		std::is_same_v<Type, unsigned char> || std::is_same_v<Type, unsigned short> || std::is_same_v<Type, unsigned int>;


	/**
	 *	@brief		Concept that matches types suitable for triangle index buffers.
	 *	@note		OptiX supports 8-bit, 16-bit, and 32-bit signed and unsigned integer index buffers,
	 *				as well as three-component vectors of these types.
	 */
	template<typename Type> concept TriangleIndexType = IndexType<Type> ||
		ns::char3_like<Type>  || ns::short3_like<Type>  || ns::int3_like<Type> || 
		ns::uchar3_like<Type> || ns::ushort3_like<Type> || ns::uint3_like<Type>;

	/*****************************************************************************
	****************************    IndicesFormat    *****************************
	*****************************************************************************/

	//!	@brief		Enumeration for the format of triangle vertices in OptiX build inputs.
	enum class VertexFormat : unsigned int
	{
		Float2 = OPTIX_VERTEX_FORMAT_FLOAT2,
		Float3 = OPTIX_VERTEX_FORMAT_FLOAT3,
	};


	//!	
	template<VertexType Type> struct VertexFormatOf;
	template<ns::float2_like Type> struct VertexFormatOf<Type> { static constexpr VertexFormat value = VertexFormat::Float2; };
	template<ns::float3_like Type> struct VertexFormatOf<Type> { static constexpr VertexFormat value = VertexFormat::Float3; };


	//!	@brief		Enumeration for the format of triangle indices in OptiX build inputs.
	enum class IndicesFormat : unsigned int
	{
		Uint3 = OPTIX_INDICES_FORMAT_UNSIGNED_INT3,
		Uchar3 = OPTIX_INDICES_FORMAT_UNSIGNED_BYTE3,
		Ushort3 = OPTIX_INDICES_FORMAT_UNSIGNED_SHORT3,
	};

	/*****************************************************************************
	************************    BuildInputTriangles    ***************************
	*****************************************************************************/

	/**
	 *	@brief		Owning wrapper for `OptixBuildInputTriangleArray`.
	 *	@details	OptiX descriptors contain host pointers to arrays of device addresses and
	 *				geometry flags. This wrapper owns those host arrays with `std::vector`, so
	 *				copying or moving the wrapper cannot leave the descriptor bound to another
	 *				object's storage. Typed setters infer layout metadata, while raw setters keep
	 *				explicit control for interleaved or otherwise custom buffer layouts.
	 */
	class BuildInputTriangles
	{

	public:

		/**
		 *	@brief		Set the vertex buffers for the triangle build input.
		 *	@param[in]	vertex_buffers - A span of device byte spans, one for each motion step.
		 *	@param[in]	vertex_format - The format of the triangle vertices in the buffers.
		 *	@param[in]	num_vertices - The number of vertices in the buffers.
		 *	@param[in]	vertex_stride_in_bytes - The stride between consecutive vertices in bytes. Default is 0 (tightly packed).
		 */
		BuildInputTriangles & set_vertex_buffers(ns::Span<const dev::Span<const ns::byte>> vertex_buffers, VertexFormat vertex_format, size_t num_vertices, size_t vertex_stride_in_bytes = 0)
		{
			vertex_buffers_.resize(vertex_buffers.size());
			for (size_t i = 0; i < vertex_buffers.size(); i++)
				vertex_buffers_[i] = reinterpret_cast<CUdeviceptr>(vertex_buffers[i].data());
			native_handle_.vertexStrideInBytes = static_cast<unsigned int>(vertex_stride_in_bytes);
			native_handle_.vertexFormat = static_cast<OptixVertexFormat>(vertex_format);
			native_handle_.numVertices = static_cast<unsigned int>(num_vertices);
			return *this;
		}


		/**
		 *	@brief		Set typed vertex buffers and infer format, vertex count and stride.
		 *	@param[in]	vertex_buffers - One device span per motion step.
		 *	@note		Every motion step must contain the same number of vertices.
		 *				The inferred stride is `sizeof(Type)` and the format follows the matched vector type.
		 */
		template<VertexType Type> BuildInputTriangles & set_vertex_buffers(ns::Span<const dev::Span<const Type>> vertex_buffers)
		{
			for (const auto & vertex_buffer : vertex_buffers)
				NS_ASSERT(vertex_buffers.empty() || vertex_buffer.size() == vertex_buffers.front().size());

			vertex_buffers_.resize(vertex_buffers.size());
			for (size_t i = 0; i < vertex_buffers.size(); ++i)
				vertex_buffers_[i] = reinterpret_cast<CUdeviceptr>(vertex_buffers[i].data());
			native_handle_.numVertices = vertex_buffers.empty() ? 0u : static_cast<unsigned int>(vertex_buffers.front().size());
			native_handle_.vertexFormat = static_cast<OptixVertexFormat>(VertexFormatOf<Type>::value);
			native_handle_.vertexStrideInBytes = static_cast<unsigned int>(sizeof(Type));
			return *this;
		}


		/**
		 *	@brief		Set one typed vertex buffer and infer its format, count and stride.
		 *	@param[in]	vertex_buffer - Typed device storage for a single motion step.
		 */
		template<VertexType Type> BuildInputTriangles & set_vertex_buffer(dev::Span<const Type> vertex_buffer)
		{
			return set_vertex_buffers<Type>({ vertex_buffer });
		}

	public:

		/**
		 *	@brief		Set the index buffer for the triangle build input.
		 *	@param[in]	index_format - The format of the triangle indices in the buffer.
		 *	@param[in]	index_buffer - A span of bytes representing the index buffer.
		 *	@param[in]	stride_in_bytes - The stride between consecutive index triplets in bytes. Default is 0 (tightly packed).
		 */
		BuildInputTriangles & set_index_buffer(dev::Span<const ns::byte> index_buffer, IndicesFormat index_format, unsigned int stride_in_bytes = 0)
		{
			unsigned int index_size_in_bytes = (index_format == IndicesFormat::Uchar3) ? 3 : (index_format == IndicesFormat::Ushort3) ? 6 : 12;

			NS_ASSERT(stride_in_bytes == 0 || stride_in_bytes >= index_size_in_bytes);
			native_handle_.numIndexTriplets = (stride_in_bytes == 0) ? static_cast<unsigned int>(index_buffer.size() / index_size_in_bytes) : static_cast<unsigned int>(index_buffer.size() / stride_in_bytes);
			native_handle_.indexBuffer = reinterpret_cast<CUdeviceptr>(index_buffer.data());
			native_handle_.indexFormat = static_cast<OptixIndicesFormat>(index_format);
			native_handle_.indexStrideInBytes = stride_in_bytes;
			return *this;
		}


		/**
		 *	@brief		Set the index buffer for the triangle build input using a span of raw integer types or three-component vector types.
		 *	@param[in]	indices - A span of raw integer types (8, 16, or 32-bit) or three-component vector types representing the triangle indices.
		 */
		template<TriangleIndexType Type> BuildInputTriangles & set_index_buffer(dev::Span<const Type> indices)
		{
			native_handle_.indexBuffer = reinterpret_cast<CUdeviceptr>(indices.data());

			if constexpr (IndexType<Type>)
			{
				NS_ASSERT(indices.size() % 3 == 0);
				native_handle_.numIndexTriplets = static_cast<unsigned int>(indices.size() / 3);
				native_handle_.indexStrideInBytes = static_cast<unsigned int>(3 * sizeof(Type));

				if constexpr (sizeof(Type) == 1)
					native_handle_.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_BYTE3;
				else if constexpr (sizeof(Type) == 2)
					native_handle_.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_SHORT3;
				else if constexpr (sizeof(Type) == 4)
					native_handle_.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
			}
			else
			{
				native_handle_.indexStrideInBytes = sizeof(Type);
				native_handle_.numIndexTriplets = static_cast<unsigned int>(indices.size());

				if constexpr (ns::char3_like<Type> || ns::uchar3_like<Type>)
					native_handle_.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_BYTE3;
				else if constexpr (ns::short3_like<Type> || ns::ushort3_like<Type>)
					native_handle_.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_SHORT3;
				else if constexpr (ns::int3_like<Type> || ns::uint3_like<Type>)
					native_handle_.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
			}
			return *this;
		}

	public:

		/**
		 *	@brief		Set the SBT index offsets for the triangle build input.
		 *	@param[in]	offset_buffer - A span of bytes representing the SBT index offsets.
		 *	@param[in]	size_in_bytes - The size of the offset buffer in bytes, needs to be 1, 2 or 4 (8, 16 or 32 bit).
		 *	@param[in]	stride_in_bytes - The stride between consecutive offsets in bytes. Default is 0 (tightly packed).
		 */
		BuildInputTriangles & set_sbt_index_offsets(dev::Span<const ns::byte> offset_buffer, unsigned int size_in_bytes, unsigned int stride_in_bytes = 0)
		{
			NS_ASSERT(stride_in_bytes == 0 || stride_in_bytes >= size_in_bytes);
			NS_ASSERT(size_in_bytes == 1 || size_in_bytes == 2 || size_in_bytes == 4);
			native_handle_.sbtIndexOffsetBuffer = reinterpret_cast<CUdeviceptr>(offset_buffer.data());
			native_handle_.sbtIndexOffsetStrideInBytes = stride_in_bytes;
			native_handle_.sbtIndexOffsetSizeInBytes = size_in_bytes;
			return *this;
		}


		/**
		 *	@brief		Set typed SBT index offsets and infer element size and stride.
		 *	@param[in]	offsets - A span of raw integer types representing the SBT index offsets.
		 *	@note		This function deliberately does not change `numSbtRecords`; geometry flags
		 *				and the SBT record count are configured together by `setGeometryFlags()`.
		 */
		template<IndexType Type> BuildInputTriangles & set_sbt_index_offsets(dev::Span<const Type> offsets)
		{
			native_handle_.sbtIndexOffsetBuffer = reinterpret_cast<CUdeviceptr>(offsets.data());
			native_handle_.sbtIndexOffsetStrideInBytes = sizeof(Type);
			native_handle_.sbtIndexOffsetSizeInBytes = sizeof(Type);
			return *this;
		}

	public:

		/**
		 *	@brief		Set per-SBT geometry flags and synchronize `numSbtRecords`.
		 *	@param[in]	flags - One geometry flag for every SBT record.
		 */
		BuildInputTriangles & set_geometry_flags(ns::Span<const OptixGeometryFlags> flags)
		{
			NS_ASSERT(!flags.empty());
			geom_flags_.resize(flags.size());
			std::transform(flags.begin(), flags.end(), geom_flags_.begin(), [](OptixGeometryFlags flag) { return static_cast<unsigned int>(flag); });
			native_handle_.numSbtRecords = static_cast<unsigned int>(flags.size());
			return *this;
		}


		/**
		 *	@brief		Set the SBT record count and replicate one geometry flag for every record.
		 *	@param[in]	flag - Geometry behavior assigned to every record.
		 *	@param[in]	num_sbt_records - Number of SBT records available to this build input.
		 */
		BuildInputTriangles & set_geometry_flags(OptixGeometryFlags flag, unsigned int num_sbt_records = 1)
		{
			NS_ASSERT(num_sbt_records > 0);
			geom_flags_.assign(num_sbt_records, static_cast<unsigned int>(flag));
			native_handle_.numSbtRecords = num_sbt_records;
			return *this;
		}

	public:

		/**
		 *	@brief		Set the primitive index offset for the triangle build input.
		 *	@param[in]	index_offset - Primitive index bias, applied in `optixGetPrimitiveIndex()`.
		 *	@warning	Sum of `primitiveIndexOffset` and number of triangles must not overflow 32bits.
		 */
		BuildInputTriangles & set_primitive_index_offset(unsigned int index_offset)
		{
			native_handle_.primitiveIndexOffset = index_offset;
			return *this;
		}

	public:

		/**
		 *	@brief		Create a native OptiX descriptor bound to this object's host storage.
		 *	@note		The returned descriptor is a lightweight copy. Its host pointers remain
		 *				valid only while this wrapper remains alive and is not modified.
		 */
		[[nodiscard]] OptixBuildInputTriangleArray native() const noexcept
		{
			native_handle_.vertexBuffers = vertex_buffers_.empty() ? nullptr : vertex_buffers_.data();
			native_handle_.flags = geom_flags_.empty() ? nullptr : geom_flags_.data();
			return native_handle_;
		}

	private:

		std::vector<CUdeviceptr>					vertex_buffers_;
		std::vector<unsigned int>					geom_flags_{ OPTIX_GEOMETRY_FLAG_NONE };
		mutable OptixBuildInputTriangleArray		native_handle_{ .numSbtRecords = 1 };
	};

	/*****************************************************************************
	***************************    BuildInputCurves    ***************************
	*****************************************************************************/

#if OPTIX_VERSION >= 70100
	/**
	 *	@brief		Owning wrapper for `OptixBuildInputCurveArray`.
	 *	@details	The host-side arrays of vertex and width device addresses are copied into
	 *				this object. Typed setters derive element strides and counts, while raw
	 *				setters preserve explicit control over custom layouts.
	 */
	class BuildInputCurves
	{

	public:

		/**
		 *	@brief		Set raw curve vertex buffers with explicit count and stride metadata.
		 *	@param[in]	vertex_buffers - One untyped device span for each motion step. Only the
		 *				device address is retained; the host-side address array is owned by this wrapper.
		 *	@param[in]	num_vertices - Number of curve control points in every motion-step buffer.
		 *	@param[in]	vertex_stride_in_bytes - Explicit byte stride, or zero for tightly packed data.
		 */
		BuildInputCurves & set_vertex_buffers(ns::Span<const dev::Span<const ns::byte>> vertex_buffers, size_t num_vertices, size_t vertex_stride_in_bytes = 0)
		{
			vertex_buffers_.resize(vertex_buffers.size());
			for (size_t i = 0; i < vertex_buffers.size(); ++i)
				vertex_buffers_[i] = reinterpret_cast<CUdeviceptr>(vertex_buffers[i].data());
			native_handle_.vertexStrideInBytes = static_cast<unsigned int>(vertex_stride_in_bytes);
			native_handle_.numVertices = static_cast<unsigned int>(num_vertices);
			return *this;
		}


		/**
		 *	@brief		Set typed curve vertices and infer the element stride and count.
		 *	@param[in]	vertex_buffers - One typed device span per motion step.
		 *	@note		Every motion step must contain the same number of control points.
		 */
		template<CurveVertexType Type> BuildInputCurves & set_vertex_buffers(ns::Span<const dev::Span<const Type>> vertex_buffers)
		{
			for (const auto & vertex_buffer : vertex_buffers)
				NS_ASSERT(vertex_buffers.empty() || vertex_buffer.size() == vertex_buffers.front().size());

			vertex_buffers_.resize(vertex_buffers.size());
			for (size_t i = 0; i < vertex_buffers.size(); ++i)
				vertex_buffers_[i] = reinterpret_cast<CUdeviceptr>(vertex_buffers[i].data());
			native_handle_.numVertices = vertex_buffers.empty() ? 0u : static_cast<unsigned int>(vertex_buffers.front().size());
			native_handle_.vertexStrideInBytes = static_cast<unsigned int>(sizeof(Type));
			return *this;
		}


		/**
		 *	@brief		Set one typed curve vertex buffer and infer its count and stride.
		 *	@param[in]	vertex_buffer - Typed control-point storage for a single motion step.
		 */
		template<CurveVertexType Type> BuildInputCurves & set_vertex_buffers(dev::Span<const Type> vertex_buffer)
		{
			vertex_buffers_.assign(1, reinterpret_cast<CUdeviceptr>(vertex_buffer.data()));
			native_handle_.vertexStrideInBytes = static_cast<unsigned int>(sizeof(Type));
			native_handle_.numVertices = static_cast<unsigned int>(vertex_buffer.size());
			return *this;
		}

	public:

		/**
		 *	@brief		Set raw curve width buffers with an explicit element stride.
		 *	@param[in]	width_buffers - One untyped device span for each motion step. Only the
		 *				device address is retained; the host-side address array is owned by this wrapper.
		 *	@param[in]	width_stride_in_bytes - The stride between consecutive curve widths in bytes. Default is 0 (tightly packed).
		 */
		BuildInputCurves & set_width_buffers(ns::Span<const dev::Span<const ns::byte>> width_buffers, size_t width_stride_in_bytes = 0)
		{
			width_buffers_.resize(width_buffers.size());
			for (size_t i = 0; i < width_buffers.size(); ++i)
				width_buffers_[i] = reinterpret_cast<CUdeviceptr>(width_buffers[i].data());
			native_handle_.widthStrideInBytes = static_cast<unsigned int>(width_stride_in_bytes);
			return *this;
		}


		/**
		 *	@brief		Set typed curve widths and infer the width stride.
		 *	@param[in]	width_buffers - One floating-point device span per motion step.
		 */
		BuildInputCurves & set_width_buffers(ns::Span<const dev::Span<const float>> width_buffers)
		{
			width_buffers_.resize(width_buffers.size());
			for (size_t i = 0; i < width_buffers.size(); ++i)
				width_buffers_[i] = reinterpret_cast<CUdeviceptr>(width_buffers[i].data());
			native_handle_.widthStrideInBytes = static_cast<unsigned int>(sizeof(float));
			return *this;
		}


		/**
		 *	@brief		Set one typed curve width buffer and infer its element stride.
		 *	@param[in]	width_buffer - Floating-point width storage for a single motion step.
		 */
		BuildInputCurves & set_width_buffer(dev::Span<const float> width_buffer)
		{
			return set_width_buffers({ width_buffer });
		}

	public:

		/**
		 *	@brief		Set the index buffer for the curve build input.
		 *	@param[in]	index_buffer - A span of bytes representing the curve segment indices.
		 *	@param[in]	stride_in_bytes - The stride between consecutive indices in bytes. Default is 0 (tightly packed).
		 */
		BuildInputCurves & set_index_buffer(dev::Span<const ns::byte> index_buffer, unsigned int stride_in_bytes = 0)
		{
			native_handle_.numPrimitives = (stride_in_bytes == 0) ? static_cast<unsigned int>(index_buffer.size() / sizeof(unsigned int)) : static_cast<unsigned int>(index_buffer.size() / stride_in_bytes);
			native_handle_.indexBuffer = reinterpret_cast<CUdeviceptr>(index_buffer.data());
			native_handle_.indexStrideInBytes = stride_in_bytes;
			return *this;
		}


		/**
		 *	@brief		Set the index buffer for the curve build input.
		 *	@param[in]	indices - A span of unsigned integers representing the curve segment indices.
		 */
		template<IndexType Type> BuildInputCurves & set_index_buffer(dev::Span<const Type> indices)
		{
			native_handle_.numPrimitives = static_cast<unsigned int>(indices.size());
			native_handle_.indexBuffer = reinterpret_cast<CUdeviceptr>(indices.data());
			native_handle_.indexStrideInBytes = sizeof(Type);
			return *this;
		}

	public:

		/**
		 *	@brief		Set the primitive type for the curve build input.
		 *	@param[in]	type - The degree and basis of the curve primitives.
		 */
		BuildInputCurves & set_curve_type(OptixPrimitiveType type)
		{
			native_handle_.curveType = type;
			return *this;
		}


		/**
		 *	@brief		Set the geometry flags for the curve build input.
		 *	@param[in]	flags - A combination of `OptixGeometryFlags` describing the primitive behavior.
		 */
		BuildInputCurves & set_geometry_flags(unsigned int flags)
		{
			native_handle_.flag = flags;
			return *this;
		}


		/**
		 *	@brief		Set the end cap flags for the curve build input.
		 *	@param[in]	flags - A combination of `OptixCurveEndcapFlags` describing the curve end caps.
		 */
		BuildInputCurves & set_endcap_flags(unsigned int flags)
		{
			native_handle_.endcapFlags = flags;
			return *this;
		}


		/**
		 *	@brief		Set the primitive index offset for the curve build input.
		 *	@param[in]	index_offset - Primitive index bias, applied in `optixGetPrimitiveIndex()`.
		 *	@warning	Sum of `primitiveIndexOffset` and number of curve segments must not overflow 32bits.
		 */
		BuildInputCurves & set_primitive_index_offset(unsigned int index_offset)
		{
			native_handle_.primitiveIndexOffset = index_offset;
			return *this;
		}

	public:

		/**
		 *	@brief		Create a native curve descriptor bound to this wrapper's host arrays.
		 *	@note		The returned descriptor is a lightweight copy. Its host pointers remain
		 *				valid only while this wrapper remains alive and is not modified.
		 */
		[[nodiscard]] OptixBuildInputCurveArray native() const noexcept
		{
			NS_ASSERT(native_handle_.curveType != OPTIX_PRIMITIVE_TYPE_CUSTOM && "Curve primitive type must be specified.");
			native_handle_.vertexBuffers = vertex_buffers_.empty() ? nullptr : vertex_buffers_.data();
			native_handle_.widthBuffers = width_buffers_.empty() ? nullptr : width_buffers_.data();
			return native_handle_;
		}

	private:

		std::vector<CUdeviceptr>				vertex_buffers_;
		std::vector<CUdeviceptr>				width_buffers_;
		mutable OptixBuildInputCurveArray		native_handle_{};
	};
#endif

	/*****************************************************************************
	**************************    BuildInputSpheres    ***************************
	*****************************************************************************/

	/**
	 *	@brief		Owning wrapper for `OptixBuildInputSphereArray`.
	 *	@details	The wrapper owns the host arrays referenced by the native descriptor and
	 *				rebinds them after copy or move operations. Typed setters infer sphere-center
	 *				and radius strides; raw setters support custom memory layouts.
	 */
	class BuildInputSpheres
	{

	public:

		/**
		 *	@brief		Set raw sphere-center buffers with explicit count and stride metadata.
		 *	@param[in]	vertex_buffers - One untyped device span for each motion step. Only the
		 *				device address is retained; the host-side address array is owned by this wrapper.
		 *	@param[in]	num_vertices - The number of sphere centers in each buffer.
		 *	@param[in]	vertex_stride_in_bytes - The stride between consecutive sphere centers in bytes. Default is 0 (tightly packed).
		 */
		BuildInputSpheres & set_vertex_buffers(ns::Span<const dev::Span<const ns::byte>> vertex_buffers, size_t num_vertices, size_t vertex_stride_in_bytes = 0)
		{
			vertex_buffers_.resize(vertex_buffers.size());
			for (size_t i = 0; i < vertex_buffers.size(); ++i)
				vertex_buffers_[i] = reinterpret_cast<CUdeviceptr>(vertex_buffers[i].data());
			native_handle_.vertexStrideInBytes = static_cast<unsigned int>(vertex_stride_in_bytes);
			native_handle_.numVertices = static_cast<unsigned int>(num_vertices);
			return *this;
		}


		/**
		 *	@brief		Set typed sphere centers and infer vertex count and stride.
		 *	@param[in]	vertex_buffers - One float3-like device span per motion step.
		 *	@note		Every motion step must contain the same number of sphere centers.
		 */
		template<ns::float3_like Type> BuildInputSpheres & set_vertex_buffers(ns::Span<const dev::Span<const Type>> vertex_buffers)
		{
			for (const auto & vertex_buffer : vertex_buffers)
				NS_ASSERT(vertex_buffers.empty() || vertex_buffer.size() == vertex_buffers.front().size());

			vertex_buffers_.resize(vertex_buffers.size());
			for (size_t i = 0; i < vertex_buffers.size(); ++i)
				vertex_buffers_[i] = reinterpret_cast<CUdeviceptr>(vertex_buffers[i].data());
			native_handle_.numVertices = vertex_buffers.empty() ? 0u : static_cast<unsigned int>(vertex_buffers.front().size());
			native_handle_.vertexStrideInBytes = static_cast<unsigned int>(sizeof(Type));
			return *this;
		}


		/**
		 *	@brief		Set one typed sphere-center buffer and infer its count and stride.
		 *	@param[in]	vertex_buffer - Float3-like center storage for a single motion step.
		 */
		template<ns::float3_like Type> BuildInputSpheres & set_vertex_buffer(dev::Span<const Type> vertex_buffer)
		{
			return set_vertex_buffers<Type>({ vertex_buffer });
		}

	public:

		/**
		 *	@brief		Set raw sphere-radius buffers with an explicit element stride.
		 *	@param[in]	radius_buffers - One untyped device span for each motion step. Only the
		 *				device address is retained; the host-side address array is owned by this wrapper.
		 *	@param[in]	single_radius - Whether each radius buffer contains a single radius shared by all spheres.
		 *	@param[in]	radius_stride_in_bytes - The stride between consecutive radii in bytes. Default is 0 (tightly packed).
		 */
		BuildInputSpheres & set_radius_buffers(ns::Span<const dev::Span<const ns::byte>> radius_buffers, bool single_radius = false, size_t radius_stride_in_bytes = 0)
		{
			radius_buffers_.resize(radius_buffers.size());
			for (size_t i = 0; i < radius_buffers.size(); ++i)
				radius_buffers_[i] = reinterpret_cast<CUdeviceptr>(radius_buffers[i].data());
			native_handle_.radiusStrideInBytes = static_cast<unsigned int>(radius_stride_in_bytes);
			native_handle_.singleRadius = static_cast<int>(single_radius);
			return *this;
		}


		/**
		 *	@brief		Set typed sphere radii and infer the radius stride.
		 *	@param[in]	radius_buffers - One floating-point device span per motion step.
		 *	@param[in]	single_radius - Whether each motion step stores one shared radius.
		 */
		BuildInputSpheres & set_radius_buffers(ns::Span<const dev::Span<const float>> radius_buffers, bool single_radius = false)
		{
			radius_buffers_.resize(radius_buffers.size());
			for (size_t i = 0; i < radius_buffers.size(); ++i)
				radius_buffers_[i] = reinterpret_cast<CUdeviceptr>(radius_buffers[i].data());
			native_handle_.radiusStrideInBytes = static_cast<unsigned int>(sizeof(float));
			native_handle_.singleRadius = static_cast<int>(single_radius);
			return *this;
		}


		/**
		 *	@brief		Set one typed sphere-radius buffer and infer its element stride.
		 *	@param[in]	radius_buffer - Floating-point radius storage for a single motion step.
		 *	@param[in]	single_radius - Whether the span stores one radius shared by all spheres.
		 */
		BuildInputSpheres & set_radius_buffer(dev::Span<const float> radius_buffer, bool single_radius = false)
		{
			return set_radius_buffers({ radius_buffer }, single_radius);
		}

	public:

		/**
		 *	@brief		Set the SBT index offsets for the sphere build input.
		 *	@param[in]	offset_buffer - A span of bytes representing the SBT index offsets.
		 *	@param[in]	size_in_bytes - The size of the offset buffer in bytes, needs to be 1, 2 or 4 (8, 16 or 32 bit).
		 *	@param[in]	stride_in_bytes - The stride between consecutive offsets in bytes. Default is 0 (tightly packed).
		 */
		BuildInputSpheres & set_sbt_index_offsets(dev::Span<const ns::byte> offset_buffer, unsigned int size_in_bytes, unsigned int stride_in_bytes = 0)
		{
			NS_ASSERT(stride_in_bytes == 0 || stride_in_bytes >= size_in_bytes);
			NS_ASSERT(size_in_bytes == 1 || size_in_bytes == 2 || size_in_bytes == 4);
			native_handle_.sbtIndexOffsetBuffer = reinterpret_cast<CUdeviceptr>(offset_buffer.data());
			native_handle_.sbtIndexOffsetStrideInBytes = stride_in_bytes;
			native_handle_.sbtIndexOffsetSizeInBytes = size_in_bytes;
			return *this;
		}


		/**
		 *	@brief		Set typed SBT index offsets and infer element size and stride.
		 *	@param[in]	offsets - A span of raw integer types representing the SBT index offsets.
		 *	@note		This function deliberately does not change `numSbtRecords`; geometry flags
		 *				and the SBT record count are configured together by `setGeometryFlags()`.
		 */
		template<IndexType Type> BuildInputSpheres & set_sbt_index_offsets(dev::Span<const Type> offsets)
		{
			native_handle_.sbtIndexOffsetBuffer = reinterpret_cast<CUdeviceptr>(offsets.data());
			native_handle_.sbtIndexOffsetStrideInBytes = sizeof(Type);
			native_handle_.sbtIndexOffsetSizeInBytes = sizeof(Type);
			return *this;
		}

	public:

		/**
		 *	@brief		Set per-SBT geometry flags and the corresponding record count.
		 *	@param[in]	flags - Non-empty list containing exactly one flag per SBT record.
		 */
		BuildInputSpheres & set_geometry_flags(ns::Span<const OptixGeometryFlags> flags)
		{
			NS_ASSERT(!flags.empty());
			geom_flags_.resize(flags.size());
			std::transform(flags.begin(), flags.end(), geom_flags_.begin(), [](OptixGeometryFlags flag) { return static_cast<unsigned int>(flag); });
			native_handle_.numSbtRecords = static_cast<unsigned int>(flags.size());
			return *this;
		}


		/**
		 *	@brief		Set the SBT record count and replicate one geometry flag for every record.
		 *	@param[in]	num_sbt_records - Number of SBT records available to this build input.
		 *	@param[in]	flag - Geometry behavior assigned to every record.
		 */
		BuildInputSpheres & set_geometry_flags(OptixGeometryFlags flag, unsigned int num_sbt_records = 1)
		{
			NS_ASSERT(num_sbt_records > 0);
			geom_flags_.assign(num_sbt_records, static_cast<unsigned int>(flag));
			native_handle_.numSbtRecords = num_sbt_records;
			return *this;
		}

	public:

		/**
		 *	@brief		Set the primitive index offset for the sphere build input.
		 *	@param[in]	index_offset - Primitive index bias, applied in `optixGetPrimitiveIndex()`.
		 *	@warning	Sum of `primitiveIndexOffset` and number of spheres must not overflow 32bits.
		 */
		BuildInputSpheres & set_primitive_index_offset(unsigned int index_offset)
		{
			native_handle_.primitiveIndexOffset = index_offset;
			return *this;
		}

public:

		/**
		 *	@brief		Create a native sphere descriptor bound to this wrapper's host arrays.
		 *	@note		The returned descriptor is a lightweight copy. Its host pointers remain
		 *				valid only while this wrapper remains alive and is not modified.
		 */
		[[nodiscard]] OptixBuildInputSphereArray native() const noexcept
		{
			native_handle_.vertexBuffers = vertex_buffers_.empty() ? nullptr : vertex_buffers_.data();
			native_handle_.radiusBuffers = radius_buffers_.empty() ? nullptr : radius_buffers_.data();
			native_handle_.flags = geom_flags_.empty() ? nullptr : geom_flags_.data();
			return native_handle_;
		}

	private:

		std::vector<CUdeviceptr>				vertex_buffers_;
		std::vector<CUdeviceptr>				radius_buffers_;
		std::vector<unsigned int>				geom_flags_{ OPTIX_GEOMETRY_FLAG_NONE };
		mutable OptixBuildInputSphereArray		native_handle_{ .numSbtRecords = 1 };
	};

	/*****************************************************************************
	***************************    BuildInputAabbs    ****************************
	*****************************************************************************/

	/**
	 *	@brief		Owning wrapper for `OptixBuildInputCustomPrimitiveArray`.
	 *	@details	The AABB device-address array and geometry-flag array are owned by this
	 *				object. Typed setters infer primitive count and stride; raw setters remain
	 *				available for padded or interleaved AABB layouts.
	 */
	class BuildInputAabbs
	{

	public:

		/**
		 *	@brief		Set raw AABB buffers with explicit primitive count and stride metadata.
		 *	@param[in]	aabb_buffers - One untyped device span for each motion step. Only the
		 *				device address is retained; the host-side address array is owned by this wrapper.
		 *	@param[in]	num_primitives - The number of AABBs in each buffer.
		 *	@param[in]	stride_in_bytes - The stride between consecutive AABBs in bytes. Default is 0 (tightly packed).
		 */
		BuildInputAabbs & set_aabb_buffers(ns::Span<const dev::Span<const ns::byte>> aabb_buffers, size_t num_primitives, size_t stride_in_bytes = 0)
		{
			aabb_buffers_.resize(aabb_buffers.size());
			for (size_t i = 0; i < aabb_buffers.size(); ++i)
				aabb_buffers_[i] = reinterpret_cast<CUdeviceptr>(aabb_buffers[i].data());
			native_handle_.numPrimitives = static_cast<unsigned int>(num_primitives);
			native_handle_.strideInBytes = static_cast<unsigned int>(stride_in_bytes);
			return *this;
		}


		/**
		 *	@brief		Set typed AABB buffers and infer primitive count and stride.
		 *	@param[in]	aabb_buffers - One typed AABB device span per motion step.
		 *	@note		Every motion step must contain the same number of primitives.
		 */
		template<typename Type> requires (std::same_as<std::remove_cv_t<Type>, Aabb> || std::same_as<std::remove_cv_t<Type>, OptixAabb>)
		BuildInputAabbs & set_aabb_buffers(ns::Span<const dev::Span<const Type>> aabb_buffers)
		{
			for (const auto & aabbBuffer : aabb_buffers)
				NS_ASSERT(aabb_buffers.empty() || aabbBuffer.size() == aabb_buffers.front().size());

			aabb_buffers_.resize(aabb_buffers.size());
			for (size_t i = 0; i < aabb_buffers.size(); ++i)
				aabb_buffers_[i] = reinterpret_cast<CUdeviceptr>(aabb_buffers[i].data());
			native_handle_.numPrimitives = aabb_buffers.empty() ? 0u : static_cast<unsigned int>(aabb_buffers.front().size());
			native_handle_.strideInBytes = static_cast<unsigned int>(sizeof(Type));
			return *this;
		}


		/**
		 *	@brief		Set one typed AABB buffer and infer its primitive count and stride.
		 *	@param[in]	aabb_buffer - Typed AABB storage for a single motion step.
		 */
		template<typename Type> requires (std::same_as<std::remove_cv_t<Type>, Aabb> || std::same_as<std::remove_cv_t<Type>, OptixAabb>)
		BuildInputAabbs & set_aabb_buffer(dev::Span<const Type> aabb_buffer)
		{
			return set_aabb_buffers<Type>({ aabb_buffer });
		}

	public:

		/**
		 *	@brief		Set the SBT index offsets for the custom primitive build input.
		 *	@param[in]	offset_buffer - A span of bytes representing the SBT index offsets.
		 *	@param[in]	size_in_bytes - The size of the offset buffer in bytes, needs to be 1, 2 or 4 (8, 16 or 32 bit).
		 *	@param[in]	stride_in_bytes - The stride between consecutive offsets in bytes. Default is 0 (tightly packed).
		 */
		BuildInputAabbs & set_sbt_index_offsets(dev::Span<const ns::byte> offset_buffer, unsigned int size_in_bytes, unsigned int stride_in_bytes = 0)
		{
			NS_ASSERT(size_in_bytes == 1 || size_in_bytes == 2 || size_in_bytes == 4);
			NS_ASSERT(stride_in_bytes == 0 || stride_in_bytes >= size_in_bytes);
			native_handle_.sbtIndexOffsetBuffer = reinterpret_cast<CUdeviceptr>(offset_buffer.data());
			native_handle_.sbtIndexOffsetStrideInBytes = stride_in_bytes;
			native_handle_.sbtIndexOffsetSizeInBytes = size_in_bytes;
			return *this;
		}


		/**
		 *	@brief		Set typed SBT index offsets and infer element size and stride.
		 *	@param[in]	offsets - A span of raw integer types representing the SBT index offsets.
		 *	@note		This function deliberately does not change `numSbtRecords`; geometry flags
		 *				and the SBT record count are configured together by `setGeometryFlags()`.
		 */
		template<IndexType Type> BuildInputAabbs & set_sbt_index_offsets(dev::Span<const Type> offsets)
		{
			native_handle_.sbtIndexOffsetBuffer = reinterpret_cast<CUdeviceptr>(offsets.data());
			native_handle_.sbtIndexOffsetStrideInBytes = sizeof(Type);
			native_handle_.sbtIndexOffsetSizeInBytes = sizeof(Type);
			return *this;
		}

	public:

		/**
		 *	@brief		Set per-SBT geometry flags and the corresponding record count.
		 *	@param[in]	flags - Non-empty list containing exactly one flag per SBT record.
		 */
		BuildInputAabbs & set_geometry_flags(ns::Span<const OptixGeometryFlags> flags)
		{
			NS_ASSERT(!flags.empty());
			geom_flags_.resize(flags.size());
			std::transform(flags.begin(), flags.end(), geom_flags_.begin(), [](OptixGeometryFlags flag) { return static_cast<unsigned int>(flag); });
			native_handle_.numSbtRecords = static_cast<unsigned int>(flags.size());
			return *this;
		}


		/**
		 *	@brief		Set the SBT record count and replicate one geometry flag for every record.
		 *	@param[in]	num_sbt_records - Number of SBT records available to this build input.
		 *	@param[in]	flag - Geometry behavior assigned to every record.
		 */
		BuildInputAabbs & set_geometry_flags(OptixGeometryFlags flag, unsigned int num_sbt_records = 1)
		{
			NS_ASSERT(num_sbt_records > 0);
			geom_flags_.assign(num_sbt_records, static_cast<unsigned int>(flag));
			native_handle_.numSbtRecords = num_sbt_records;
			return *this;
		}

	public:

		/**
		 *	@brief		Set the primitive index offset for the custom primitive build input.
		 *	@param[in]	index_offset - Primitive index bias, applied in `optixGetPrimitiveIndex()`.
		 *	@warning	Sum of `primitiveIndexOffset` and number of AABBs must not overflow 32bits.
		 */
		BuildInputAabbs & set_primitive_index_offset(unsigned int index_offset)
		{
			native_handle_.primitiveIndexOffset = index_offset;
			return *this;
		}

	public:

		/**
		 *	@brief		Create a native custom-primitive descriptor bound to this wrapper's host arrays.
		 *	@note		The returned descriptor is a lightweight copy. Its host pointers remain
		 *				valid only while this wrapper remains alive and is not modified.
		 */
		[[nodiscard]] OptixBuildInputCustomPrimitiveArray native() const noexcept
		{
			native_handle_.aabbBuffers = aabb_buffers_.empty() ? nullptr : aabb_buffers_.data();
			native_handle_.flags = geom_flags_.empty() ? nullptr : geom_flags_.data();
			return native_handle_;
		}

	private:

		std::vector<CUdeviceptr>						aabb_buffers_;
		std::vector<unsigned int>						geom_flags_{ OPTIX_GEOMETRY_FLAG_NONE };
		mutable OptixBuildInputCustomPrimitiveArray		native_handle_{ .numSbtRecords = 1 };
	};
}
