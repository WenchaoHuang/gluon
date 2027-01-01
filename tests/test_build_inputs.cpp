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

#include <cassert>
#include <cstdint>
#include <gluon/build_inputs.h>

/*********************************************************************************
****************************    test_build_inputs    *****************************
*********************************************************************************/

static void test_geometry_flags(auto & input, unsigned int mask)
{
	// The input owns one mask per record, even when the source is temporary.
	unsigned int flags[] = { OPTIX_GEOMETRY_FLAG_NONE, mask };
	input.set_geometry_flags(flags);
	flags[1] = OPTIX_GEOMETRY_FLAG_NONE;
	auto native = input.native();
	assert(native.numSbtRecords == 2);
	assert(native.flags[0] == OPTIX_GEOMETRY_FLAG_NONE);
	assert(native.flags[1] == mask);

	input.set_geometry_flags({ mask, OPTIX_GEOMETRY_FLAG_NONE, OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL });
	native = input.native();
	assert(native.numSbtRecords == 3);
	assert(native.flags[0] == mask);
	assert(native.flags[1] == OPTIX_GEOMETRY_FLAG_NONE);
	assert(native.flags[2] == OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL);

	input.set_geometry_flags(mask);
	native = input.native();
	assert(native.numSbtRecords == 1);
	assert(native.flags[0] == mask);
}


void test_build_inputs()
{
	const auto radius_address = reinterpret_cast<const float*>(std::uintptr_t{ 0x2000 });
	const auto aabb_address = reinterpret_cast<const gluon::Aabb*>(std::uintptr_t{ 0x5000 });
	const auto vertex_address = reinterpret_cast<const ns::float3*>(std::uintptr_t{ 0x1000 });
	const auto index_address = reinterpret_cast<const unsigned int*>(std::uintptr_t{ 0x3000 });
	const auto offset_address = reinterpret_cast<const unsigned short*>(std::uintptr_t{ 0x4000 });

	const dev::Span<const ns::float3> vertices(vertex_address, 12);
	const dev::Span<const float> radii(radius_address, 12);
	const dev::Span<const unsigned int> indices(index_address, 18);
	const dev::Span<const unsigned short> offsets(offset_address, 6);
	const dev::Span<const gluon::Aabb> aabbs(aabb_address, 7);
	const dev::Span<const ns::byte> raw_radii[] = { ns::as_bytes(radii) };
	const dev::Span<const ns::byte> raw_aabbs[] = { ns::as_bytes(aabbs) };
	const dev::Span<const ns::byte> raw_vertices[] = { ns::as_bytes(vertices) };

	// Typed triangle inputs infer all format, count and stride metadata.
	constexpr unsigned int triangle_flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT | OPTIX_GEOMETRY_FLAG_DISABLE_TRIANGLE_FACE_CULLING;
	gluon::BuildInputTriangles triangles;
	triangles.set_index_buffer(indices);
	triangles.set_vertex_buffer(vertices);
	triangles.set_sbt_index_offsets(offsets);
	triangles.set_primitive_index_offset(11);
	triangles.set_geometry_flags(triangle_flags, 3);
	auto triangle_native = triangles.native();
	assert(triangle_native.vertexBuffers != nullptr);
	assert(triangle_native.vertexBuffers[0] == reinterpret_cast<CUdeviceptr>(vertex_address));
	assert(triangle_native.vertexFormat == OPTIX_VERTEX_FORMAT_FLOAT3);
	assert(triangle_native.vertexStrideInBytes == sizeof(ns::float3));
	assert(triangle_native.numVertices == vertices.size());
	assert(triangle_native.indexFormat == OPTIX_INDICES_FORMAT_UNSIGNED_INT3);
	assert(triangle_native.indexStrideInBytes == 3 * sizeof(unsigned int));
	assert(triangle_native.numIndexTriplets == indices.size() / 3);
	assert(triangle_native.numSbtRecords == 3);
	assert(triangle_native.flags[0] == triangle_flags);
	assert(triangle_native.flags[1] == triangle_flags);
	assert(triangle_native.flags[2] == triangle_flags);
	assert(triangle_native.sbtIndexOffsetSizeInBytes == sizeof(unsigned short));
	assert(triangle_native.sbtIndexOffsetStrideInBytes == sizeof(unsigned short));
	assert(triangle_native.primitiveIndexOffset == 11);

	// A copied wrapper rebinds native host pointers to its own vector storage.
	gluon::BuildInputTriangles copied_triangles = triangles;
	auto copied_triangle_native = copied_triangles.native();
	assert(copied_triangle_native.vertexBuffers != triangle_native.vertexBuffers);
	assert(copied_triangle_native.flags != triangle_native.flags);
	assert(copied_triangle_native.vertexBuffers[0] == triangle_native.vertexBuffers[0]);
	assert(copied_triangle_native.flags[0] == triangle_native.flags[0]);

	// Raw interfaces preserve explicitly supplied layout metadata.
	const dev::Span<const ns::byte> raw_indices(reinterpret_cast<const ns::byte*>(index_address), 32);
	triangles.set_index_buffer(raw_indices, gluon::IndicesFormat::Ushort3, 8);
	triangle_native = triangles.native();
	assert(triangle_native.indexFormat == OPTIX_INDICES_FORMAT_UNSIGNED_SHORT3);
	assert(triangle_native.indexStrideInBytes == 8);
	assert(triangle_native.numIndexTriplets == 4);
	triangles.set_vertex_buffers(raw_vertices, gluon::VertexFormat::Float3, 9, 16);
	triangle_native = triangles.native();
	assert(triangle_native.vertexBuffers[0] == reinterpret_cast<CUdeviceptr>(vertex_address));
	assert(triangle_native.numVertices == 9);
	assert(triangle_native.vertexStrideInBytes == 16);

	// Setting an offset buffer is independent from the SBT record count.
	triangles.set_geometry_flags(OPTIX_GEOMETRY_FLAG_NONE, 5);
	triangles.set_sbt_index_offsets(offsets);
	assert(triangles.native().numSbtRecords == 5);
	test_geometry_flags(triangles, triangle_flags);

	// Sphere inputs own both host-side device-pointer arrays and the flag array.
	gluon::BuildInputSpheres spheres;
	spheres.set_radius_buffer(radii);
	spheres.set_vertex_buffer(vertices);
	spheres.set_sbt_index_offsets(offsets);
	spheres.set_primitive_index_offset(17);
	spheres.set_geometry_flags(OPTIX_GEOMETRY_FLAG_NONE, 2);
	auto sphere_native = spheres.native();
	assert(sphere_native.vertexBuffers[0] == reinterpret_cast<CUdeviceptr>(vertex_address));
	assert(sphere_native.radiusBuffers[0] == reinterpret_cast<CUdeviceptr>(radius_address));
	assert(sphere_native.vertexStrideInBytes == sizeof(ns::float3));
	assert(sphere_native.radiusStrideInBytes == sizeof(float));
	assert(sphere_native.numVertices == vertices.size());
	assert(sphere_native.numSbtRecords == 2);
	assert(sphere_native.sbtIndexOffsetSizeInBytes == sizeof(unsigned short));
	assert(sphere_native.sbtIndexOffsetStrideInBytes == sizeof(unsigned short));
	assert(sphere_native.primitiveIndexOffset == 17);
	spheres.set_vertex_buffers(raw_vertices, 9, 16);
	spheres.set_radius_buffers(raw_radii, false, 8);
	sphere_native = spheres.native();
	assert(sphere_native.numVertices == 9);
	assert(sphere_native.vertexStrideInBytes == 16);
	assert(sphere_native.radiusStrideInBytes == 8);
	test_geometry_flags(spheres, OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT);

#if OPTIX_VERSION >= 70100
	// Curve inputs infer typed buffer strides while retaining raw index control.
	const auto curve_vertex_address = reinterpret_cast<const ns::float4*>(std::uintptr_t{ 0x6000 });
	const dev::Span<const ns::float4> curve_vertices(curve_vertex_address, 9);
	const dev::Span<const ns::byte> raw_curve_vertices[] = { ns::as_bytes(curve_vertices) };
	gluon::BuildInputCurves curves;
	curves.set_width_buffer(radii);
	curves.set_index_buffer(indices);
	curves.set_primitive_index_offset(23);
	curves.set_vertex_buffers(curve_vertices);
	curves.set_endcap_flags(OPTIX_CURVE_ENDCAP_ON);
	curves.set_geometry_flags(OPTIX_GEOMETRY_FLAG_NONE);
	curves.set_curve_type(OPTIX_PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE);
	auto curve_native = curves.native();
	assert(curve_native.vertexBuffers[0] == reinterpret_cast<CUdeviceptr>(curve_vertex_address));
	assert(curve_native.widthBuffers[0] == reinterpret_cast<CUdeviceptr>(radius_address));
	assert(curve_native.vertexStrideInBytes == sizeof(ns::float4));
	assert(curve_native.widthStrideInBytes == sizeof(float));
	assert(curve_native.indexStrideInBytes == sizeof(unsigned int));
	assert(curve_native.numVertices == curve_vertices.size());
	assert(curve_native.numPrimitives == indices.size());
	assert(curve_native.flag == OPTIX_GEOMETRY_FLAG_NONE);
	assert(curve_native.endcapFlags == OPTIX_CURVE_ENDCAP_ON);
	assert(curve_native.primitiveIndexOffset == 23);
	curves.set_vertex_buffers(raw_curve_vertices, 7, 20);
	curves.set_width_buffers(raw_radii, 8);
	curve_native = curves.native();
	assert(curve_native.numVertices == 7);
	assert(curve_native.vertexStrideInBytes == 20);
	assert(curve_native.widthStrideInBytes == 8);
#endif

	// Typed AABB inputs infer primitive count and element stride.
	gluon::BuildInputAabbs custom_primitives;
	custom_primitives.set_aabb_buffer(aabbs);
	custom_primitives.set_sbt_index_offsets(offsets);
	custom_primitives.set_primitive_index_offset(29);
	custom_primitives.set_geometry_flags(OPTIX_GEOMETRY_FLAG_NONE, 4);
	auto aabb_native = custom_primitives.native();
	assert(aabb_native.aabbBuffers[0] == reinterpret_cast<CUdeviceptr>(aabb_address));
	assert(aabb_native.numPrimitives == aabbs.size());
	assert(aabb_native.strideInBytes == sizeof(gluon::Aabb));
	assert(aabb_native.numSbtRecords == 4);
	assert(aabb_native.sbtIndexOffsetSizeInBytes == sizeof(unsigned short));
	assert(aabb_native.sbtIndexOffsetStrideInBytes == sizeof(unsigned short));
	assert(aabb_native.primitiveIndexOffset == 29);
	custom_primitives.set_aabb_buffers(raw_aabbs, 5, 32);
	aabb_native = custom_primitives.native();
	assert(aabb_native.numPrimitives == 5);
	assert(aabb_native.strideInBytes == 32);
	test_geometry_flags(custom_primitives, OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT);
}
