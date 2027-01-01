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
#include <nucleus/scratch_arena.h>

#include <gluon/instance.h>
#include <gluon/accel_struct.h>
#include <gluon/device_context.h>

#include <vector>
#include <algorithm>
#include <type_traits>

/*********************************************************************************
****************************    test_accel_struct    *****************************
*********************************************************************************/

void test_accel_struct()
{
	auto device = ns::Runtime::device(0);
	auto device_ctx = gluon::DeviceContext::create(device);
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();
	ns::ScratchArena scratch(allocator);

	constexpr gluon::AccelStruct::BuildOptions defaults;
	static_assert(defaults.header_size == 0);
	static_assert(defaults.build_flags == OPTIX_BUILD_FLAG_NONE);
	static_assert(defaults.motion_options.numKeys == 0 && defaults.motion_options.flags == OPTIX_MOTION_FLAG_NONE);
	static_assert(defaults.motion_options.timeBegin == 0.0f && defaults.motion_options.timeEnd == 0.0f);
	static_assert(std::is_same_v<decltype(defaults.build_flags), unsigned int>);

	//	Accel structs can be directly constructed by passing a device context.
	auto inst_accel_struct = std::make_unique<gluon::InstAccelStruct>(device_ctx);
	auto accel_struct_aabb = std::make_unique<gluon::AccelStructAabb>(device_ctx);
	auto accel_struct_triangle = std::make_unique<gluon::AccelStructTriangle>(device_ctx);

	assert(inst_accel_struct != nullptr);
	assert(accel_struct_aabb != nullptr);
	assert(accel_struct_triangle != nullptr);
	assert(accel_struct_triangle->num_sbt_records() == 0);
	assert(accel_struct_triangle->output_capacity() == 0);
	assert(accel_struct_triangle->required_output_size() == 0);
	assert(accel_struct_triangle->build_scratch_size() == 0);
	assert(accel_struct_triangle->update_scratch_size() == 0);

	//	Keep the operations outside assert() so they also run in Release builds.
	bool submitted = accel_struct_triangle->rebuild(stream, scratch);
	assert(!submitted);
	submitted = accel_struct_triangle->refit(stream, scratch);
	assert(!submitted);
	submitted = inst_accel_struct->rebuild(stream, scratch);
	assert(!submitted);
	submitted = inst_accel_struct->refit(stream, scratch);
	assert(!submitted);

	const ns::float3 points[] = { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } };
	ns::Array<ns::float3> vertices(allocator, 3);
	ns::Array<unsigned int> offsets(allocator, 3);
	stream.copy(vertices.span(), points).memset(offsets.span(), 0);

	//	Only slot zero is used, but both inputs contribute all their declared records.
	constexpr unsigned int geometry_flags[] = { OPTIX_GEOMETRY_FLAG_NONE, OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT };
	gluon::BuildInputTriangles first, second;
	first.set_vertex_buffer(vertices.cspan()).set_sbt_index_offsets(offsets.cspan()).set_geometry_flags(geometry_flags);
	second = first;
	second.set_geometry_flags(OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT | OPTIX_GEOMETRY_FLAG_DISABLE_TRIANGLE_FACE_CULLING, 3);

	gluon::AccelStructTriangle static_triangle(device_ctx);
	static_triangle.build(stream, allocator, scratch, { first }, { .build_flags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE });
	assert(!static_triangle.allow_update());
	assert(static_triangle.update_scratch_size() == 0);

	constexpr gluon::AccelStruct::BuildOptions options = {
		.header_size = OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT + 1,
		.build_flags = OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE
	};
	submitted = accel_struct_triangle->rebuild(stream, scratch, { first, second });
	assert(!submitted);
	accel_struct_triangle->build(stream, allocator, scratch, { first, second }, options);
	assert(accel_struct_triangle->allow_update());
	assert(accel_struct_triangle->num_sbt_records() == 5);
	assert(accel_struct_triangle->header_size() == 2 * OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT);
	assert(accel_struct_triangle->required_output_size() > 0);
	assert(accel_struct_triangle->output_capacity() == accel_struct_triangle->required_output_size());
	submitted = accel_struct_triangle->rebuild(stream, scratch, { first, first });
	assert(submitted);
	assert(accel_struct_triangle->num_sbt_records() == 4);
	submitted = accel_struct_triangle->refit(stream, scratch);
	assert(submitted);
	assert(scratch.used() == accel_struct_triangle->update_scratch_size());
	assert(accel_struct_triangle->num_sbt_records() == 4);

	const std::vector<ns::uint3> faces(4096, { 0, 1, 2 });
	ns::Array<ns::uint3> indices(allocator, faces.size());
	stream.copy(indices.span(), faces);
	gluon::BuildInputTriangles indexed;
	indexed.set_vertex_buffer(vertices.cspan()).set_index_buffer(indices.cspan());

	//	An oversized input must leave the last successfully submitted inputs usable.
	const auto previous_capacity = scratch.capacity();
	const auto previous_used = scratch.used();
	const auto handle = accel_struct_triangle->handle();
	const auto required = accel_struct_triangle->required_output_size();
	try
	{
		accel_struct_triangle->rebuild(stream, scratch, { indexed });
		assert(false);
	}
	catch (OptixResult err)
	{
		if (err != OPTIX_ERROR_INVALID_OPERATION)
			throw;
	}
	assert(scratch.capacity() == previous_capacity);
	assert(scratch.used() == previous_used);
	assert(accel_struct_triangle->handle() == handle);
	assert(accel_struct_triangle->required_output_size() == required);
	assert(accel_struct_triangle->num_sbt_records() == 4);
	submitted = accel_struct_triangle->rebuild(stream, scratch);
	assert(submitted);
	submitted = accel_struct_triangle->refit(stream, scratch);
	assert(submitted);
	assert(accel_struct_triangle->num_sbt_records() == 4);

	//	A smaller rebuild changes the required sizes while retaining the output allocation.
	gluon::AccelStructTriangle large(device_ctx);
	large.build(stream, allocator, scratch, { indexed }, options);
	const size_t capacity = large.output_capacity();
	const size_t scratch_capacity = scratch.capacity();
	const size_t build_scratch = large.build_scratch_size();
	const size_t update_scratch = large.update_scratch_size();
	assert(capacity > accel_struct_triangle->required_output_size());
	assert(build_scratch > 0);
	assert(update_scratch > 0);
	assert(scratch.used() == build_scratch);
	const auto header = large.gas_header_buffer().data();
	stream.memset(large.gas_header_buffer(), 0x5a);
	submitted = large.rebuild(stream, scratch, { first, first });
	assert(submitted);
	assert(scratch.used() == large.build_scratch_size());
	assert(scratch.capacity() == scratch_capacity);
	assert(large.output_capacity() == capacity);
	assert(large.required_output_size() == accel_struct_triangle->required_output_size());
	assert(large.build_scratch_size() == accel_struct_triangle->build_scratch_size());
	assert(large.update_scratch_size() == accel_struct_triangle->update_scratch_size());
	submitted = large.refit(stream, scratch);
	assert(submitted);
	assert(scratch.used() == large.update_scratch_size());
	submitted = large.rebuild(stream, scratch);
	assert(submitted);
	assert(scratch.used() == large.build_scratch_size());
	assert(large.required_output_size() == accel_struct_triangle->required_output_size());
	assert(large.num_sbt_records() == 4);

	//	The output and cached inputs survive clearing and growing the shared arena.
	stream.sync();
	scratch.clear();
	assert(scratch.empty());
	submitted = large.refit(stream, scratch);
	assert(submitted);
	assert(scratch.used() == large.update_scratch_size());
	submitted = large.rebuild(stream, scratch, { indexed });
	assert(submitted);
	assert(scratch.used() == build_scratch);
	assert(large.output_capacity() == capacity);
	assert(large.required_output_size() == capacity);
	assert(large.build_scratch_size() == build_scratch);
	assert(large.update_scratch_size() == update_scratch);
	assert(large.gas_header_buffer().data() == header);
	unsigned char marker = 0;
	stream.copy(&marker, header, 1).sync();
	assert(marker == 0x5a);

	//	A typed header occupies the start of the aligned buffer and survives a refit.
	const unsigned int value = 0x12345678;
	large.build(stream, allocator, scratch, { first, first }, {
		.header_size = sizeof(value),
		.build_flags = options.build_flags
	});
	assert(large.header_size() == OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT);
	assert(large.gas_header<unsigned int>() == reinterpret_cast<unsigned int*>(large.gas_header_buffer().data()));
	stream.copy(large.gas_header<unsigned int>(), &value, 1);
	submitted = large.refit(stream, scratch, { first, first });
	assert(submitted);
	unsigned int readback = 0;
	stream.copy(&readback, large.gas_header<unsigned int>(), 1).sync();
	assert(readback == value);
	assert(scratch.used() == large.update_scratch_size());
	assert(large.output_capacity() == large.required_output_size());
	assert(large.required_output_size() == accel_struct_triangle->required_output_size());
	assert(large.build_scratch_size() == accel_struct_triangle->build_scratch_size());
	assert(large.update_scratch_size() == accel_struct_triangle->update_scratch_size());

	//	The default instance uses an identity transform and all eight visibility bits.
	auto instance = gluon::make_instance(large.handle());
	const float identity[] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 };
	assert(std::ranges::equal(instance.transform, identity));
	assert(instance.traversableHandle == large.handle());
	assert(instance.visibilityMask == 0xff);
	assert(instance.flags == OPTIX_INSTANCE_FLAG_NONE);
	assert(instance.instanceId == 0 && instance.sbtOffset == 0);

	//	Changing the transform preserves the binding and traversal settings.
	instance.instanceId = 17;
	instance.sbtOffset = 2;
	instance.visibilityMask = 3;
	instance.flags = OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT;
	const gluon::Mat3x4 transform = { { { 0, -2, 0, 4 }, { 1, 0, 0, 5 }, { 0, 0, 3, 6 } } };
	gluon::set_transform(instance, transform);
	const float expected[] = { 0, -2, 0, 4, 1, 0, 0, 5, 0, 0, 3, 6 };
	assert(std::ranges::equal(instance.transform, expected));
	assert(instance.traversableHandle == large.handle());
	assert(instance.visibilityMask == 3);
	assert(instance.flags == OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT);
	assert(instance.instanceId == 17 && instance.sbtOffset == 2);

	//	IAS rebuilds use the instance span's size and preserve the original capacity.
	const std::vector<OptixInstance> instances(256, instance);
	ns::Array<OptixInstance> dev_instances(allocator, instances.size());
	stream.copy(dev_instances.span(), instances);
	submitted = inst_accel_struct->rebuild(stream, scratch, dev_instances.cspan());
	assert(!submitted);
	inst_accel_struct->build(stream, allocator, scratch, dev_instances.cspan(), options);
	assert(inst_accel_struct->allow_update());
	assert(scratch.used() == inst_accel_struct->build_scratch_size());
	const size_t inst_capacity = inst_accel_struct->output_capacity();
	submitted = inst_accel_struct->rebuild(stream, scratch, dev_instances.cspan().first(0));
	assert(submitted);
	assert(inst_accel_struct->required_output_size() == inst_capacity);
	submitted = inst_accel_struct->rebuild(stream, scratch, dev_instances.cspan().first(1));
	assert(submitted);
	assert(scratch.used() == inst_accel_struct->build_scratch_size());
	const size_t single_instance_size = inst_accel_struct->required_output_size();
	assert(single_instance_size < inst_capacity);
	assert(inst_accel_struct->output_capacity() == inst_capacity);
	submitted = inst_accel_struct->refit(stream, scratch);
	assert(submitted);
	assert(scratch.used() == inst_accel_struct->update_scratch_size());

	//	A refit can switch instance buffers while keeping the same instance count.
	submitted = inst_accel_struct->refit(stream, scratch, dev_instances.cspan().last(1));
	assert(submitted);
	submitted = inst_accel_struct->rebuild(stream, scratch);
	assert(submitted);
	assert(scratch.used() == inst_accel_struct->build_scratch_size());
	assert(inst_accel_struct->required_output_size() == single_instance_size);
	submitted = inst_accel_struct->refit(stream, scratch, dev_instances.cspan().first(0));
	assert(submitted);
	assert(scratch.used() == inst_accel_struct->update_scratch_size());

	//	A built IAS without update support skips refits with either cached or supplied instances.
	gluon::InstAccelStruct static_ias(device_ctx);
	static_ias.build(stream, allocator, scratch, dev_instances.cspan().first(1));
	assert(static_ias.header_size() == 0);
	assert(!static_ias.allow_update());
	assert(static_ias.update_scratch_size() == 0);
	submitted = static_ias.refit(stream, scratch);
	assert(!submitted);
	submitted = static_ias.refit(stream, scratch, dev_instances.cspan().last(1));
	assert(!submitted);

	const OptixAabb bounds[] = { { 0, 0, 0, 1, 1, 1 } };
	ns::Array<OptixAabb> aabbs(allocator, 1);
	stream.copy(aabbs.span(), bounds);
	gluon::BuildInputAabbs custom;
	custom.set_aabb_buffer(aabbs.cspan()).set_sbt_index_offsets(offsets.cspan()).set_geometry_flags(geometry_flags);
	accel_struct_aabb->build(stream, allocator, scratch, { custom });
	assert(!accel_struct_aabb->allow_update());
	assert(accel_struct_aabb->gas_header<unsigned int>() == nullptr);
	assert(scratch.used() == accel_struct_aabb->build_scratch_size());
	assert(accel_struct_aabb->num_sbt_records() == 2);
	assert(accel_struct_aabb->update_scratch_size() == 0);

	//	A skipped refit must leave the cached descriptors bound to the original geometry flags.
	custom.set_geometry_flags(OPTIX_GEOMETRY_FLAG_NONE);
	const size_t used = scratch.used();
	submitted = accel_struct_aabb->refit(stream, scratch, { custom });
	assert(!submitted);
	assert(scratch.used() == used);
	submitted = accel_struct_aabb->rebuild(stream, scratch);
	assert(submitted);
	assert(accel_struct_aabb->num_sbt_records() == 2);
	assert(accel_struct_aabb->update_scratch_size() == 0);

	//	Ignoring the unsupported compaction flag must preserve update support.
	auto aabb_options = options;
	aabb_options.build_flags |= OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
	gluon::AccelStructAabb updatable_aabb(device_ctx);
	updatable_aabb.build(stream, allocator, scratch, { custom }, aabb_options);
	assert(updatable_aabb.allow_update());
	submitted = updatable_aabb.refit(stream, scratch);
	assert(submitted);
	assert(scratch.used() == updatable_aabb.update_scratch_size());

#if OPTIX_VERSION >= 70100
	auto accel_struct_curve = std::make_unique<gluon::AccelStructCurve>(device_ctx);
	assert(accel_struct_curve != nullptr);
	const float sizes[] = { 0.1f, 0.1f, 0.1f };
	ns::Array<float> radii(allocator, 3);
	stream.copy(radii.span(), sizes);
	gluon::BuildInputCurves curves;
	curves.set_curve_type(OPTIX_PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE);
	curves.set_vertex_buffers(vertices.cspan()).set_width_buffer(radii.cspan()).set_index_buffer(offsets.cspan());

	gluon::AccelStructCurve static_curve(device_ctx);
	static_curve.build(stream, allocator, scratch, { curves });
	assert(!static_curve.allow_update());
	assert(static_curve.update_scratch_size() == 0);

	accel_struct_curve->build(stream, allocator, scratch, { curves, curves }, options);
	submitted = accel_struct_curve->rebuild(stream, scratch);
	assert(submitted);
	submitted = accel_struct_curve->refit(stream, scratch);
	assert(submitted);
	assert(scratch.used() == accel_struct_curve->update_scratch_size());
	assert(accel_struct_curve->num_sbt_records() == 2);
#endif
#if OPTIX_VERSION >= 70500
	auto accel_struct_sphere = std::make_unique<gluon::AccelStructSphere>(device_ctx);
	assert(accel_struct_sphere != nullptr);
	gluon::BuildInputSpheres spheres;
	spheres.set_vertex_buffer(vertices.cspan()).set_radius_buffer(radii.cspan());
	spheres.set_sbt_index_offsets(offsets.cspan()).set_geometry_flags(geometry_flags);

	gluon::AccelStructSphere static_sphere(device_ctx);
	static_sphere.build(stream, allocator, scratch, { spheres });
	assert(!static_sphere.allow_update());
	assert(static_sphere.update_scratch_size() == 0);

	accel_struct_sphere->build(stream, allocator, scratch, { spheres }, options);
	submitted = accel_struct_sphere->rebuild(stream, scratch);
	assert(submitted);
	submitted = accel_struct_sphere->refit(stream, scratch);
	assert(submitted);
	assert(scratch.used() == accel_struct_sphere->update_scratch_size());
	assert(accel_struct_sphere->num_sbt_records() == 2);
#endif
	stream.sync();
}
