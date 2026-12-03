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

#include <cmath>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <nucleus/array.h>
#include <nucleus/stream.h>
#include <nucleus/device.h>
#include <nucleus/runtime.h>
#include <nucleus/device_span.h>

#include <gluon/pipeline.h>
#include <gluon/sbt_record.h>
#include <gluon/accel_struct.h>
#include <gluon/build_inputs.h>
#include <gluon/device_context.h>

#include "launch_params.h"
#include "phong_scene.optixir.h"

#ifdef _MSC_VER
#define EZWIN32_IMPLEMENTATION
	#include "easywin32.h"
#endif

/*********************************************************************************
*******************************    Constants    **********************************
*********************************************************************************/

static constexpr unsigned int IMAGE_WIDTH = 800;
static constexpr unsigned int IMAGE_HEIGHT = 600;

static inline unsigned char to_display_byte(float value)
{
	value = std::fmax(value, 0.0f);
	value = value / (1.0f + value);
	value = std::pow(value, 1.0f / 2.2f);
	value = std::fmin(value, 1.0f);
	return static_cast<unsigned char>(value * 255.0f);
}

/*********************************************************************************
*****************************    Host Vector Math    *****************************
*********************************************************************************/

static inline float3 operator-(float3 a, float3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }

static inline float3 cross(float3 a, float3 b)
{
	return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}

static inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

static inline float3 normalize(float3 v)
{
	float len = std::sqrt(dot(v, v));
	return { v.x / len, v.y / len, v.z / len };
}

/*********************************************************************************
**************************    Helper: Build Triangle    **************************
*********************************************************************************/

//	Creates a ground plane (two triangles forming a quad)
static void build_triangle_gas(gluon::AccelStructTriangle & accel_struct,
							   ns::Stream & stream, ns::AllocPtr allocator,
							   ns::Array<float3> & vertex_buffer,
							   ns::Array<unsigned int> & index_buffer)
{
	//	Ground plane vertices
	std::vector<float3> vertices = {
		{ -5.0f, -1.0f, -5.0f },
		{  5.0f, -1.0f, -5.0f },
		{  5.0f, -1.0f,  5.0f },
		{ -5.0f, -1.0f,  5.0f },
	};

	std::vector<unsigned int> indices = {
		0, 2, 1,
		0, 3, 2,
	};

	vertex_buffer = ns::Array<float3>(allocator, vertices.size());
	index_buffer = ns::Array<unsigned int>(allocator, indices.size());
	stream.memcpy(vertex_buffer.data(), vertices.data(), vertices.size());
	stream.memcpy(index_buffer.data(), indices.data(), indices.size());

	gluon::BuildInputTriangles build_input;
	build_input.set_index_buffer(index_buffer.span());
	build_input.set_vertex_buffer(vertex_buffer.span());

	accel_struct.build(stream, allocator, { build_input }, {});
}

/*********************************************************************************
**************************    Helper: Build Spheres    ***************************
*********************************************************************************/

static void build_sphere_gas(gluon::AccelStructSphere & accel_struct,
							 ns::Stream & stream, ns::AllocPtr allocator,
							 ns::Array<float3> & center_buffer, ns::Array<float> & radius_buffer)
{
	//	Sphere positions
	std::vector<float3> centers = {
		{  0.0f,  0.0f,  0.0f },
		{  2.0f,  0.0f, -1.0f },
		{ -2.0f,  0.5f, -0.5f },
	};

	std::vector<float> radii = { 1.0f, 0.7f, 0.5f };

	center_buffer = ns::Array<float3>(allocator, centers.size());
	radius_buffer = ns::Array<float>(allocator, radii.size());
	stream.memcpy(center_buffer.data(), centers.data(), centers.size());
	stream.memcpy(radius_buffer.data(), radii.data(), radii.size());

	gluon::BuildInputSpheres buildInput;
	buildInput.set_vertex_buffer(center_buffer.span());
	buildInput.set_radius_buffer(radius_buffer.span());

	accel_struct.build(stream, allocator, { buildInput }, {});
}

/*********************************************************************************
***************************    Helper: Build Curves    ***************************
*********************************************************************************/

static void build_curve_gas(gluon::AccelStructCurve & accelStruct,
							ns::Stream & stream, ns::AllocPtr allocator,
							ns::Array<float4> & control_point_buffer,
							ns::Array<float> & curve_width_buffer,
							ns::Array<unsigned int> & curve_index_buffer)
{
	//	Quadratic B-spline curve: 4 control points (x, y, z, width)
	std::vector<float4> control_points = {
		{ -3.0f, -1.0f,  2.0f, 0.1f },
		{ -2.0f,  1.0f,  2.0f, 0.12f },
		{ -1.0f, -0.5f,  2.0f, 0.08f },
		{  0.0f,  0.5f,  2.0f, 0.1f },
		{  1.0f,  0.0f,  2.0f, 0.1f },
	};

	//	Segment indices (each segment uses 3 control points for quadratic)
	std::vector<unsigned int> segment_indices = { 0, 1, 2 };
	std::vector<float> widths(control_points.size());
	for (size_t i = 0; i < control_points.size(); i++)
	{
		widths[i] = control_points[i].w;
	}

	curve_width_buffer = ns::Array<float>(allocator, widths.size());
	control_point_buffer = ns::Array<float4>(allocator, control_points.size());
	curve_index_buffer = ns::Array<unsigned int>(allocator, segment_indices.size());
	stream.memcpy(control_point_buffer.data(), control_points.data(), control_points.size());
	stream.memcpy(curve_index_buffer.data(), segment_indices.data(), segment_indices.size());
	stream.memcpy(curve_width_buffer.data(), widths.data(), widths.size());

	gluon::BuildInputCurves build_input;
	build_input.set_endcap_flags(OPTIX_CURVE_ENDCAP_DEFAULT);
	build_input.set_curve_type(OPTIX_PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE);
	build_input.set_vertex_buffers(control_point_buffer.span());
	build_input.set_width_buffer(curve_width_buffer.span());
	build_input.set_index_buffer(curve_index_buffer.span());

	accelStruct.build(stream, allocator, { build_input }, {});
}

/*********************************************************************************
***************************    Helper: Build AABBs    ****************************
*********************************************************************************/

static void build_aabb_gas(gluon::AccelStructAabb & accelStruct,
						 ns::Stream & stream, ns::AllocPtr allocator,
						 ns::Array<gluon::Aabb> & aabb_buffer,
						 ns::Array<float3> & aabb_center_buffer,
						 float & out_radius)
{
	//	Custom spheres represented as AABBs
	float radius = 0.4f;
	out_radius = radius;

	std::vector<float3> centers = {
		{  3.0f,  0.0f,  2.0f },
		{  3.8f,  0.3f,  1.5f },
		{  2.5f, -0.2f,  2.5f },
	};

	std::vector<gluon::Aabb> aabbs(centers.size());
	for (size_t i = 0; i < centers.size(); i++)
	{
		aabbs[i].lower.x = centers[i].x - radius;
		aabbs[i].lower.y = centers[i].y - radius;
		aabbs[i].lower.z = centers[i].z - radius;
		aabbs[i].upper.x = centers[i].x + radius;
		aabbs[i].upper.y = centers[i].y + radius;
		aabbs[i].upper.z = centers[i].z + radius;
	}

	aabb_buffer = ns::Array<gluon::Aabb>(allocator, aabbs.size());
	aabb_center_buffer = ns::Array<float3>(allocator, centers.size());
	stream.memcpy(aabb_buffer.data(), aabbs.data(), aabbs.size());
	stream.memcpy(aabb_center_buffer.data(), centers.data(), centers.size());

	gluon::BuildInputAabbs build_input;
	build_input.set_aabb_buffer(aabb_buffer.span());

	accelStruct.build(stream, allocator, { build_input }, {});
}

/*********************************************************************************
*************************    Helper: Write PPM Image    **************************
*********************************************************************************/

static void write_ppm(const char * file_name, const float3 * image, unsigned int width, unsigned int height)
{
	FILE * fp = nullptr;

#ifdef _MSC_VER
	if (fopen_s(&fp, file_name, "wb") != 0)
	{
		fp = nullptr;
	}
#else
	fp = fopen(file_name, "wb");
#endif
	if (!fp)
	{
		printf("Error: cannot open %s for writing.\n", file_name);
		return;
	}

	fprintf(fp, "P6\n%u %u\n255\n", width, height);

	for (int y = static_cast<int>(height) - 1; y >= 0; y--)
	{
		for (unsigned int x = 0; x < width; x++)
		{
			const float3 c = image[y * width + x];
			unsigned char r = static_cast<unsigned char>(std::fmin(c.x, 1.0f) * 255.0f);
			unsigned char g = static_cast<unsigned char>(std::fmin(c.y, 1.0f) * 255.0f);
			unsigned char b = static_cast<unsigned char>(std::fmin(c.z, 1.0f) * 255.0f);
			fwrite(&r, 1, 1, fp);
			fwrite(&g, 1, 1, fp);
			fwrite(&b, 1, 1, fp);
		}
	}

	fclose(fp);
	printf("Image written to: %s\n", file_name);
}

#ifdef _MSC_VER

static std::vector<EzColorRGB> make_preview_image(const float3 * image, unsigned int width, unsigned int height)
{
	std::vector<EzColorRGB> preview(width * height);

	for (unsigned int y = 0; y < height; y++)
	{
		for (unsigned int x = 0; x < width; x++)
		{
			const float3 c = image[(height - 1 - y) * width + x];
			preview[y * width + x] = EzColorRGB{
				to_display_byte(c.x),
				to_display_byte(c.y),
				to_display_byte(c.z)
			};
		}
	}

	return preview;
}


static void show_image_window(const EzColorRGB * image, unsigned int width, unsigned int height)
{
	EzWindow window;
	window.open("phong_scene", static_cast<int>(width), static_cast<int>(height));
	window.centerToScreen();
	window.show();
	window.setFocus();

	window.onPaint = [&]()
	{
		window.drawBitmap(image, static_cast<int>(width), static_cast<int>(height));
		return 0;
	};

	window.onClose = [&]()
	{
		window.close();
		return 0;
	};

	window.onKeyboardPress = [&](EzKey key, EzKeyAction action)
	{
		if ((key == EzKey::Escape) && (action == EzKeyAction::Press))
		{
			window.close();
			return 0;
		}

		return 0;
	};

	window.requestRedraw();

	while (window.isOpen())
	{
		window.waitEvent();
	}
}
#endif

/*********************************************************************************
***********************************    main    ***********************************
*********************************************************************************/

int main()
{
	//	Initialize context and device
	auto device = ns::Runtime::device(0);
	auto device_ctx = gluon::DeviceContext::create(device);
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();

	//	========================================================================
	//	Pipeline setup
	//	========================================================================

	OptixModuleCompileOptions module_compile_options = {};
	OptixPipelineCompileOptions pipeline_compile_options = {};
	pipeline_compile_options.pipelineLaunchParamsVariableName = "launch_params";
	pipeline_compile_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
	pipeline_compile_options.numPayloadValues = 3;
	pipeline_compile_options.numAttributeValues = 3;
	pipeline_compile_options.usesPrimitiveTypeFlags =
		OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE |
		OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE |
		OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_QUADRATIC_BSPLINE |
		OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;

	auto module = device_ctx->create_module(phong_scene_optixir, pipeline_compile_options, module_compile_options);

	//	Programs
	auto prog_raygen = gluon::Program::raygen(module->entry("__raygen__"));
	auto prog_miss = gluon::Program::miss(module->entry("__miss__"));

	//	Hitgroup for triangles (built-in intersection)
	auto prog_hit_triangle = gluon::Program::hitgroup({}, {}, module->entry("__closesthit__triangle"));

	//	Hitgroup for spheres (built-in intersection)
	OptixBuiltinISOptions sphere_options = {};
	sphere_options.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_SPHERE;
	auto sphere_is = device_ctx->get_builtin_IS_entry(sphere_options, pipeline_compile_options);
	auto prog_hit_sphere = gluon::Program::hitgroup(sphere_is, {}, module->entry("__closesthit__sphere"));

	//	Hitgroup for curves (built-in intersection)
	OptixBuiltinISOptions curve_is_options = {};
	curve_is_options.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE;
	auto curve_is = device_ctx->get_builtin_IS_entry(curve_is_options, pipeline_compile_options);
	auto prog_hit_curve = gluon::Program::hitgroup(curve_is, {}, module->entry("__closesthit__curve"));

	//	Hitgroup for AABB custom primitives (custom intersection)
	auto prog_hit_aabb = gluon::Program::hitgroup(module->entry("__intersection__aabb"), {}, module->entry("__closesthit__aabb"));

	gluon::Pipeline pipeline(device_ctx,
							 { prog_raygen, prog_miss, prog_hit_triangle, prog_hit_sphere, prog_hit_curve, prog_hit_aabb },
							 pipeline_compile_options);

	//	========================================================================
	//	Build Geometry Acceleration Structures (GAS)
	//	========================================================================

	//	--- 1. Triangle GAS (ground plane) ---
	ns::Array<float3> triangle_vertices;
	ns::Array<unsigned int> triangle_indices;
	gluon::AccelStructTriangle triangle_gas(device_ctx);
	build_triangle_gas(triangle_gas, stream, allocator, triangle_vertices, triangle_indices);

	//	--- 2. Sphere GAS ---
	ns::Array<float> sphere_radii;
	ns::Array<float3> sphere_centers;
	gluon::AccelStructSphere sphere_gas(device_ctx);
	build_sphere_gas(sphere_gas, stream, allocator, sphere_centers, sphere_radii);

	//	--- 3. Curve GAS ---
	ns::Array<float> curve_widths;
	ns::Array<float4> curve_control_points;
	ns::Array<unsigned int> curve_indices;
	gluon::AccelStructCurve curve_gas(device_ctx);
	build_curve_gas(curve_gas, stream, allocator, curve_control_points, curve_widths, curve_indices);

	//	--- 4. AABB GAS (custom primitives) ---
	float aabb_radius = 0.0f;
	ns::Array<float3> aabb_centers;
	ns::Array<gluon::Aabb> aabb_buffer;
	gluon::AccelStructAabb aabb_gas(device_ctx);
	build_aabb_gas(aabb_gas, stream, allocator, aabb_buffer, aabb_centers, aabb_radius);

	//	========================================================================
	//	Build Instance Acceleration Structure (IAS) - uses all GAS types
	//	========================================================================

	//	Define instance transforms (identity for simplicity)
	auto make_identity_transform = []()
	{
		float transform[12] = {
			1.0f, 0.0f, 0.0f, 0.0f,
			0.0f, 1.0f, 0.0f, 0.0f,
			0.0f, 0.0f, 1.0f, 0.0f,
		};
		OptixInstance inst = {};
		memcpy(inst.transform, transform, sizeof(transform));
		inst.visibilityMask = 255;
		return inst;
	};

	std::vector<OptixInstance> instances(4);

	//	Instance 0: Triangle ground plane
	instances[0] = make_identity_transform();
	instances[0].instanceId = 0;
	instances[0].sbtOffset = 0;		//	hitgroup index 0
	instances[0].traversableHandle = triangle_gas.handle();

	//	Instance 1: Spheres
	instances[1] = make_identity_transform();
	instances[1].instanceId = 1;
	instances[1].sbtOffset = 1;		//	hitgroup index 1
	instances[1].traversableHandle = sphere_gas.handle();

	//	Instance 2: Curves
	instances[2] = make_identity_transform();
	instances[2].instanceId = 2;
	instances[2].sbtOffset = 2;		//	hitgroup index 2
	instances[2].traversableHandle = curve_gas.handle();

	//	Instance 3: AABB custom primitives
	instances[3] = make_identity_transform();
	instances[3].instanceId = 3;
	instances[3].sbtOffset = 3;		//	hitgroup index 3
	instances[3].traversableHandle = aabb_gas.handle();

	//	Upload instances to device
	ns::Array<OptixInstance> dev_instances(allocator, instances.size());
	stream.memcpy(dev_instances.data(), instances.data(), instances.size());

	//	Build IAS
	gluon::InstAccelStruct ias(device_ctx);
	gluon::AccelStruct::BuildOptions ias_build_options = {};
	ias.build(stream, allocator, dev_instances.span(), instances.size(), ias_build_options);

	//	========================================================================
	//	SBT (Shader Binding Table) setup
	//	========================================================================

	//	Materials
	Material mat_ground = { { 0.3f, 0.6f, 0.3f }, { 0.2f, 0.2f, 0.2f }, 16.0f };
	Material mat_sphere = { { 0.8f, 0.2f, 0.2f }, { 1.0f, 1.0f, 1.0f }, 64.0f };
	Material mat_curve = { { 0.2f, 0.2f, 0.8f }, { 0.5f, 0.5f, 0.5f }, 32.0f };
	Material mat_aabb = { { 0.8f, 0.6f, 0.1f }, { 1.0f, 1.0f, 1.0f }, 48.0f };

	//	HitGroup SBT data
	HitGroupData hit_data_triangle = {};
	hit_data_triangle.material = mat_ground;
	hit_data_triangle.vertices = dev::Ptr<const float3>(triangle_vertices.data(), triangle_vertices.size());
	hit_data_triangle.indices = dev::Ptr<const unsigned int>(triangle_indices.data(), triangle_indices.size());

	HitGroupData hit_data_sphere = {};
	hit_data_sphere.material = mat_sphere;
	hit_data_sphere.sphere_centers = dev::Ptr<const float3>(sphere_centers.data(), sphere_centers.size());
	hit_data_sphere.sphere_radii = dev::Ptr<const float>(sphere_radii.data(), sphere_radii.size());

	HitGroupData hit_data_curve = {};
	hit_data_curve.material = mat_curve;
	hit_data_curve.curve_control_points = dev::Ptr<const float4>(curve_control_points.data(), curve_control_points.size());

	HitGroupData hit_data_aabb = {};
	hit_data_aabb.material = mat_aabb;
	hit_data_aabb.aabb_centers = dev::Ptr<const float3>(aabb_centers.data(), aabb_centers.size());
	hit_data_aabb.aabb_radius = aabb_radius;

	//	Allocate SBT records on device
	ns::Array<gluon::SbtRecord<>>				dev_raygen_record(allocator, 1);
	ns::Array<gluon::SbtRecord<>>				dev_miss_record(allocator, 1);
	ns::Array<gluon::SbtRecord<HitGroupData>>	dev_hit_records(allocator, 4);

	//	Upload raygen & miss SBT headers
	stream.memcpy(&dev_raygen_record.data()->header, &prog_raygen->header(), 1);
	stream.memcpy(&dev_miss_record.data()->header, &prog_miss->header(), 1);

	//	Upload hitgroup SBT records
	gluon::SbtRecord<HitGroupData> hit_records[4];
	memcpy(&hit_records[0].header, &prog_hit_triangle->header(), sizeof(gluon::SbtHeader));
	hit_records[0].data = hit_data_triangle;
	memcpy(&hit_records[1].header, &prog_hit_sphere->header(), sizeof(gluon::SbtHeader));
	hit_records[1].data = hit_data_sphere;
	memcpy(&hit_records[2].header, &prog_hit_curve->header(), sizeof(gluon::SbtHeader));
	hit_records[2].data = hit_data_curve;
	memcpy(&hit_records[3].header, &prog_hit_aabb->header(), sizeof(gluon::SbtHeader));
	hit_records[3].data = hit_data_aabb;

	stream.memcpy(dev_hit_records.data(), hit_records, 4);

	//	Fill SBT struct
	OptixShaderBindingTable sbt = {};
	sbt.raygenRecord = (CUdeviceptr)dev_raygen_record.data();
	sbt.missRecordBase = (CUdeviceptr)dev_miss_record.data();
	sbt.missRecordStrideInBytes = sizeof(gluon::SbtRecord<>);
	sbt.missRecordCount = 1;
	sbt.hitgroupRecordBase = (CUdeviceptr)dev_hit_records.data();
	sbt.hitgroupRecordStrideInBytes = sizeof(gluon::SbtRecord<HitGroupData>);
	sbt.hitgroupRecordCount = 4;

	//	========================================================================
	//	Launch parameters
	//	========================================================================

	LaunchParams host_params = {};
	host_params.width = IMAGE_WIDTH;
	host_params.height = IMAGE_HEIGHT;

	//	Camera setup (look at origin from slightly above)
	host_params.cam_pos = { 0.0f, 2.0f, 8.0f };
	float3 lookAt = { 0.0f, 0.0f, 0.0f };
	float3 up = { 0.0f, 1.0f, 0.0f };
	float3 w = normalize(host_params.cam_pos - lookAt);	//	camera forward (away from scene)
	float3 u = normalize(cross(up, w));					//	camera right
	float3 v = cross(w, u);								//	camera up

	float fovy = 45.0f * 3.14159265f / 180.0f;
	float aspect = float(IMAGE_WIDTH) / float(IMAGE_HEIGHT);
	float half_height = std::tan(fovy * 0.5f);
	float half_width = half_height * aspect;

	host_params.cam_u = { half_width * u.x, half_width * u.y, half_width * u.z };
	host_params.cam_v = { half_height * v.x, half_height * v.y, half_height * v.z };
	host_params.cam_w = { -w.x, -w.y, -w.z };

	//	Light
	host_params.light_pos = { 5.0f, 10.0f, 5.0f };
	host_params.light_color = { 1.0f, 1.0f, 0.95f };
	host_params.ambient_color = { 0.1f, 0.1f, 0.15f };

	//	Scene traversable
	host_params.traversable = ias.handle();

	//	Allocate output image
	ns::Array<float3> dev_image(allocator, IMAGE_WIDTH * IMAGE_HEIGHT);
	host_params.image = dev::Ptr<float3>(dev_image.data(), dev_image.size());

	//	Upload launch params
	ns::Array<LaunchParams> dev_launch_params(allocator, 1);
	stream.memcpy(dev_launch_params.data(), &host_params, 1);

	//	========================================================================
	//	Launch
	//	========================================================================

	pipeline.launch<LaunchParams>(stream, dev_launch_params, sbt, IMAGE_WIDTH, IMAGE_HEIGHT);
	stream.sync();

	//	========================================================================
	//	Download and save image
	//	========================================================================

	std::vector<float3> host_image(IMAGE_WIDTH * IMAGE_HEIGHT);
	stream.memcpy(host_image.data(), dev_image.data(), dev_image.size()).sync();

#ifdef _MSC_VER
	auto preview_image = make_preview_image(host_image.data(), IMAGE_WIDTH, IMAGE_HEIGHT);
	show_image_window(preview_image.data(), IMAGE_WIDTH, IMAGE_HEIGHT);
#else
	write_ppm("phong_scene.ppm", host_image.data(), IMAGE_WIDTH, IMAGE_HEIGHT);
#endif

	printf("\nPhong scene rendered successfully!\n");
	printf("Scene contains:\n");
	printf("  - AccelStructTriangle: ground plane\n");
	printf("  - AccelStructSphere:   3 spheres\n");
	printf("  - AccelStructCurve:    quadratic B-spline curve\n");
	printf("  - AccelStructAabb:     3 custom sphere primitives\n");
	printf("  - InstAccelStruct:     top-level IAS combining all GAS\n");

	return 0;
}
