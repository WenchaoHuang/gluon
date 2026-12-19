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

#include <cuda_runtime.h>
#include <gluon/macros.h>
#include <gluon/payload.cuh>
#include <optix_device.h>
#include "launch_params.h"

__RT_CONSTANT__ LaunchParams launch_params = {};


static __device__ float3 unit(float3 v)
{
	return v * rsqrtf(dot(v, v));
}


static __device__ float noise(float x, float y)
{
	const float i = floorf(x), j = floorf(y);
	const unsigned int n = unsigned(int(i)) + unsigned(int(j)) * 65537u;
	x -= i;
	y -= j;
	x *= x * (3.0f - 2.0f * x);
	y *= y * (3.0f - 2.0f * y);
	const float a = random01(n) * (1.0f - x) + random01(n + 1) * x;
	const float b = random01(n + 65537) * (1.0f - x) + random01(n + 65538) * x;
	return a + (b - a) * y;
}


static __device__ float cloud(float x, float y)
{
	float sum = 0.0f, weight = 0.52f;
	for (int i = 0; i < 5; ++i)
	{
		sum += weight * noise(x, y);
		const float u = 1.71f * x + 1.17f * y;
		y = 1.71f * y - 1.17f * x;
		x = u;
		weight *= 0.5f;
	}
	return sum;
}


// Draw the sky once per pixel. Only samples that missed the geometry see it.
static __device__ float3 sky(float x, float y)
{
	const float phase = launch_params.phase;
	const float u = x + 0.13f * sinf(phase);
	const float v = y - 0.23f * x + 0.08f * cosf(phase);
	const float haze = cloud(1.65f * u + 7.0f, 3.3f * v);
	const float fine = cloud(5.0f * u + haze * 2.0f, 8.0f * v - haze);
	const float veil = square(haze * fine) * expf(-2.8f * v * v);
	float3 color = float3{ 0.0012f, 0.0022f, 0.0055f } + spectrum(0.5f + 0.28f * x) * (0.16f * veil);
	color = color + float3{ 0.027f, 0.021f, 0.088f } * (haze * expf(-1.3f * (x * x + y * y)));

	// Thin, bright atmospheric rims sit just outside the two sphere silhouettes.
	const float3 ray = unit(launch_params.right * x + launch_params.up * y - launch_params.back * focal_length);
	for (int i = 0; i < 2; ++i)
	{
		const float3 p = float3{ i ? separation : -separation, 0, 0 } - launch_params.back * focal_length;
		const float3 d = p - ray * dot(p, ray);
		const float r = fmaxf(0.0f, sqrtf(dot(d, d)) - radius);
		const float aura = 1.25f * expf(-r * 80.0f) + 0.28f * expf(-r * 13.0f) + 0.048f * expf(-r * 4.0f);
		const float impact = expf(-square(7.0f * (launch_params.progress - i)));
		color = color + spectrum(float(i)) * (aura * (0.4f + 1.3f * fine + impact));
	}
	return color * (1.0f - 0.14f * x * x - 0.16f * y * y);
}


__RT_KERNEL__ void __raygen__camera()
{
	const uint3 idx = optixGetLaunchIndex();
	const float x = launch_params.center.x + (2.0f * idx.x + 1.0f - width) / height;
	const float y = launch_params.center.y + (height - 2.0f * idx.y - 1.0f) / height;
	const float3 eye = launch_params.back * focal_length;

	// Four rotated grid samples resolve the thin secondary filaments.
	const float2 offsets[] = { { -0.75f, 0.25f }, { 0.25f, 0.75f }, { 0.75f, -0.25f }, { -0.25f, -0.75f } };
	float3 sum{};
	float depth = -10.0f;
	float uncovered = 0.0f;
	for (auto offset : offsets)
	{
		const float3 target = launch_params.right * (x + offset.x / height) + launch_params.up * (y + offset.y / height);
		const float3 ray = unit(target - eye);
		float tmin = 0.0f;
		// Positive distances transmit the ray through a luminous strand. A negative distance ends it at a quark.
		for (int layer = 0; layer < 5; ++layer)
		{
			gluon::Payload<float4, 0, 1, 2, 3> payload = float4{};
			optixTrace(launch_params.traversable, eye, ray, tmin, 20.0f, 0.0f, 255,
					   OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0,
					   payload.encodes[0], payload.encodes[1], payload.encodes[2], payload.encodes[3]);

			const float4 hit = payload.value;
			sum = sum + float3{ hit.x, hit.y, hit.z };
			if (hit.w <= 0.0f)
			{
				if (hit.w == 0.0f)
					uncovered += 1.0f;
				else
					depth = fmaxf(depth, focal_length - hit.w * dot(ray, launch_params.back));
				break;
			}
			tmin = hit.w + 0.004f;
		}
	}

	if (uncovered > 0.0f)
		sum = sum + sky(x, y) * uncovered;
	const float z = dot(launch_params.packet, launch_params.back);
	if (z > depth)
	{
		const float2 uv = project(launch_params, launch_params.packet);
		const float dx = x - uv.x;
		const float dy = y - uv.y;
		const float d2 = dx * dx + dy * dy;
		const float3 hue = spectrum(launch_params.progress);
		const float streak = expf(-square(dx * 7.0f) - square(dy * 240.0f));
		sum = sum + hue * (2.1f * expf(-d2 * 83.0f) + 12.0f * expf(-d2 * 750.0f) + 3.5f * streak);
		sum = sum + float3{ 1.0f, 0.96f, 0.90f } * (70.0f * expf(-d2 * 4100.0f));
	}
	auto image = launch_params.image;
	image[idx.y * width + idx.x] = { sum.x * 0.25f, sum.y * 0.25f, sum.z * 0.25f, depth };
}


__RT_KERNEL__ void __miss__space()
{
	gluon::set_payload<float4, 0, 1, 2, 3>({});
}


__RT_KERNEL__ void __closesthit__quark()
{
	const unsigned int side = optixGetPrimitiveIndex();
	const float sign = side ? 1.0f : -1.0f;
	const float3 ray = optixGetWorldRayDirection();
	const float3 point = optixGetWorldRayOrigin() + ray * optixGetRayTmax();
	const float3 n = unit(point - float3{ sign * separation, 0, 0 });
	const float facing = __saturatef(-dot(n, ray));
	const float grazing = 1.0f - facing;
	const float inward = __saturatef(-sign * n.x);

	// A slowly turning, marbled inner shell under a polished surface.
	const float u = n.y * 2.4f + n.x * 2.1f + sinf(5.0f * n.z);
	const float v = n.z * 2.5f - n.y * 1.6f + cosf(4.0f * n.x);
	const float warp = cloud(u + sinf(launch_params.phase), v + cosf(launch_params.phase));
	const float bands = cloud(2.4f * u + 5.0f * warp, 2.5f * v - 4.0f * warp);
	const float veins = expf(-square(16.0f * (bands - 0.49f)));
	const float3 pigment = spectrum(float(side));
	const float light = 0.008f + 0.12f * square(warp) + 0.19f * veins * warp + 0.25f * inward * inward;
	const float rim = 1.95f * grazing * grazing + 6.0f * powf(grazing, 9.0f);
	const float impact = expf(-square(7.0f * (launch_params.progress - side)));
	float3 color = pigment * ((light + rim + impact * (rim + veins * 0.62f)) * (0.23f + 2.2f * bands * bands));
	color = color + mix(pigment, float3{ 1, 1, 1 }, 0.34f) * (1.25f * powf(inward, 14.0f));

	const float3 key = unit(launch_params.up * 0.54f - launch_params.right * 0.48f + launch_params.back);
	const float spec = __saturatef(dot(n, key));
	color = color + float3{ 0.86f, 0.92f, 1.0f } * (0.18f * powf(spec, 22.0f) + 5.7f * powf(spec, 465.0f));
	gluon::set_payload<float4, 0, 1, 2, 3>({ color.x, color.y, color.z, -optixGetRayTmax() });
}


__RT_KERNEL__ void __closesthit__coil()
{
	const unsigned int index = optixGetPrimitiveIndex();
	const int strand = index / segments;
	const float t = (index % segments + optixGetCurveParameter()) / segments;
	const float3 point = optixGetWorldRayOrigin() + optixGetWorldRayDirection() * optixGetRayTmax();
	const float front = dot(point - float3{ point.x, 0, 0 }, launch_params.back);
	const float depth = __saturatef(0.55f + 1.1f * front);
	const float packet = pulse(t, launch_params.progress);
	const float strength = strand == 0 ? 4.1f : 0.66f / strand;
	const float phase = tau * t * 9.0f - 3.0f * launch_params.phase + strand;
	const float modulation = strand == 0 ? 1.0f : 0.15f + square(cosf(phase));

	float3 hue = spectrum(t);
	hue = mix(hue, float3{ 1.0f, 0.94f, 0.82f }, 0.42f * packet);
	const float3 color = hue * (strength * modulation * (0.16f + depth) * (1.0f + 4.0f * packet));
	gluon::set_payload<float4, 0, 1, 2, 3>({ color.x, color.y, color.z, optixGetRayTmax() });
}
