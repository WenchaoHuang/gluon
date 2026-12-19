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

#include <optix.h>
#include <vector_types.h>
#include <nucleus/device_span.h>
#include <cmath>

constexpr int width = 1536, height = 768;
constexpr int strands = 9, segments = 256;
constexpr float tau = 6.28318530718f;
constexpr float separation = 1.40f, radius = 0.29f;
constexpr float focal_length = 8.0f;

struct LaunchParams
{
	OptixTraversableHandle	traversable;
	dev::Span<float4>		image;			// Linear RGB and depth along the camera axis.
	float3					right, up, back;
	float2					center;
	float					phase;
	float					progress;		// Position of the light pulse along the curve.
	float3					packet;
};


NS_CUDA_CALLABLE inline float3 operator+(float3 a, float3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
NS_CUDA_CALLABLE inline float3 operator-(float3 a, float3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
NS_CUDA_CALLABLE inline float3 operator*(float3 a, float b) { return { a.x * b, a.y * b, a.z * b }; }
NS_CUDA_CALLABLE inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }


NS_CUDA_CALLABLE inline float2 project(const LaunchParams & camera, float3 p)
{
	const float scale = focal_length / (focal_length - dot(p, camera.back));
	return { scale * dot(p, camera.right), scale * dot(p, camera.up) };
}


// Both the OptiX control points and the CUDA sparks follow this tapered coil.
NS_CUDA_CALLABLE inline float3 filament(float t, int strand)
{
	const float envelope = fmaxf(0.0f, sinf(0.5f * tau * t));
	const float winding = tau * (7.0f * t + 0.11f);
	const float braid = 2.4f * strand + 3.0f * tau * t;
	const float spread = 0.017f * strand * envelope;
	const float r = 0.49f * envelope * sqrtf(envelope) + spread * cosf(braid);

	return { separation * (2.0f * t - 1.0f) + spread * sinf(braid), r * cosf(winding), r * sinf(winding) };
}


#ifdef __CUDACC__
__device__ inline float3 mix(float3 a, float3 b, float t) { return a + (b - a) * t; }
__device__ inline float square(float x) { return x * x; }

// A pulse crosses the coil in both directions during the loop.
__device__ inline float pulse(float t, float progress)
{
	return expf(-square((t - progress) * 33.0f));
}


__device__ inline float3 spectrum(float t)
{
	const float3 cold{ 0.009f, 0.84f, 1.0f };
	const float3 middle{ 0.32f, 0.125f, 1.0f };
	const float3 warm{ 1.0f, 0.173f, 0.018f };
	const float k = __saturatef(2.6f * t - 0.30f);
	const float j = __saturatef(2.6f * t - 1.30f);
	return mix(mix(cold, middle, k * k * (3.0f - 2.0f * k)), warm, j * j * (3.0f - 2.0f * j));
}


__device__ inline float random01(unsigned int n)
{
	n ^= n >> 16;
	n *= 0x7feb352d;
	n ^= n >> 15;
	n *= 0x846ca68b;
	n ^= n >> 16;
	return (n >> 8) * 0x1p-24f;
}
#endif
