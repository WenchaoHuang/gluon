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

#include <nucleus/surface.h>
#include <nucleus/texture.h>
#include <nucleus/launch_utils.cuh>
#include "launch_params.h"

constexpr int dust_count = 12000, sparks = 52000, halo_count = 30000, ribbons = 65536;
constexpr int particle_count = dust_count + sparks + halo_count + ribbons;


// The fourth component was written by the ray tracer. Splat only in front of the nearest hit.
static __device__ void splat(LaunchParams params, float3 p, float3 color, float sigma)
{
	const float z = dot(p, params.back);
	const float2 uv = project(params, p);
	const float x = 0.5f * (width - 1 + height * (uv.x - params.center.x));
	const float y = 0.5f * (height - 1 - height * (uv.y - params.center.y));
	const int r = int(2.6f * sigma + 0.5f);
	for (int j = int(y) - r; j <= int(y) + r; ++j)
		for (int i = int(x) - r; i <= int(x) + r; ++i)
		{
			if (unsigned(i) >= width || unsigned(j) >= height)
				continue;
			auto & pixel = params.image[j * width + i];
			if (z < pixel.w)
				continue;

			const float w = expf(-0.5f * (square(x - i) + square(y - j)) / square(sigma));
			atomicAdd(&pixel.x, color.x * w);
			atomicAdd(&pixel.y, color.y * w);
			atomicAdd(&pixel.z, color.z * w);
		}
}


static __global__ void particles(LaunchParams params)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= particle_count)
		return;

	// A particle keeps its seed across frames. Its position returns to the starting point after a full turn.
	const unsigned int seed = 7 * i;
	const float a = random01(seed), b = random01(seed + 1), c = random01(seed + 2);
	const float phi = tau * random01(seed + 3);
	const float flash = 0.4f + 0.6f * square(cosf(3.0f * params.phase + phi));
	float sigma = 0.43f + 0.45f * random01(seed + 4);
	float energy = 0.02f + 1.2f * powf(random01(seed + 5), 13.0f);
	float3 p, hue;
	if (i < dust_count)
	{
		// Distant dust and out-of-focus foreground grains.
		p = { 5.4f * (a - 0.5f), 2.2f * cosf(phi) * b, 2.2f * sinf(phi) * b };
		hue = spectrum(c);
		sigma += 0.60f * square(dot(p, params.back));
		energy *= 0.42f;
	}
	else if (i < dust_count + sparks)
	{
		const float t = a + 0.044f * sinf(phi + params.phase * 2.0f);
		const float spread = 0.007f + 0.13f * square(b);
		p = filament(t, 0) + float3{ 2.0f * c - 1.0f, cosf(phi), sinf(phi) } * spread;
		hue = spectrum(t);
		energy *= (0.78f + 4.0f * pulse(t, params.progress)) * (1.0f - b * 0.74f);
	}
	else if (i < dust_count + sparks + halo_count)
	{
		const float sign = (i & 1) ? 1.0f : -1.0f;
		const float x = 2.0f * a - 1.0f;
		const float r = sqrtf(1.0f - x * x);
		const float angle = phi + sign * params.phase * 2.0f;
		p = float3{ sign * separation, 0, 0 } + float3{ x, r * cosf(angle), r * sinf(angle) } * (radius + 0.26f * b * b * b);
		hue = spectrum(float(i & 1));
		energy *= 0.42f * (1.0f - 0.8f * b);
	}
	else
	{
		// Sparse, tilted ribbons graze the quark surfaces and disappear behind the spheres.
		const int index = i - dust_count - sparks - halo_count;
		const int side = index / (ribbons / 2);
		const int band = (index / 2048) % 16;
		const float sign = side ? 1.0f : -1.0f;
		const float theta = tau * ((index % 2048) / 2048.0f);
		const float angle = sign * (0.55f + 0.082f * band);
		const float r = 0.334f + 0.005f * band + 0.030f * sinf(theta * 2.0f + 0.18f * band);
		const float drift = 0.024f * sinf(theta * 3.0f + params.phase * 2.0f + 0.52f * band);
		const float y = sinf(theta) * r;
		const float z = cosf(theta) * (0.15f * sign) + drift;
		p = { sign * separation + cosf(theta) * r, y * cosf(angle) - z * sinf(angle), z * cosf(angle) + y * sinf(angle) };
		hue = spectrum(float(side));
		sigma = 0.54f;
		energy = 0.006f + 0.045f * powf(0.5f + 0.5f * cosf(theta - params.phase * 2.0f + band), 8.0f);
	}
	splat(params, p, hue * (flash * energy / square(sigma)), sigma);
}


static __global__ void downsample(dev::Span<const float4> image, dev::Surf2D<float4> glow)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= width / 4 || y >= height / 4)
		return;

	float3 sum{};
	for (int j = 0; j < 4; ++j)
		for (int i = 0; i < 4; ++i)
		{
			const float4 s = image[(y * 4 + j) * width + x * 4 + i];
			sum = sum + float3{ s.x, s.y, s.z };
		}
	glow.write({ sum.x / 16, sum.y / 16, sum.z / 16, 0 }, x, y);
}


static __device__ unsigned char display(float x)
{
	return static_cast<unsigned char>(255.0f * sqrtf(x / (x + 0.88f)) + 0.5f);
}


static __global__ void expose(dev::Span<const float4> image, dev::Tex2D<float4> glow, dev::Span<uchar4> pixels)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= width || y >= height)
		return;

	const int i = y * width + x;
	const float4 p = image[i];
	float3 color{ p.x, p.y, p.z };
	for (int v = -3; v <= 3; ++v)
		for (int u = -3; u <= 3; ++u)
		{
			const float4 g = glow.fetch((x + 0.5f + u * 4.2f) / width, (y + 0.5f + v * 4.2f) / height);
			color = color + float3{ g.x, g.y, g.z } * (0.043f * expf(-0.23f * (u * u + v * v)));
		}

	pixels[i] = { display(color.z), display(color.y), display(color.x), 255 };
}


void develop(ns::Stream & stream, const LaunchParams & params, ns::Surface2D<float4> & surface,
			 ns::Texture2D<float4> & texture, dev::Span<uchar4> pixels)
{
	const dim3 block(16, 16);
	const dim3 grid(ns::ceil_div(width, 16), ns::ceil_div(height, 16));
	const dim3 glow_grid(ns::ceil_div(width / 4, 16), ns::ceil_div(height / 4, 16));
	stream.launch(particles, ns::ceil_div(particle_count, 256), 256)(params);
	stream.launch(downsample, glow_grid, block)(params.image, surface.accessor());
	stream.launch(expose, grid, block)(params.image, texture.accessor(), pixels);
}
