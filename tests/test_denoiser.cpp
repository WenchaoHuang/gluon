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

#include <nucleus/device.h>
#include <nucleus/stream.h>
#include <nucleus/runtime.h>
#include <nucleus/array_2d.h>
#include <nucleus/allocator.h>

#include <gluon/denoiser.h>
#include <gluon/device_context.h>

#include <cmath>
#include <vector>

/*********************************************************************************
******************************    test_denoiser    *******************************
*********************************************************************************/

void test_denoiser()
{
	auto device = ns::Runtime::device(0);
	auto device_ctx = gluon::DeviceContext::create(device);
	auto denoiser = device_ctx->create_denoiser();
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();

#if OPTIX_VERSION > 70500
	denoiser->preallocate(allocator, gluon::Denoiser::TemporalUpscale2x, 1024, 1024);
	denoiser->preallocate(allocator, gluon::Denoiser::Upscale2x, 1024, 1024);
#endif
#if OPTIX_VERSION > 70400
	denoiser->preallocate(allocator, gluon::Denoiser::Temporal, 1024, 1024);
#endif
	denoiser->preallocate(allocator, gluon::Denoiser::Normal, 1024, 1024);

	assert(denoiser->max_input_width() == 1024);
	assert(denoiser->max_input_height() == 1024);

	constexpr unsigned int width = 64, height = 64;
	ns::Array2D<gluon::Color4f> input(allocator, width, height), output(allocator, width, height);
	ns::Array2D<gluon::Color4f> albedo(allocator, width, height), normal(allocator, width, height);
	std::vector<gluon::Color4f> pixels(input.size(), { 0.25f, 0.5f, 0.75f, 1.0f });
	std::vector<gluon::Color4f> normals(input.size(), { 0.0f, 0.0f, 1.0f, 1.0f });
	stream.copy(albedo.data(), pixels.data(), pixels.size());
	stream.copy(normal.data(), normals.data(), normals.size());
	stream.copy(input.data(), pixels.data(), pixels.size());

	gluon::DenoiseParams params = {
		.output = output.span(),
		.input = input.cspan(),
		.albedo = albedo.cspan(),
		.normal = normal.cspan()
	};
	assert(params.prev_output.empty() && params.flow.empty() && params.flow_trustworthiness.empty());
	assert(params.blend_factor == 0.0f);

	gluon::Color4f result = {};
	denoiser->launch(stream, params);
	stream.copy(&result, output.data(), 1).sync();
	assert(std::isfinite(result.r) && std::isfinite(result.g) && std::isfinite(result.b));
	assert(result.a == pixels[0].a);

#if OPTIX_VERSION >= 70400
	denoiser->preallocate(allocator, gluon::Denoiser::Temporal, width, height);
	ns::Array2D<gluon::Color4f> history(allocator, width, height);
	ns::Array2D<ns::float2> flow(allocator, width, height);
	stream.memset(flow.span(), 0);

	params.flow = flow.cspan();
	params.output = history.span();
	denoiser->launch(stream, params);
	assert(params.prev_output.empty());

	denoiser->next_frame();
	params.output = output.span();
	params.prev_output = history.cspan();
	params.blend_factor = 1.0f;
	denoiser->launch(stream, params);
	stream.copy(&result, output.data(), 1).sync();
	assert(std::abs(result.r - pixels[0].r) < 1e-5f);
	assert(std::abs(result.g - pixels[0].g) < 1e-5f);
	assert(std::abs(result.b - pixels[0].b) < 1e-5f);
#endif
}
