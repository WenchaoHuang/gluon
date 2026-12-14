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

#include "denoiser.h"
#include "device_context.h"
#include <nucleus/array.h>
#include <nucleus/array_2d.h>

namespace GLUON_NAMESPACE
{
	/*****************************************************************************
	*****************************    DenoiserImpl    *****************************
	*****************************************************************************/

	class DenoiserImpl : public Denoiser
	{

	public:

		DenoiserImpl(std::shared_ptr<DeviceContext> device_context);

		virtual ~DenoiserImpl();

	public:

		virtual void release() override;
		virtual ModelKind model_kind() const override { return model_kind_; }
		virtual unsigned int max_input_width() const override { return max_input_width_; }
		virtual unsigned int max_input_height() const override { return max_input_height_; }
		virtual std::shared_ptr<class DeviceContext> device_context() override { return device_ctx_; }
		virtual void next_frame() override { internal_guide_layers_[0].swap(internal_guide_layers_[1]); }
		virtual void preallocate(ns::AllocPtr allocator, ModelKind mode_kind, unsigned int max_input_width, unsigned int max_input_height) override;
		virtual void launch(ns::Stream & stream, dev::Span2D<Color4f> output, dev::Span2D<const Color4f> input, dev::Span2D<const Color4f> albedo, dev::Span2D<const Color4f> normal,
							dev::Span2D<const Color4f> prev_output, dev::Span2D<const ns::float2> flow, dev::Span2D<const float> flow_trustworthiness, float blend_factor) override;

	protected:

		void internal_setup(ns::Stream & stream, unsigned int input_width, unsigned int input_height);

	protected:

		ModelKind									model_kind_;
		unsigned int								input_width_;
		unsigned int								input_height_;
		unsigned int								max_input_width_;
		unsigned int								max_input_height_;
		unsigned int								curr_internal_guide_layer_;
		OptixDenoiser								denoiser_;
		ns::Array<ns::byte>							state_cache_;
		ns::Array<ns::byte>							scratch_cache_;
		ns::Array<ns::byte>							avg_color_cache_;
		ns::Array<ns::byte>							intensity_cache_;
		ns::Array2D<ns::byte>						internal_guide_layers_[2];
		const std::shared_ptr<DeviceContext>		device_ctx_;
	};
}
