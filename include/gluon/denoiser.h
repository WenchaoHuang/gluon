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
#include <optix.h>
#include <nucleus/vector_types.h>
#include <nucleus/dev_mdspan.h>

namespace GLUON_NAMESPACE
{
	//!	Non-owning image views and settings for one denoising pass.
	struct DenoiseParams
	{
		dev::Span2D<Color4f>			output;					// Denoised image, twice the input dimensions for 2x upscaling.
		dev::Span2D<const Color4f>		input;					// Current noisy image.
		dev::Span2D<const Color4f>		albedo;					// Current albedo buffer.
		dev::Span2D<const Color4f>		normal;					// Current normal buffer.

		dev::Span2D<const Color4f>		prev_output;			// Previous denoised image. Leave empty on the first frame.
		dev::Span2D<const ns::float2>	flow;					// Motion vectors for temporal models. Set to zero on the first frame.
		dev::Span2D<const float>		flow_trustworthiness;	// Optional motion vector confidence in [0, 1].
		float							blend_factor = 0.0f;	// Weight of the noisy input in [0, 1].
	};

	/*****************************************************************************
	*******************************    Denoiser    *******************************
	*****************************************************************************/

	/**
	 *	@brief		Abstract class for denoising implementations.
	 *	@note		Provides common interface for temporal and AOV-based denoising with optional 2x upscaling support.
	 */
	class Denoiser
	{

	public:

		//!	@brief		Default constructor.
		Denoiser() {}

		//!	@brief		Virtual destructor 
		virtual ~Denoiser() {}

	public:

		//	Model kind used by the denoiser.
		enum ModelKind
		{
			Normal				= 0,	//	Built-in model for denoising single image.
		#if OPTIX_VERSION >= 70500
			Upscale2x			= 2,	//	Built-in model for denoising single image upscaling (supports AOVs).
			TemporalUpscale2x	= 3,	//	Built-in model for denoising image sequence upscaling, temporally stable (supports AOVs).
		#endif
		#if OPTIX_VERSION >= 70400
			Temporal			= 1,	//	Built-in model for denoising image sequence, temporally stable.
		#endif
		};

		//!	@brief		Releases allocated resources.
		virtual void release() = 0;

		//!	@brief		Return model kind used by the denoiser.
		virtual ModelKind model_kind() const = 0;

		//!	@brief		Return maximum input width of the image.
		virtual unsigned int max_input_width() const = 0;

		//!	@brief		Return maximum input height of the image.
		virtual unsigned int max_input_height() const = 0;

		//!	@brief		Retrieve the device context associated with.
		virtual std::shared_ptr<class DeviceContext> device_context() = 0;

	public:

		/**
		 *	@brief		Pre-allocates GPU memory resources for denoising tasks.
		 *	@param[in]	alloc - Custom memory allocator.
		 *	@param[in]	model_kind - Model kind used by the desnoiser.
		 *	@param[in]	max_input_width - Maximum width of the input image in pixels.
		 *	@param[in]	max_input_height - Maximum height of the input image in pixels.
		 */
		virtual void preallocate(ns::AllocPtr allocator, ModelKind model_kind, unsigned int max_input_width, unsigned int max_input_height) = 0;


		/**
		 *	@brief		Execute a denoising pass.
		 *	@param[in]	stream - CUDA stream for asynchronous execution.
		 *	@param[in]	params - Image views and settings for the current pass.
		 *	@note		Keep the image buffers alive until the stream completes the pass.
		 *	@note		Each row pitch in bytes must fit in the 32-bit OptiX image stride.
		 */
		virtual void launch(ns::Stream & stream, const DenoiseParams & params) = 0;


		/**
		 *	@brief		Advance to next temporal frame.
		 */
		virtual void next_frame() = 0;
	};
}
