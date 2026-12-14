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

#include "denoiser_impl.h"
#include <nucleus/logger.h>
#include <nucleus/stream.h>
#include <optix_stubs.h>

GLUON_USING_NAMESPACE

/*********************************************************************************
*******************************    DenoiserImpl    *******************************
*********************************************************************************/

DenoiserImpl::DenoiserImpl(std::shared_ptr<DeviceContext> device_ctx) : device_ctx_(device_ctx), denoiser_(nullptr),
	model_kind_(ModelKind::Normal), max_input_width_(0), max_input_height_(0), input_width_(0), input_height_(0)
{

}


void DenoiserImpl::launch(ns::Stream & stream, dev::Span2D<Color4f> output, dev::Span2D<const Color4f> input, dev::Span2D<const Color4f> albedo, dev::Span2D<const Color4f> normal,
						  [[maybe_unused]] dev::Span2D<const Color4f> prev_output, [[maybe_unused]] dev::Span2D<const ns::float2> flow, [[maybe_unused]] dev::Span2D<const float> flow_trustworthiness, float blend_factor)
{
	NS_ASSERT((albedo.width() == input.width()) && (albedo.height() == input.height()));
	NS_ASSERT((normal.width() == input.width()) && (normal.height() == input.height()));

	OptixImage2D										input_image = {};
	input_image.format									= OPTIX_PIXEL_FORMAT_FLOAT4;
	input_image.data									= (CUdeviceptr)input.data();
	input_image.width									= input.width();
	input_image.height									= input.height();
	input_image.rowStrideInBytes						= static_cast<uint32_t>(input.pitch());
	input_image.pixelStrideInBytes						= sizeof(Color4f);

	OptixImage2D										output_image = {};
	output_image.format									= OPTIX_PIXEL_FORMAT_FLOAT4;
	output_image.data									= (CUdeviceptr)output.data();
	output_image.width									= output.width();
	output_image.height									= output.height();
	output_image.rowStrideInBytes						= static_cast<uint32_t>(output.pitch());
	output_image.pixelStrideInBytes						= sizeof(Color4f);

#if OPTIX_VERSION >= 70300
	OptixDenoiserLayer									denoiser_layer = {};
#if OPTIX_VERSION >= 70700
	denoiser_layer.type									= OPTIX_DENOISER_AOV_TYPE_NONE;
#endif
	denoiser_layer.input								= input_image;
	denoiser_layer.output								= output_image;

	OptixDenoiserGuideLayer								denoiser_guide_layer = {};
	denoiser_guide_layer.albedo.format					= OPTIX_PIXEL_FORMAT_FLOAT3;
	denoiser_guide_layer.albedo.data					= (CUdeviceptr)albedo.data();
	denoiser_guide_layer.albedo.width					= albedo.width();
	denoiser_guide_layer.albedo.height					= albedo.height();
	denoiser_guide_layer.albedo.rowStrideInBytes		= static_cast<uint32_t>(albedo.pitch());
	denoiser_guide_layer.albedo.pixelStrideInBytes		= sizeof(Color4f);
	
	denoiser_guide_layer.normal.format					= OPTIX_PIXEL_FORMAT_FLOAT3;
	denoiser_guide_layer.normal.data					= (CUdeviceptr)normal.data();
	denoiser_guide_layer.normal.width					= normal.width();
	denoiser_guide_layer.normal.height					= normal.height();
	denoiser_guide_layer.normal.rowStrideInBytes		= static_cast<uint32_t>(normal.pitch());
	denoiser_guide_layer.normal.pixelStrideInBytes		= sizeof(Color4f);
#endif

	OptixDenoiserParams									denoiser_params = {};
	denoiser_params.blendFactor							= blend_factor;
	denoiser_params.hdrIntensity						= (CUdeviceptr)intensity_cache_.data();
#if OPTIX_VERSION >= 70500
	denoiser_params.temporalModeUsePreviousLayers		= (model_kind_ & ModelKind::Temporal) && !prev_output.empty() && (prev_output.data() != input.data());
#endif
#if (OPTIX_VERSION >= 70500) && (OPTIX_VERSION <= 70700)
	denoiser_params.denoiseAlpha						= OPTIX_DENOISER_ALPHA_MODE_COPY;
#elif OPTIX_VERSION <= 70400
	denoiser_params.denoiseAlpha						= 0;
#endif
#if OPTIX_VERSION >= 70200
	denoiser_params.hdrAverageColor						= (CUdeviceptr)avg_color_cache_.data();
#endif

#if OPTIX_VERSION >= 70400
	if (model_kind_ & ModelKind::Temporal)
	{
		NS_ASSERT((flow.width() == input.width()) && (flow.height() == input.height()));

		if (prev_output.empty())													prev_output = input;

		denoiser_layer.previousOutput.format										= OPTIX_PIXEL_FORMAT_FLOAT4;
		denoiser_layer.previousOutput.data											= (CUdeviceptr)prev_output.data();
		denoiser_layer.previousOutput.width											= prev_output.width();
		denoiser_layer.previousOutput.height										= prev_output.height();
		denoiser_layer.previousOutput.rowStrideInBytes								= static_cast<uint32_t>(prev_output.pitch());
		denoiser_layer.previousOutput.pixelStrideInBytes							= sizeof(Color4f);

		denoiser_guide_layer.flow.format											= OPTIX_PIXEL_FORMAT_FLOAT2;
		denoiser_guide_layer.flow.data												= (CUdeviceptr)flow.data();
		denoiser_guide_layer.flow.width												= flow.width();
		denoiser_guide_layer.flow.height											= flow.height();
		denoiser_guide_layer.flow.rowStrideInBytes									= static_cast<uint32_t>(flow.pitch());
		denoiser_guide_layer.flow.pixelStrideInBytes								= sizeof(ns::float2);
	#if OPTIX_VERSION >= 70700
		denoiser_guide_layer.flowTrustworthiness.format								= OPTIX_PIXEL_FORMAT_FLOAT1;
		denoiser_guide_layer.flowTrustworthiness.data								= (CUdeviceptr)flow_trustworthiness.data();
		denoiser_guide_layer.flowTrustworthiness.width								= flow_trustworthiness.width();
		denoiser_guide_layer.flowTrustworthiness.height								= flow_trustworthiness.height();
		denoiser_guide_layer.flowTrustworthiness.rowStrideInBytes					= static_cast<uint32_t>(flow_trustworthiness.pitch());
		denoiser_guide_layer.flowTrustworthiness.pixelStrideInBytes					= sizeof(float);
	#endif
	#if OPTIX_VERSION >= 70500
		denoiser_guide_layer.previousOutputInternalGuideLayer.format				= OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER;
		denoiser_guide_layer.previousOutputInternalGuideLayer.data					= (CUdeviceptr)internal_guide_layers_[0].data();
		denoiser_guide_layer.previousOutputInternalGuideLayer.width					= input.width();
		denoiser_guide_layer.previousOutputInternalGuideLayer.height				= input.height();
		denoiser_guide_layer.previousOutputInternalGuideLayer.rowStrideInBytes		= static_cast<uint32_t>(internal_guide_layers_[0].pitch());
		denoiser_guide_layer.previousOutputInternalGuideLayer.pixelStrideInBytes	= static_cast<uint32_t>(internal_guide_layers_[0].pitch() / input.width());

		denoiser_guide_layer.outputInternalGuideLayer.format						= OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER;
		denoiser_guide_layer.outputInternalGuideLayer.data							= (CUdeviceptr)internal_guide_layers_[1].data();
		denoiser_guide_layer.outputInternalGuideLayer.width							= input.width();
		denoiser_guide_layer.outputInternalGuideLayer.height						= input.height();
		denoiser_guide_layer.outputInternalGuideLayer.rowStrideInBytes				= static_cast<uint32_t>(internal_guide_layers_[1].pitch());
		denoiser_guide_layer.outputInternalGuideLayer.pixelStrideInBytes			= static_cast<uint32_t>(internal_guide_layers_[1].pitch() / input.width());

		if (!denoiser_params.temporalModeUsePreviousLayers)
		{
			//!	@see	NVIDIA Optix 9.0 Programming Guide >> Chater: Functions and data structures for denoising.
			//!	@note	The previousOutputInternalGuideLayer image content must be set to zero for the first frame.
			stream.memset(internal_guide_layers_[0].data(), 0, internal_guide_layers_[0].bytes());
		}
	#endif
	}
#endif
	this->internal_setup(stream, input.width(), input.height());

	OptixResult result = optixDenoiserComputeIntensity(denoiser_, stream.handle(), &input_image,
													   (CUdeviceptr)intensity_cache_.data(), (CUdeviceptr)scratch_cache_.data(), scratch_cache_.size_bytes());

	if (result == OPTIX_SUCCESS)
	{
	#if OPTIX_VERSION >= 70200
		result = optixDenoiserComputeAverageColor(denoiser_, stream.handle(), &input_image, (CUdeviceptr)avg_color_cache_.data(), (CUdeviceptr)scratch_cache_.data(), scratch_cache_.size_bytes());
	#endif

		if (result == OPTIX_SUCCESS)
		{
		#if OPTIX_VERSION >= 70300
			result = optixDenoiserInvoke(denoiser_, stream.handle(), &denoiser_params, (CUdeviceptr)state_cache_.data(), state_cache_.size_bytes(),
										 &denoiser_guide_layer, &denoiser_layer, 1, 0, 0, (CUdeviceptr)scratch_cache_.data(), scratch_cache_.size_bytes());
		#else
			result = optixDenoiserInvoke(denoiser_, stream.handle(), &denoiser_params, (CUdeviceptr)state_cache_.data(), state_cache_.bytes(),
										  &input_image, 1, 0, 0, &output_image,(CUdeviceptr)scratch_cache_.data(), scratch_cache_.bytes());
		#endif
		}
	}

	if (result != OPTIX_SUCCESS)
	{
		NS_ERROR_LOG("Failed to invoke Optix denoiser: %s.", optixGetErrorString(result));

		throw result;
	}
}


void DenoiserImpl::preallocate(ns::AllocPtr allocator, ModelKind model_kind, unsigned int max_input_width, unsigned int max_input_height)
{
#if OPTIX_VERSION >= 70200
	OptixDenoiserModelKind							denoiserModelKind = OPTIX_DENOISER_MODEL_KIND_AOV;
	if (model_kind == Normal)						{ denoiserModelKind = OPTIX_DENOISER_MODEL_KIND_AOV; }
#else
	OptixDenoiserModelKind							denoiserModelKind = OPTIX_DENOISER_MODEL_KIND_HDR;
	if (model_kind == Normal)						{ denoiserModelKind = OPTIX_DENOISER_MODEL_KIND_HDR; }
#endif
#if OPTIX_VERSION >= 70400
	else if (model_kind == Temporal)				{ denoiserModelKind = OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV; }
#endif
#if OPTIX_VERSION >= 70500
	else if (model_kind == Upscale2x)				{ denoiserModelKind = OPTIX_DENOISER_MODEL_KIND_UPSCALE2X; }
	else if (model_kind == TemporalUpscale2x)		{ denoiserModelKind = OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X; }
#endif
	else											{ NS_ASSERT(false); }

	if ((max_input_width_ != max_input_width) || (max_input_height_ != max_input_height) || (model_kind_ != model_kind))
	{
		this->release();

		OptixDenoiser						denoiser = nullptr;
		OptixDenoiserOptions				denoiser_options = {};
	#if OPTIX_VERSION >= 70300
		denoiser_options.guideAlbedo		= 1;
		denoiser_options.guideNormal		= 1;
	#else
		denoiser_options.inputKind			= OPTIX_DENOISER_INPUT_RGB_ALBEDO_NORMAL;
	#endif
	#if OPTIX_VERSION >= 80000
		denoiser_options.denoiseAlpha		= OPTIX_DENOISER_ALPHA_MODE_COPY;
	#endif

	#if OPTIX_VERSION >= 70300
		OptixResult result = optixDenoiserCreate(device_ctx_->handle(), denoiserModelKind, &denoiser_options, &denoiser);
	#else
		OptixResult result = optixDenoiserCreate(device_ctx_->handle(), &denoiser_options, &denoiser);
	#endif

		if (result == OPTIX_SUCCESS)
		{
			OptixDenoiserSizes cache_sizes = {};

			result = optixDenoiserComputeMemoryResources(denoiser, max_input_width, max_input_height, &cache_sizes);

			if (result != OPTIX_SUCCESS)
			{
				result = optixDenoiserDestroy(denoiser);
			}
			else
			{
			#if OPTIX_VERSION >= 70100
				scratch_cache_.reallocate(allocator, cache_sizes.withoutOverlapScratchSizeInBytes);
			#else
				scratch_cache_.reallocate(allocator, cache_sizes.recommendedScratchSizeInBytes);
			#endif
			#if OPTIX_VERSION >= 70500
				internal_guide_layers_[0].resize(allocator, cache_sizes.internalGuideLayerPixelSizeInBytes * max_input_width, max_input_height);
				internal_guide_layers_[1].resize(allocator, cache_sizes.internalGuideLayerPixelSizeInBytes * max_input_width, max_input_height);
				avg_color_cache_.reallocate(allocator, cache_sizes.computeAverageColorSizeInBytes);
				intensity_cache_.reallocate(allocator, cache_sizes.computeIntensitySizeInBytes);
			#endif
				state_cache_.reallocate(allocator, cache_sizes.stateSizeInBytes);
				max_input_height_ = max_input_height;
				max_input_width_ = max_input_width;
				model_kind_ = model_kind;
				denoiser_ = denoiser;
				input_height_ = 0;
				input_width_ = 0;
			}
		}

		if (result != OPTIX_SUCCESS)
		{
			NS_ERROR_LOG("%s.", optixGetErrorString(result));

			throw result;
		}
	}
}


void DenoiserImpl::internal_setup(ns::Stream & stream, unsigned int input_width, unsigned int input_height)
{
	NS_ASSERT((input_width <= max_input_width_) && (input_height <= max_input_height_));

	if ((denoiser_ != nullptr) && ((input_width_ != input_width) || (input_height_ != input_height)))
	{
		OptixResult result = optixDenoiserSetup(denoiser_, stream.handle(), input_width, input_height, (CUdeviceptr)state_cache_.data(),
												state_cache_.size_bytes(), (CUdeviceptr)scratch_cache_.data(), scratch_cache_.size_bytes());

		if (result != OPTIX_SUCCESS)
		{
			NS_ERROR_LOG("Failed to steup Optix denoiser: %s.", optixGetErrorString(result));

			throw result;
		}

		input_height_ = input_height;
		input_width_ = input_width;
	}
}


void DenoiserImpl::release()
{
	if (denoiser_ != nullptr)
	{
		OptixResult result = optixDenoiserDestroy(denoiser_);

		NS_ERROR_LOG_IF(result != OPTIX_SUCCESS, "Failed to destroy Optix denoiser: %s.", optixGetErrorString(result));

		state_cache_.release();
		scratch_cache_.release();
		avg_color_cache_.release();
		intensity_cache_.release();
		internal_guide_layers_[0].clear();
		internal_guide_layers_[1].clear();
		model_kind_ = ModelKind::Normal;
		max_input_width_ = max_input_height_ = 0;
		input_width_ = input_height_ = 0;
		denoiser_ = nullptr;
	}
}


DenoiserImpl::~DenoiserImpl()
{
	this->release();
}
