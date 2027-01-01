/**
 *	Copyright (c) 2027 Wenchao Huang <physhuangwenchao@gmail.com>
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

#include "pipeline_impl.h"
#include "pipeline_compiler.h"
#include <nucleus/logger.h>
#include <optix_stubs.h>

GLUON_USING_NAMESPACE

/*********************************************************************************
**************************    PipelineCompiler<void>    **************************
*********************************************************************************/

PipelineCompiler<void>::PipelineCompiler(SharedContext context, const OptixPipelineCompileOptions & options) : context_(std::move(context)), compile_options_(options)
{
	if (compile_options_.pipelineLaunchParamsVariableName)
		launch_params_name_ = std::exchange(compile_options_.pipelineLaunchParamsVariableName, nullptr);
}


std::shared_ptr<Module> PipelineCompiler<void>::create_module(const unsigned char * code, size_t size, const OptixModuleCompileOptions & options) const
{
	OptixModule module = nullptr;

	const auto pipeline_compile_options = this->compile_options();

#if OPTIX_VERSION >= 70700
	OptixResult err = optixModuleCreate(context_->handle(), &options, &pipeline_compile_options, (const char*)code, size, nullptr, nullptr, &module);
#else
	OptixResult err = optixModuleCreateFromPTX(context_->handle(), &options, &pipeline_compile_options, (const char*)code, size, nullptr, nullptr, &module);
#endif

	if (err == OPTIX_SUCCESS)
	{
		return std::make_shared<ModuleImpl>(context_, module);
	}

	NS_ERROR_LOG("%s.", optixGetErrorString(err));

	throw err;
}


ProgramEntry PipelineCompiler<void>::builtin_intersection(const OptixBuiltinISOptions & options) const
{
	OptixModule builtin_module = nullptr;

	OptixModuleCompileOptions module_compile_options = {};

	const auto pipeline_compile_options = this->compile_options();

	OptixResult err = optixBuiltinISModuleGet(context_->handle(), &module_compile_options, &pipeline_compile_options, &options, &builtin_module);

	if (err != OPTIX_SUCCESS)
	{
		NS_ERROR_LOG("%s.", optixGetErrorString(err));

		return ProgramEntry(nullptr, "");
	}

	auto module = std::make_shared<ModuleImpl>(context_, builtin_module);

	return ProgramEntry(module, "__builtin_intersection__");
}
