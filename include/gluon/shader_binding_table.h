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

#include "sbt_record.h"
#include <nucleus/dev_span.h>
#include <cstddef>

namespace GLUON_NAMESPACE
{
	/*****************************************************************************
	**************************    ShaderBindingTable    **************************
	*****************************************************************************/

	/**
	 *	@brief		Non-owning shader binding table for typed device records.
	 *	@note		Keep the record buffers alive until all launches using them complete.
	 *				Rebind a section if its buffer moves. A launch requires a ray generation record.
	 *				Pass nullptr to clear an unused exception, miss, hitgroup, or callable binding.
	 */
	struct ShaderBindingTable : public OptixShaderBindingTable
	{

	public:

		//!	@brief		Create an empty table with all native fields set to zero.
		constexpr ShaderBindingTable() noexcept : OptixShaderBindingTable{} {}

	public:

		//!	@brief		Bind a single ray generation record.
		template<typename SbtData> ShaderBindingTable & set_raygen_record(dev::Span<const SbtRecord<SbtData>, 1> record) noexcept
		{
			OptixShaderBindingTable::raygenRecord = reinterpret_cast<CUdeviceptr>(record.data());
			return *this;
		}

	public:

		//!	@brief		Bind a single exception record.
		template<typename SbtData> ShaderBindingTable & set_exception_record(dev::Span<const SbtRecord<SbtData>, 1> record) noexcept
		{
			OptixShaderBindingTable::exceptionRecord = reinterpret_cast<CUdeviceptr>(record.data());
			return *this;
		}

		//!	@brief		Clear the exception record.
		ShaderBindingTable & set_exception_record(std::nullptr_t) noexcept
		{
			OptixShaderBindingTable::exceptionRecord = 0;
			return *this;
		}

	public:

		//!	@brief		Bind a contiguous array of callable records.
		template<typename SbtData, size_t Extent> ShaderBindingTable & set_callable_records(dev::Span<const SbtRecord<SbtData>, Extent> records) noexcept
		{
			OptixShaderBindingTable::callablesRecordStrideInBytes = records.size() == 0 ? 0u : static_cast<unsigned int>(sizeof(SbtRecord<SbtData>));
			OptixShaderBindingTable::callablesRecordBase = records.size() == 0 ? 0 : reinterpret_cast<CUdeviceptr>(records.data());
			OptixShaderBindingTable::callablesRecordCount = static_cast<unsigned int>(records.size());
			return *this;
		}

		//!	@brief		Clear the callable records.
		ShaderBindingTable & set_callable_records(std::nullptr_t) noexcept
		{
			OptixShaderBindingTable::callablesRecordStrideInBytes = 0;
			OptixShaderBindingTable::callablesRecordCount = 0;
			OptixShaderBindingTable::callablesRecordBase = 0;
			return *this;
		}

	public:

		//!	@brief		Bind a contiguous array of hitgroup records.
		template<typename SbtData, size_t Extent> ShaderBindingTable & set_hitgroup_records(dev::Span<const SbtRecord<SbtData>, Extent> records) noexcept
		{
			OptixShaderBindingTable::hitgroupRecordStrideInBytes = records.size() == 0 ? 0u : static_cast<unsigned int>(sizeof(SbtRecord<SbtData>));
			OptixShaderBindingTable::hitgroupRecordBase = records.size() == 0 ? 0 : reinterpret_cast<CUdeviceptr>(records.data());
			OptixShaderBindingTable::hitgroupRecordCount = static_cast<unsigned int>(records.size());
			return *this;
		}

		//!	@brief		Clear the hitgroup records.
		ShaderBindingTable & set_hitgroup_records(std::nullptr_t) noexcept
		{
			OptixShaderBindingTable::hitgroupRecordStrideInBytes = 0;
			OptixShaderBindingTable::hitgroupRecordCount = 0;
			OptixShaderBindingTable::hitgroupRecordBase = 0;
			return *this;
		}

	public:

		//!	@brief		Bind a contiguous array of miss records.
		template<typename SbtData, size_t Extent> ShaderBindingTable & set_miss_records(dev::Span<const SbtRecord<SbtData>, Extent> records) noexcept
		{
			OptixShaderBindingTable::missRecordStrideInBytes = records.size() == 0 ? 0u : static_cast<unsigned int>(sizeof(SbtRecord<SbtData>));
			OptixShaderBindingTable::missRecordBase = records.size() == 0 ? 0 : reinterpret_cast<CUdeviceptr>(records.data());
			OptixShaderBindingTable::missRecordCount = static_cast<unsigned int>(records.size());
			return *this;
		}

		//!	@brief		Clear the miss records.
		ShaderBindingTable & set_miss_records(std::nullptr_t) noexcept
		{
			OptixShaderBindingTable::missRecordStrideInBytes = 0;
			OptixShaderBindingTable::missRecordCount = 0;
			OptixShaderBindingTable::missRecordBase = 0;
			return *this;
		}
	};
}
