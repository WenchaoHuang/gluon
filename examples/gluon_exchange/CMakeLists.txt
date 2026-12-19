# Copyright (c) 2026 Wenchao Huang <physhuangwenchao@gmail.com>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Enables CUDA_OPTIX_COMPILATION
cmake_minimum_required(VERSION 3.27)

# Target / Object name
set(TARGET_NAME gluon_exchange)
set(OBJECT_NAME ${TARGET_NAME}-optix)

# Source files
file(GLOB EXAMPLE_SOURCES CONFIGURE_DEPENDS
	"${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/*.cu"
	"${CMAKE_CURRENT_SOURCE_DIR}/*.h"
)

# Compile the ray programs to OptiX IR and keep develop.cu in the executable.
set(OPTIX_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/exchange.cu")
list(REMOVE_ITEM EXAMPLE_SOURCES ${OPTIX_SOURCES})

# Create the executable and object target
add_executable(${TARGET_NAME} ${EXAMPLE_SOURCES})
add_library(${OBJECT_NAME} OBJECT ${OPTIX_SOURCES})
add_dependencies(${TARGET_NAME} ${OBJECT_NAME})

# OptiX generation pipeline
find_program(BIN2C bin2c HINTS "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}/bin" REQUIRED)
set(GENERATED_HEADERS_DIR "${CMAKE_CURRENT_BINARY_DIR}/optixir/$<CONFIG>")

foreach(OPTIX_SOURCE ${OPTIX_SOURCES})
	get_filename_component(base "${OPTIX_SOURCE}" NAME_WE)

	# Select this shader's IR from the object files for the active configuration.
	set(OPTIX_IR "$<FILTER:$<TARGET_OBJECTS:${OBJECT_NAME}>,INCLUDE,/${base}[.]>")
	set(OPTIXIR_HEADER "${GENERATED_HEADERS_DIR}/${base}.optixir.h")

	# Convert *.optixir into a C header using bin2c
	add_custom_command(
		OUTPUT "${OPTIXIR_HEADER}"
		DEPENDS "${OPTIX_IR}"
		COMMAND ${CMAKE_COMMAND} -E make_directory "${GENERATED_HEADERS_DIR}"
		COMMAND "${BIN2C}" -st -c -n ${base}_optixir "${OPTIX_IR}" > "${OPTIXIR_HEADER}"
		COMMENT "Converting ${base}.optixir to ${base}.optixir.h with bin2c"
		VERBATIM
	)

	target_sources(${TARGET_NAME} PRIVATE "${OPTIXIR_HEADER}")
endforeach()

source_group("Generated Files" REGULAR_EXPRESSION "\\.optixir\\.h$")

# Link libraries
target_link_libraries(${TARGET_NAME} PRIVATE Gluon::gluon)
target_link_libraries(${OBJECT_NAME} PRIVATE Gluon::gluon)

# Include directories
target_include_directories(${TARGET_NAME} PRIVATE "${GENERATED_HEADERS_DIR}")
target_include_directories(${TARGET_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")

if(MSVC)
	# MSVC-specific compiler flags
	target_compile_options(${TARGET_NAME} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/MP /W3 /WX /utf-8>)
	target_compile_options(${OBJECT_NAME} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/MP /W3 /WX /utf-8>)

	# For suppressing MSVC IntelliSense errors.
	add_dummy_cpp(${OBJECT_NAME})
endif()

# CUDA-Specific Properties
set_target_properties(${OBJECT_NAME} PROPERTIES
	CUDA_RESOLVE_DEVICE_SYMBOLS ON
	CUDA_OPTIX_COMPILATION ON
	FOLDER "Examples"
)

# Match the CUDA runtime used by Nucleus when linking develop.cu.
get_target_property(NUCLEUS_RUNTIME Nucleus::nucleus CUDA_RUNTIME_LIBRARY)
set_target_properties(${TARGET_NAME} PROPERTIES
	CUDA_RESOLVE_DEVICE_SYMBOLS ON
	CUDA_RUNTIME_LIBRARY "${NUCLEUS_RUNTIME}"
	FOLDER "Examples"
)
