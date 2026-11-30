#
# This file is part of the GROMACS molecular simulation package.
#
# Copyright 2024- The GROMACS Authors
# and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
# Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
#
# GROMACS is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public License
# as published by the Free Software Foundation; either version 2.1
# of the License, or (at your option) any later version.
#
# GROMACS is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with GROMACS; if not, see
# https://www.gnu.org/licenses, or write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
#
# If you want to redistribute modifications to GROMACS, please
# consider that scientific software is very special. Version
# control is crucial - bugs must be traceable. We will be happy to
# consider code for inclusion in the official distribution, but
# derived work must not be called official GROMACS. Details are found
# in the README & COPYING files - if they are missing, get the
# official version at https://www.gromacs.org.
#
# To help us fund GROMACS development, we humbly ask that you cite
# the research papers on the package. Check out https://www.gromacs.org.


gmx_option_multichoice(GMX_METATOMIC
  "Enable interface to metatomic atomistic models"
    AUTO
    AUTO TORCH OFF
)

if(TORCH_ALREADY_SEARCHED)
    set(FIND_TORCH_QUIETLY ON)
endif()

set(GMX_TORCH OFF)
if(NOT GMX_METATOMIC STREQUAL "OFF")
    # TODO(rg): try to consolidate with the managennpot
    if(GMX_GPU_CUDA AND NOT TORCH_CUDA_ARCH_LIST)
        set(TORCH_CUDA_ARCH_LIST)
        foreach(_arch IN LISTS GMX_CUDA_ARCHITECTURES)
            if(_arch MATCHES "^[0-9]+[a-z]?(-virtual)?$")
                # Convert _arch from 75 or 75-virtual to 7.5+PTX
                string(REGEX REPLACE "^([0-9]+)([0-9][a-z]?)(-virtual)?$" "\\1.\\2+PTX" arch_ptx "${_arch}")
            elseif(_arch MATCHES "^[0-9]+[a-z]?-real$")
                # Convert _arch from 75-real to 7.5
                string(REGEX REPLACE "^([0-9]+)([0-9][a-z]?)-real$" "\\1.\\2" arch_ptx "${_arch}")
            else()
                message(FATAL_ERROR "Unknown CUDA architecture: ${_arch}")
            endif()
            set(TORCH_CUDA_ARCH_LIST "${TORCH_CUDA_ARCH_LIST} ${arch_ptx}")
        endforeach()
    endif()

    # Mirror gmxManageNNPot's CUDA-architectures workaround: torch unsets
    # CMAKE_CUDA_ARCHITECTURES inside its config, so save+restore around the
    # find_package call.
    set(_cmake_cuda_architectures_bak "${CMAKE_CUDA_ARCHITECTURES}")
    unset(CMAKE_CUDA_ARCHITECTURES CACHE)
    if (NOT GMX_USE_NVTX)
        # Stub nvToolsExt to prevent torch CMake from failing on systems
        # without it. Same workaround as gmxManageNNPot.
        if(NOT TARGET CUDA::nvToolsExt)
            add_library(CUDA::nvToolsExt INTERFACE IMPORTED)
        endif()
    endif()

    # Bring the `torch` target in scope to allow evaluation of cmake
    # generator expressions from `metatensor_torch`. Use QUIET (not REQUIRED)
    # so that GMX_METATOMIC=AUTO can silently disable when torch is absent
    # (e.g. on Windows / macOS GitHub runners). The else()/elseif() arms
    # below honor the AUTO/TORCH distinction.
    find_package(Torch 2.0.0 QUIET)
    set(CMAKE_CUDA_ARCHITECTURES "${_cmake_cuda_architectures_bak}" CACHE STRING "")
    set(TORCH_ALREADY_SEARCHED TRUE CACHE BOOL "True if a search for libtorch has already been done")
    mark_as_advanced(TORCH_ALREADY_SEARCHED)

    if(Torch_FOUND)
        # This toggle exists anyway
        # Filter out nvToolsExt from TORCH_LIBRARIES to prevent build failures
        if (NOT GMX_USE_NVTX)
        set(_filtered_torch_libs "")
        # TORCH_LIBRARIES contain imported target "torch" that will set all flags and include paths etc
        foreach(_lib IN LISTS TORCH_LIBRARIES)
            if(NOT _lib MATCHES "nvToolsExt")
                list(APPEND _filtered_torch_libs "${_lib}")
            endif()
        endforeach()
        endif()
        if(NOT FIND_TORCH_QUIETLY)
            message(STATUS "Found Torch: Metatomic potential support enabled.")
        endif()

        # Check if the Torch version uses the correct ABI
        if (${TORCH_CXX_FLAGS} MATCHES "-D_GLIBCXX_USE_CXX11_ABI=0")
            message(FATAL_ERROR "Torch was compiled with the pre-cxx11 ABI. Please use a libtorch version "
                                "compiled with the cxx11 ABI, which is required for building GROMACS.")
        endif()

        set(GMX_TORCH ON)

        # The headers of LibTorch 2.13 and later need C++20, and metatomic-torch
        # built against them exports cxx_std_20 to everything that links it,
        # libgromacs included. Build all of GROMACS with one standard: the
        # CUDA and HIP standards and the installed API follow
        # CMAKE_CXX_STANDARD, which is fixed before Torch is found.
        if(Torch_VERSION VERSION_GREATER_EQUAL 2.13 AND CMAKE_CXX_STANDARD LESS 20)
            message(FATAL_ERROR
                "LibTorch ${Torch_VERSION} needs C++20. Configure GROMACS with "
                "-DCMAKE_CXX_STANDARD=20, or use LibTorch 2.12 or older.")
        endif()

        # The torch library directory has to be in the RPATH of libgromacs so
        # that libtorch.so, libc10.so, etc. can be found at runtime.
        # CMAKE_INSTALL_RPATH_USE_LINK_PATH does not always extract paths from
        # imported targets. The directories are collected in GMX_METATOMIC_RPATH
        # and set on libgromacs only (see src/gromacs/CMakeLists.txt), so that
        # targets that do not link these libraries are left alone.
        set(GMX_METATOMIC_RPATH "")
        set(GMX_METATOMIC_DISABLE_NEW_DTAGS OFF)
        if(TORCH_INSTALL_PREFIX)
            list(APPEND GMX_METATOMIC_RPATH "${TORCH_INSTALL_PREFIX}/lib")

            # Use RPATH instead of RUNPATH. Modern linkers default to RUNPATH
            # (--enable-new-dtags), but RUNPATH doesn't propagate to transitive
            # dependencies: gmx -> libgromacs.so -> libtorch.so -> libc10.so.
            include(CheckLinkerFlag)
            check_linker_flag(CXX "-Wl,--disable-new-dtags" _linker_supports_disable_new_dtags)
            if(_linker_supports_disable_new_dtags)
                set(GMX_METATOMIC_DISABLE_NEW_DTAGS ON)
            endif()
        endif()

        ################ definition of metatensor and metatomic targets ################
        # These are torch-dependent: only declare when Torch was found, so
        # AUTO mode on platforms without torch leaves the build clean.

        # Minimum versions for find_package when using an installed stack
        # (pixi/metatomic-cpu). FetchContent tarballs below are only used when
        # DOWNLOAD_METATENSOR / DOWNLOAD_METATOMIC are ON.
        set(METATENSOR_CORE_VERSION "0.2.2")
        set(METATENSOR_CORE_SHA256 "a104512516c8761080075e3ba7c023fcc1bb3430df7c67b25bded359a729e2ff")

        set(METATENSOR_TORCH_VERSION "0.10.0")
        set(METATENSOR_TORCH_SHA256 "a0a25e061ae4fbf2a563e9fcceed68ac79b4d857e4c9803a1614d301dc3fdfcd")

        set(METATOMIC_TORCH_VERSION "0.1.15")
        set(METATOMIC_TORCH_SHA256 "2fa4c94144164168834a90ff195ed7d788959c9d9ffd3ea4a85e2f470925c708")

        set(DOWNLOAD_METATENSOR_DEFAULT ON)
        find_package(metatensor_torch ${METATENSOR_TORCH_VERSION} QUIET)
        if (metatensor_torch_FOUND)
            set(DOWNLOAD_METATENSOR_DEFAULT OFF)
        endif()

        set(DOWNLOAD_METATOMIC_DEFAULT ON)
        find_package(metatomic_torch ${METATOMIC_TORCH_VERSION} QUIET)
        if (metatomic_torch_FOUND)
            set(DOWNLOAD_METATOMIC_DEFAULT OFF)
        endif()


        option(DOWNLOAD_METATENSOR "Download metatensor package instead of using an already installed one" ${DOWNLOAD_METATENSOR_DEFAULT})
        option(DOWNLOAD_METATOMIC "Download metatomic package instead of using an already installed one" ${DOWNLOAD_METATOMIC_DEFAULT})

        include(FetchContent)

        if (DOWNLOAD_METATENSOR)
            set(URL_BASE "https://github.com/metatensor/metatensor/releases/download")
            FetchContent_Declare(metatensor
                URL ${URL_BASE}/metatensor-core-v${METATENSOR_CORE_VERSION}/metatensor-core-cxx-${METATENSOR_CORE_VERSION}.tar.gz
                URL_HASH SHA256=${METATENSOR_CORE_SHA256}
            )

            message(STATUS "Fetching metatensor v${METATENSOR_CORE_VERSION} from github")
            FetchContent_MakeAvailable(metatensor)

            FetchContent_Declare(metatensor-torch
                URL ${URL_BASE}/metatensor-torch-v${METATENSOR_TORCH_VERSION}/metatensor-torch-cxx-${METATENSOR_TORCH_VERSION}.tar.gz
                URL_HASH SHA256=${METATENSOR_TORCH_SHA256}
            )

            message(STATUS "Fetching metatensor-torch v${METATENSOR_TORCH_VERSION} from github")
            FetchContent_MakeAvailable(metatensor-torch)
        else()
            # make sure to fail the configuration if cmake can not find metatensor-torch
            find_package(metatensor_torch REQUIRED ${METATENSOR_TORCH_VERSION})
        endif()

        if (DOWNLOAD_METATOMIC)
            set(URL_BASE "https://github.com/metatensor/metatomic/releases/download")
            FetchContent_Declare(metatomic-torch
                URL ${URL_BASE}/metatomic-torch-v${METATOMIC_TORCH_VERSION}/metatomic-torch-cxx-${METATOMIC_TORCH_VERSION}.tar.gz
                URL_HASH SHA256=${METATOMIC_TORCH_SHA256}
            )

            message(STATUS "Fetching metatomic-torch v${METATOMIC_TORCH_VERSION} from github")
            FetchContent_MakeAvailable(metatomic-torch)
        else()
            # make sure to fail the configuration if cmake can not find metatomic-torch
            find_package(metatomic_torch REQUIRED ${METATOMIC_TORCH_VERSION})
        endif()

        list(APPEND GMX_COMMON_LIBRARIES
            metatensor
            metatomic_torch
            metatensor_torch
        )

        # GROMACS links with the install RPATH, so pre-installed libraries
        # outside torch's lib directory need their own entry. A conda/pixi
        # prefix shares one lib/ with torch, but pip wheels install each
        # package into its own site-packages directory.
        foreach(_mta_target IN ITEMS metatensor metatensor_torch metatomic_torch)
            get_target_property(_mta_aliased ${_mta_target} ALIASED_TARGET)
            if(_mta_aliased)
                set(_mta_target ${_mta_aliased})
            endif()
            get_target_property(_mta_imported ${_mta_target} IMPORTED)
            if(NOT _mta_imported)
                continue()
            endif()
            unset(_mta_location)
            string(TOUPPER "${CMAKE_BUILD_TYPE}" _mta_config)
            foreach(_mta_property IN ITEMS IMPORTED_LOCATION_${_mta_config} IMPORTED_LOCATION IMPORTED_LOCATION_RELEASE
                                           IMPORTED_LOCATION_RELWITHDEBINFO IMPORTED_LOCATION_DEBUG)
                get_target_property(_mta_location ${_mta_target} ${_mta_property})
                if(_mta_location)
                    break()
                endif()
            endforeach()
            if(_mta_location)
                get_filename_component(_mta_libdir "${_mta_location}" DIRECTORY)
                list(APPEND GMX_METATOMIC_RPATH "${_mta_libdir}")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES GMX_METATOMIC_RPATH)

    elseif(GMX_METATOMIC STREQUAL "TORCH")
        message(FATAL_ERROR "Torch not found. Please install libtorch and add its installation prefix"
                            " to CMAKE_PREFIX_PATH or set Torch_DIR to a directory containing "
                            "a TorchConfig.cmake or torch-config.cmake file.")
    else() # "AUTO"
        if(NOT FIND_TORCH_QUIETLY)
            message(STATUS "Torch not found. Metatomic potential support will be disabled.")
        endif()
    endif()

endif()
