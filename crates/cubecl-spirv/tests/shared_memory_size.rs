//! The shared memory a SPIR-V kernel reports holding, which the launch checks against the device:
//! with the explicit workgroup layout, a memory freed before another is declared gives that one its
//! bytes, so the kernel holds as much as the slice that ends last. Without it, every declaration is
//! a variable of its own, and the kernel holds them all.
//!
//! The explicit lowering summed every slice whatever its offset, so a kernel whose memories took
//! turns reported their sum, and the launch refused it: cubek's cube staged matmul, whose merged
//! accumulator takes the bytes of the stages it freed, reported 55296 bytes on an RTX 5090 while
//! the allocation it laid out ended at 36864, under the 40960 a cube may claim there.

use cubecl_core::{
    self as cubecl, Compiler, WgpuCompilationOptions, ir::features::TypeUsage, prelude::*,
    runtime_tests::offline::offline_device_properties,
};
use cubecl_runtime::kernel::CubeKernel;
use cubecl_spirv::SpirvCompiler;

/// The values the first array holds: 16 KiB of `u32`. The second holds half as many, so the two
/// stay two slices.
const LEN: usize = 4096;

/// Passes the units' values round through one array, frees it, meets, and passes them round again
/// through a second, half its size, as cubek's stages give their bytes to what drains them.
#[cube(launch)]
fn two_arrays_in_turn(out: &mut [u32], #[comptime] len: usize) {
    let unit = UNIT_POS as usize;
    let next = (unit + 1) % CUBE_DIM as usize;
    let mut first = Shared::<[u32]>::new_slice(len);
    first[unit] = UNIT_POS;
    sync_cube();
    let passed = first[next];
    unsafe { first.free() };
    sync_cube();
    let mut second = Shared::<[u32]>::new_slice(len / 2);
    second[unit] = passed;
    sync_cube();
    out[unit] = second[next];
}

fn shared_size(explicit_layout: bool) -> usize {
    let mut properties = offline_device_properties(32);
    properties.register_address_type(AddressType::U32);
    properties.register_type_usage(ElemType::Index, TypeUsage::all());
    properties.register_type_usage(u32::elem_type_native(), TypeUsage::all());
    properties.register_type_usage(ElemType::Bool, TypeUsage::all());
    let kernel = two_arrays_in_turn::TwoArraysInTurn::new(
        KernelSettings::new(
            *CubeDim::new_1d(32),
            ExecutionMode::Checked,
            AddressType::U32,
        ),
        properties.into(),
        Default::default(),
        BufferCompilationArg { inplace: None },
        LEN,
    );
    let options = WgpuCompilationOptions {
        vulkan: cubecl_core::VulkanCompilationOptions {
            max_spirv_version: (1, 6),
            max_vector_size: 4,
            supports_explicit_smem: explicit_layout,
            ..Default::default()
        },
        ..Default::default()
    };
    SpirvCompiler
        .compile(kernel.define(), &options)
        .expect("the kernel compiles")
        .shared_size
}

#[test]
fn with_the_explicit_layout_a_freed_array_gives_the_next_its_bytes() {
    assert_eq!(shared_size(true), LEN * size_of::<u32>());
}

#[test]
fn without_it_each_array_holds_its_own() {
    assert_eq!(shared_size(false), (LEN + LEN / 2) * size_of::<u32>());
}
