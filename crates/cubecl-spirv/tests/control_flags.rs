//! A kernel whose expansion declared a lazy control flag compiles to SPIR-V after the optimizer has
//! erased that flag's declaration.
//!
//! The scope's `last_control_flag` placed ops after the flags expansion declared at a block's
//! start. It outlived the expansion: `Mem2Reg`, SROA and DCE erase a flag declaration nothing reads
//! any more, and `ConvertArgsPass` then opens a scope at the entry block's start, which inserted
//! after the freed op (pliron's `Dangling Ptr deref`). Every kernel with a `break`, a `return` or
//! a `terminate!` failed to compile on Vulkan.

use cubecl_core::{
    self as cubecl, Compiler, WgpuCompilationOptions, ir::features::TypeUsage, prelude::*,
    runtime_tests::offline::offline_device_properties,
};
use cubecl_runtime::kernel::CubeKernel;
use cubecl_spirv::SpirvCompiler;

#[cube(launch)]
fn break_out_of_a_loop(output: &mut [f32]) {
    for i in 0..20u32 {
        if i > 3 {
            break;
        }
        output[i as usize] = 1.0;
    }
}

#[cube(launch)]
fn terminate_in_a_loop(output: &mut [f32]) {
    for i in 0..20u32 {
        if i > 3 {
            terminate!();
        }
        output[i as usize] = 1.0;
    }
    output[0] = 5.0;
}

fn properties() -> DeviceProperties {
    let mut properties = offline_device_properties(32);
    properties.register_address_type(AddressType::U32);
    properties.register_type_usage(ElemType::Index, TypeUsage::all());
    properties.register_type_usage(u32::elem_type_native(), TypeUsage::all());
    properties.register_type_usage(f32::elem_type_native(), TypeUsage::all());
    properties.register_type_usage(ElemType::Bool, TypeUsage::all());
    properties
}

fn settings() -> KernelSettings {
    KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Checked,
        AddressType::U32,
    )
}

fn compile(kernel: impl CubeKernel) {
    let options = WgpuCompilationOptions {
        vulkan: cubecl_core::VulkanCompilationOptions {
            max_spirv_version: (1, 6),
            max_vector_size: 4,
            ..Default::default()
        },
        ..Default::default()
    };
    let compiled = SpirvCompiler
        .compile(kernel.define(), &options)
        .expect("the kernel compiles");
    assert!(compiled.module.is_some());
}

#[test]
fn a_loop_with_a_break_compiles() {
    compile(break_out_of_a_loop::BreakOutOfALoop::new(
        settings(),
        properties().into(),
        Default::default(),
        BufferCompilationArg { inplace: None },
    ));
}

#[test]
fn a_loop_that_terminates_compiles() {
    compile(terminate_in_a_loop::TerminateInALoop::new(
        settings(),
        properties().into(),
        Default::default(),
        BufferCompilationArg { inplace: None },
    ));
}
