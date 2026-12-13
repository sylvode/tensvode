//! Doubly-gated `objc2-metal` Apple Silicon hardware probe (`cfg(any(target_os = "macos", target_os = "ios"))` + `feature = "metal"`).
//! Zero system frameworks or Objective-C headers are pulled in on Linux/Windows hosts.

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod imp {
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily};
    use tensvode_backend_device::{BackendKind, DeviceDescriptor};
    use tensvode_core_dtype::DType;
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::{ByteSize, DeviceId};

    use crate::{AppleGpuFamily, AppleThermalState, MetalDeviceProfile};

    pub struct NativeMetalDevice {
        raw: Retained<ProtocolObject<dyn MTLDevice>>,
    }

    impl core::fmt::Debug for NativeMetalDevice {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("NativeMetalDevice").finish()
        }
    }

    impl NativeMetalDevice {
        pub fn acquire_default() -> CoreResult<Self> {
            let raw = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported(
                "MTLCreateSystemDefaultDevice returned nil",
            ))?;
            Ok(Self { raw })
        }

        #[must_use]
        pub fn raw(&self) -> &ProtocolObject<dyn MTLDevice> {
            &self.raw
        }

        pub fn query_profile(&self) -> MetalDeviceProfile {
            let dev = &self.raw;
            let name = dev.name().to_string();
            let supports_apple9 = dev.supportsFamily(MTLGPUFamily::Apple9);
            let supports_apple8 = dev.supportsFamily(MTLGPUFamily::Apple8);
            let (family, arch_tag, bf16) = if supports_apple9 {
                if name.contains("M4") {
                    (AppleGpuFamily::Apple9M4, "metal-apple9-m4", true)
                } else {
                    (AppleGpuFamily::Apple9M3, "metal-apple9-m3", true)
                }
            } else if supports_apple8 {
                (AppleGpuFamily::Apple8M2, "metal-apple8", false)
            } else {
                (AppleGpuFamily::Apple7M1, "metal-apple7", false)
            };

            let mut dtypes = vec![DType::FP32, DType::FP16, DType::INT8, DType::INT32];
            if bf16 {
                dtypes.push(DType::BF16);
            }
            let working_set = dev.recommendedMaxWorkingSetSize() as usize;
            let max_buf = dev.maxBufferLength();
            let total_est = working_set
                .saturating_div(3)
                .saturating_mul(4)
                .max(working_set);

            MetalDeviceProfile {
                descriptor: DeviceDescriptor {
                    id: DeviceId(0),
                    generation: 1,
                    kind: BackendKind::Metal,
                    name,
                    arch_tag: arch_tag.to_string(),
                    unified_memory: dev.hasUnifiedMemory(),
                    total_memory: ByteSize(total_est),
                    warp_or_simd_width: 32,
                    supported_dtypes: dtypes,
                },
                family,
                os_build_tag: "apple-objc2-metal".to_string(),
                thermal_state: AppleThermalState::Nominal,
                vm_page_size_bytes: 16_384,
                recommended_max_working_set: ByteSize(working_set),
                max_buffer_length: ByteSize(max_buf),
                has_simdgroup_matrix_fp16: true,
                has_simdgroup_matrix_bf16: bf16,
                max_threadgroup_memory_bytes: dev.maxThreadgroupMemoryLength(),
            }
        }
    }

    pub fn probe_native_metal_profile() -> CoreResult<MetalDeviceProfile> {
        let dev = NativeMetalDevice::acquire_default()?;
        Ok(dev.query_profile())
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult};

    use crate::MetalDeviceProfile;

    #[derive(Debug)]
    pub struct NativeMetalDevice;

    impl NativeMetalDevice {
        pub fn acquire_default() -> CoreResult<Self> {
            Err(CoreError::Unsupported(
                "objc2-metal requires target_os = macos/ios with feature = \"metal\"",
            ))
        }
    }

    pub fn probe_native_metal_profile() -> CoreResult<MetalDeviceProfile> {
        Err(CoreError::Unsupported(
            "objc2-metal requires target_os = macos/ios with feature = \"metal\"",
        ))
    }
}

pub use imp::{NativeMetalDevice, probe_native_metal_profile};
