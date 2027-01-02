//! Native `wgpu` (Metal / Vulkan / DX12) compute pipeline compilation, buffer upload,
//! dispatch, and staging readback for all 4 shared `.wgsl` compute kernels.

use crate::error::{WgpuError, WgpuResult};
use crate::kernels::basic_shading::{BasicShadingConfig, BasicShadingOutput, BasicShadingState};
use crate::kernels::fft3d_rl::{
    compute_pow2_pad_layout, fill_centered_complex_psf, fill_padded_complex_volume,
    validate_fft3d_rl_inputs, Fft3dRlConfig, Fft3dRlOutput,
};
use crate::kernels::hessian3d_frangi::{
    build_gaussian_deriv_kernels_f32, validate_hessian3d_frangi_inputs, Hessian3dFrangiConfig,
    Hessian3dFrangiOutput,
};
use crate::kernels::optflow_reg::{
    build_pyramid, sample_bilinear, validate_optflow_inputs, OptFlowConfig, OptFlowMethod,
    OptFlowOutput,
};
use crate::shaders::{
    BASIC_SHADING_WGSL, FFT3D_RL_WGSL, HESSIAN3D_FRANGI_WGSL, OPTFLOW_REG_WGSL,
};
use bytemuck::{Pod, Zeroable};
use pixelogy_engine::vesselness::VesselPolarity;
use std::sync::mpsc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Fft3dRlUniform {
    nx: u32,
    ny: u32,
    nz: u32,
    axis: u32,
    sub_dft_len: u32,
    stride_len: u32,
    inverse: u32,
    conjugate_otf: u32,
    eps: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct HessianFrangiUniform {
    nx: u32,
    ny: u32,
    nz: u32,
    axis: u32,
    radius: u32,
    polarity: u32,
    accumulate: u32,
    _pad0: u32,
    scale2: f32,
    inv_2alpha2: f32,
    inv_2beta2: f32,
    inv_2c2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BasicShadingUniform {
    width: u32,
    height: u32,
    num_frames: u32,
    mode: u32,
    mu: f32,
    lambda_res: f32,
    weight_eps: f32,
    flat_eps: f32,
    mean_flat: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct OptFlowUniform {
    width: u32,
    height: u32,
    coarse_width: u32,
    coarse_height: u32,
    window_radius: u32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
    alpha: f32,
    damping: f32,
    max_step: f32,
    scale_factor: f32,
}

/// Active native `wgpu` device, queue, and pre-compiled compute pipelines.
pub(crate) struct GpuDeviceState {
    pub adapter_info: wgpu::AdapterInfo,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,

    fft_bgl: wgpu::BindGroupLayout,
    pipe_stockham: wgpu::ComputePipeline,
    pipe_cmul_otf: wgpu::ComputePipeline,
    pipe_rl_ratio: wgpu::ComputePipeline,
    pipe_rl_update: wgpu::ComputePipeline,

    hessian_bgl: wgpu::BindGroupLayout,
    pipe_convolve_axis: wgpu::ComputePipeline,
    pipe_hessian_eigen: wgpu::ComputePipeline,
    pipe_frangi: wgpu::ComputePipeline,

    basic_bgl: wgpu::BindGroupLayout,
    pipe_basic_shrink: wgpu::ComputePipeline,
    pipe_basic_fields: wgpu::ComputePipeline,
    pipe_basic_apply: wgpu::ComputePipeline,

    optflow_bgl: wgpu::BindGroupLayout,
    pipe_optflow_warp: wgpu::ComputePipeline,
    pipe_optflow_lk: wgpu::ComputePipeline,
    pipe_optflow_hs: wgpu::ComputePipeline,
    pipe_optflow_up: wgpu::ComputePipeline,
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn build_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

impl GpuDeviceState {
    /// Attempt to initialize a physical native Metal/Vulkan/DX12 GPU adapter and compile all 4
    /// shared WGSL compute shaders. Rejects software CPU rasterizers (`DeviceType::Cpu`).
    pub(crate) fn try_init() -> WgpuResult<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            ..Default::default()
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .map_err(|err| {
            WgpuError::NoAdapter(format!(
                "no physical Metal/Vulkan/DX12 GPU adapter available ({err})"
            ))
        })?;

        let adapter_info = adapter.get_info();
        if adapter_info.device_type == wgpu::DeviceType::Cpu {
            return Err(WgpuError::NoAdapter(format!(
                "rejecting software CPU rasterizer adapter '{}' in favor of deterministic pixelogy-engine CPU fallback",
                adapter_info.name
            )));
        }

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("pixelogy-wgpu-compute-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .map_err(|err| {
            WgpuError::DeviceError(format!(
                "failed to create wgpu device on '{}': {err}",
                adapter_info.name
            ))
        })?;

        // 1. fft3d_rl pipelines
        let fft_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fft3d_rl.wgsl"),
            source: wgpu::ShaderSource::Wgsl(FFT3D_RL_WGSL.into()),
        });
        let fft_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fft3d_rl_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        });
        let fft_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fft3d_rl_pl"),
            bind_group_layouts: &[&fft_bgl],
            push_constant_ranges: &[],
        });
        let pipe_stockham = build_pipeline(&device, &fft_pl, &fft_module, "stockham_fft_stage");
        let pipe_cmul_otf = build_pipeline(&device, &fft_pl, &fft_module, "complex_mul_otf");
        let pipe_rl_ratio = build_pipeline(&device, &fft_pl, &fft_module, "rl_ratio");
        let pipe_rl_update = build_pipeline(&device, &fft_pl, &fft_module, "rl_update");

        // 2. hessian3d_frangi pipelines
        let hessian_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hessian3d_frangi.wgsl"),
            source: wgpu::ShaderSource::Wgsl(HESSIAN3D_FRANGI_WGSL.into()),
        });
        let hessian_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hessian3d_frangi_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });
        let hessian_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hessian3d_frangi_pl"),
            bind_group_layouts: &[&hessian_bgl],
            push_constant_ranges: &[],
        });
        let pipe_convolve_axis =
            build_pipeline(&device, &hessian_pl, &hessian_module, "convolve_axis_3d");
        let pipe_hessian_eigen = build_pipeline(
            &device,
            &hessian_pl,
            &hessian_module,
            "hessian_eigenvalues_3d",
        );
        let pipe_frangi = build_pipeline(
            &device,
            &hessian_pl,
            &hessian_module,
            "frangi_vesselness_3d",
        );

        // 3. basic_shading pipelines
        let basic_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("basic_shading.wgsl"),
            source: wgpu::ShaderSource::Wgsl(BASIC_SHADING_WGSL.into()),
        });
        let basic_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("basic_shading_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        });
        let basic_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("basic_shading_pl"),
            bind_group_layouts: &[&basic_bgl],
            push_constant_ranges: &[],
        });
        let pipe_basic_shrink = build_pipeline(
            &device,
            &basic_pl,
            &basic_module,
            "basic_residual_shrinkage",
        );
        let pipe_basic_fields =
            build_pipeline(&device, &basic_pl, &basic_module, "basic_update_fields");
        let pipe_basic_apply = build_pipeline(
            &device,
            &basic_pl,
            &basic_module,
            "apply_shading_correction",
        );

        // 4. optflow_reg pipelines
        let optflow_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("optflow_reg.wgsl"),
            source: wgpu::ShaderSource::Wgsl(OPTFLOW_REG_WGSL.into()),
        });
        let optflow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("optflow_reg_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });
        let optflow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("optflow_reg_pl"),
            bind_group_layouts: &[&optflow_bgl],
            push_constant_ranges: &[],
        });
        let pipe_optflow_warp =
            build_pipeline(&device, &optflow_pl, &optflow_module, "warp_and_gradients");
        let pipe_optflow_lk = build_pipeline(
            &device,
            &optflow_pl,
            &optflow_module,
            "lucas_kanade_update",
        );
        let pipe_optflow_hs = build_pipeline(
            &device,
            &optflow_pl,
            &optflow_module,
            "horn_schunck_update",
        );
        let pipe_optflow_up =
            build_pipeline(&device, &optflow_pl, &optflow_module, "upsample_flow_2x");

        Ok(Self {
            adapter_info,
            device,
            queue,
            fft_bgl,
            pipe_stockham,
            pipe_cmul_otf,
            pipe_rl_ratio,
            pipe_rl_update,
            hessian_bgl,
            pipe_convolve_axis,
            pipe_hessian_eigen,
            pipe_frangi,
            basic_bgl,
            pipe_basic_shrink,
            pipe_basic_fields,
            pipe_basic_apply,
            optflow_bgl,
            pipe_optflow_warp,
            pipe_optflow_lk,
            pipe_optflow_hs,
            pipe_optflow_up,
        })
    }

    fn read_buffer<T: Pod>(&self, src: &wgpu::Buffer, count: usize) -> WgpuResult<Vec<T>> {
        let byte_len = (count * std::mem::size_of::<T>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixelogy_staging_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pixelogy_readback_encoder"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| WgpuError::ExecutionError(format!("wgpu poll failed: {e}")))?;
        rx.recv()
            .map_err(|e| WgpuError::ExecutionError(format!("map_async channel closed: {e}")))?
            .map_err(|e| WgpuError::ExecutionError(format!("buffer map_async failed: {e}")))?;

        let mapped = slice.get_mapped_range();
        let out: Vec<T> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        Ok(out)
    }

    /// Execute separable 3D Stockham FFT in-place (ping-ponging `buf_a` / `buf_b`), leaving
    /// the final result in `buf_a`.
    fn run_fft3d_gpu(
        &self,
        buf_a: &wgpu::Buffer,
        buf_b: &wgpu::Buffer,
        dummy_read: &wgpu::Buffer,
        uniform_buf: &wgpu::Buffer,
        padded: [usize; 3],
        inverse: bool,
    ) {
        let [nx, ny, nz] = padded;
        let total = nx * ny * nz;
        let wg_x = ((total / 2) as u32).div_ceil(64).max(1);
        let mut ping = true; // true: read buf_a -> write buf_b

        for axis in 0..3u32 {
            let axis_len = padded[axis as usize];
            if axis_len <= 1 {
                continue;
            }
            let mut m = 1usize;
            while m < axis_len {
                let l = axis_len / (2 * m);
                let u = Fft3dRlUniform {
                    nx: nx as u32,
                    ny: ny as u32,
                    nz: nz as u32,
                    axis,
                    sub_dft_len: m as u32,
                    stride_len: l as u32,
                    inverse: u32::from(inverse),
                    conjugate_otf: 0,
                    eps: 1e-6,
                    _pad0: 0.0,
                    _pad1: 0.0,
                    _pad2: 0.0,
                };
                self.queue.write_buffer(uniform_buf, 0, bytemuck::bytes_of(&u));

                let (src, dst) = if ping { (buf_a, buf_b) } else { (buf_b, buf_a) };
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fft_stage_bg"),
                    layout: &self.fft_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: src.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: dummy_read.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: dst.as_entire_binding(),
                        },
                    ],
                });
                let mut encoder = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("fft_stage_enc"),
                    });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("fft_stage_pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.pipe_stockham);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(wg_x, 1, 1);
                }
                self.queue.submit(Some(encoder.finish()));
                ping = !ping;
                m <<= 1;
            }
        }

        // If an odd number of stages ran, copy final result from buf_b back into buf_a.
        if !ping {
            let byte_len = (total * std::mem::size_of::<[f32; 2]>()) as u64;
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("fft_copyback_enc"),
                });
            encoder.copy_buffer_to_buffer(buf_b, 0, buf_a, 0, byte_len);
            self.queue.submit(Some(encoder.finish()));
        }
    }

    pub(crate) fn dispatch_fft3d_rl(
        &self,
        volume: &[f32],
        dims: [usize; 3],
        psf: &[f32],
        psf_dims: [usize; 3],
        config: &Fft3dRlConfig,
    ) -> WgpuResult<Fft3dRlOutput> {
        validate_fft3d_rl_inputs(volume, dims, psf, psf_dims, config)?;
        let [w, h, d] = dims;
        let flux_input: f64 = volume
            .iter()
            .filter(|v| v.is_finite() && **v > 0.0)
            .map(|&v| f64::from(v))
            .sum();

        if flux_input <= 0.0 || config.iterations == 0 {
            let restored: Vec<f32> = volume
                .iter()
                .map(|&v| if v.is_finite() && v > 0.0 { v } else { 0.0 })
                .collect();
            return Ok(Fft3dRlOutput {
                width: w,
                height: h,
                depth: d,
                restored,
                iterations_run: 0,
                flux_input,
                flux_output: flux_input,
                executed_on_gpu: true,
            });
        }

        let (padded, offset) = compute_pow2_pad_layout(dims, psf_dims, config.boundary);
        let [pw, ph, pd] = padded;
        let n_pad = pw * ph * pd;
        let y_pad = fill_padded_complex_volume(volume, dims, padded, offset, config.boundary);
        let psf_pad = fill_centered_complex_psf(psf, psf_dims, padded)?;
        let mean_init = ((y_pad.iter().map(|c| f64::from(c[0])).sum::<f64>() / (n_pad as f64))
            as f32)
            .max(config.epsilon);
        let x_init = vec![[mean_init, 0.0_f32]; n_pad];

        let rw_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;

        let buf_obs = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rl_observed"),
                contents: bytemuck::cast_slice(&y_pad),
                usage: rw_usage,
            });
        let buf_est = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rl_estimate"),
                contents: bytemuck::cast_slice(&x_init),
                usage: rw_usage,
            });
        let buf_otf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rl_otf"),
                contents: bytemuck::cast_slice(&psf_pad),
                usage: rw_usage,
            });
        let buf_work_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rl_work_a"),
            size: (n_pad * std::mem::size_of::<[f32; 2]>()) as u64,
            usage: rw_usage,
            mapped_at_creation: false,
        });
        let buf_work_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rl_work_b"),
            size: (n_pad * std::mem::size_of::<[f32; 2]>()) as u64,
            usage: rw_usage,
            mapped_at_creation: false,
        });
        let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rl_uniform"),
            size: std::mem::size_of::<Fft3dRlUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Precompute 3D OTF = FFT3D(centered_psf) in `buf_otf`.
        self.run_fft3d_gpu(&buf_otf, &buf_work_b, &buf_obs, &uniform_buf, padded, false);

        let wg_vox = (n_pad as u32).div_ceil(64).max(1);
        let byte_len = (n_pad * std::mem::size_of::<[f32; 2]>()) as u64;

        let dispatch_elem = |pipeline: &wgpu::ComputePipeline,
                             a: &wgpu::Buffer,
                             b: &wgpu::Buffer,
                             out: &wgpu::Buffer,
                             conjugate_otf: u32| {
            let u = Fft3dRlUniform {
                nx: pw as u32,
                ny: ph as u32,
                nz: pd as u32,
                axis: 0,
                sub_dft_len: 1,
                stride_len: 1,
                inverse: 0,
                conjugate_otf,
                eps: config.epsilon,
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            };
            self.queue
                .write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&u));
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rl_elem_bg"),
                layout: &self.fft_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.as_entire_binding(),
                    },
                ],
            });
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rl_elem_enc"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rl_elem_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_vox, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
        };

        for _ in 0..config.iterations {
            // work_a <- est
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rl_copy_est"),
                });
            enc.copy_buffer_to_buffer(&buf_est, 0, &buf_work_a, 0, byte_len);
            self.queue.submit(Some(enc.finish()));

            // Forward projection: work_a = IFFT(FFT(est) * OTF)
            self.run_fft3d_gpu(
                &buf_work_a,
                &buf_work_b,
                &buf_obs,
                &uniform_buf,
                padded,
                false,
            );
            dispatch_elem(&self.pipe_cmul_otf, &buf_work_a, &buf_otf, &buf_work_b, 0);
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rl_copy_spec"),
                });
            enc.copy_buffer_to_buffer(&buf_work_b, 0, &buf_work_a, 0, byte_len);
            self.queue.submit(Some(enc.finish()));
            self.run_fft3d_gpu(
                &buf_work_a,
                &buf_work_b,
                &buf_obs,
                &uniform_buf,
                padded,
                true,
            );

            // Ratio: work_b = observed / max(conv, eps)
            dispatch_elem(&self.pipe_rl_ratio, &buf_work_a, &buf_obs, &buf_work_b, 0);
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rl_copy_ratio"),
                });
            enc.copy_buffer_to_buffer(&buf_work_b, 0, &buf_work_a, 0, byte_len);
            self.queue.submit(Some(enc.finish()));

            // Back-projection: work_a = IFFT(FFT(ratio) * conj(OTF))
            self.run_fft3d_gpu(
                &buf_work_a,
                &buf_work_b,
                &buf_obs,
                &uniform_buf,
                padded,
                false,
            );
            dispatch_elem(&self.pipe_cmul_otf, &buf_work_a, &buf_otf, &buf_work_b, 1);
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rl_copy_adj"),
                });
            enc.copy_buffer_to_buffer(&buf_work_b, 0, &buf_work_a, 0, byte_len);
            self.queue.submit(Some(enc.finish()));
            self.run_fft3d_gpu(
                &buf_work_a,
                &buf_work_b,
                &buf_obs,
                &uniform_buf,
                padded,
                true,
            );

            // Update: work_b = est * max(corr, 0); est <- work_b
            dispatch_elem(&self.pipe_rl_update, &buf_work_a, &buf_est, &buf_work_b, 0);
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rl_copy_next"),
                });
            enc.copy_buffer_to_buffer(&buf_work_b, 0, &buf_est, 0, byte_len);
            self.queue.submit(Some(enc.finish()));
        }

        let est_pad: Vec<[f32; 2]> = self.read_buffer(&buf_est, n_pad)?;
        let [ox, oy, oz] = offset;
        let mut restored = Vec::with_capacity(w * h * d);
        let mut flux_output = 0.0_f64;
        for z in 0..d {
            for y in 0..h {
                let row = ((z + oz) * ph + (y + oy)) * pw + ox;
                for x in 0..w {
                    let v = est_pad[row + x][0].max(0.0);
                    restored.push(v);
                    flux_output += f64::from(v);
                }
            }
        }

        Ok(Fft3dRlOutput {
            width: w,
            height: h,
            depth: d,
            restored,
            iterations_run: config.iterations,
            flux_input,
            flux_output,
            executed_on_gpu: true,
        })
    }

    pub(crate) fn dispatch_hessian3d_frangi(
        &self,
        volume: &[f32],
        dims: [usize; 3],
        config: &Hessian3dFrangiConfig,
    ) -> WgpuResult<Hessian3dFrangiOutput> {
        validate_hessian3d_frangi_inputs(volume, dims, config)?;
        let [w, h, d] = dims;
        let n = w * h * d;
        let clean: Vec<f32> = volume
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect();

        let rw_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;

        let vol_bytes = (n * std::mem::size_of::<f32>()) as u64;
        let buf_src = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("frangi_src"),
                contents: bytemuck::cast_slice(&clean),
                usage: rw_usage,
            });
        let buf_tmp1 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frangi_tmp1"),
            size: vol_bytes,
            usage: rw_usage,
            mapped_at_creation: false,
        });
        let buf_tmp2 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frangi_tmp2"),
            size: vol_bytes,
            usage: rw_usage,
            mapped_at_creation: false,
        });
        let buf_tmp3 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frangi_tmp3"),
            size: vol_bytes,
            usage: rw_usage,
            mapped_at_creation: false,
        });
        let buf_hessian = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frangi_hessian6"),
            size: vol_bytes * 6,
            usage: rw_usage,
            mapped_at_creation: false,
        });
        let buf_eigen = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frangi_eigen"),
            size: (n * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: rw_usage,
            mapped_at_creation: false,
        });
        let buf_out = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("frangi_out"),
                contents: bytemuck::cast_slice(&vec![0.0_f32; n]),
                usage: rw_usage,
            });
        let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frangi_uniform"),
            size: std::mem::size_of::<HessianFrangiUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let wg_x = (w as u32).div_ceil(4).max(1);
        let wg_y = (h as u32).div_ceil(4).max(1);
        let wg_z = (d as u32).div_ceil(4).max(1);
        let polarity = match config.polarity {
            VesselPolarity::BrightTubes => 0u32,
            VesselPolarity::DarkTubes => 1u32,
        };
        let inv_2alpha2 = 1.0_f32 / (2.0 * config.alpha * config.alpha);
        let inv_2beta2 = 1.0_f32 / (2.0 * config.beta * config.beta);

        let convolve_1d = |input: &wgpu::Buffer,
                           output: &wgpu::Buffer,
                           axis: u32,
                           radius: u32,
                           kernel: &[f32]| {
            let kbuf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("frangi_kernel"),
                    contents: bytemuck::cast_slice(kernel),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let u = HessianFrangiUniform {
                nx: w as u32,
                ny: h as u32,
                nz: d as u32,
                axis,
                radius,
                polarity,
                accumulate: 0,
                _pad0: 0,
                scale2: 1.0,
                inv_2alpha2,
                inv_2beta2,
                inv_2c2: 0.0,
            };
            self.queue
                .write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&u));
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("frangi_conv_bg"),
                layout: &self.hessian_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: input.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: kbuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buf_hessian.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: output.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buf_eigen.as_entire_binding(),
                    },
                ],
            });
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("frangi_conv_enc"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("frangi_conv_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipe_convolve_axis);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, wg_z);
            }
            self.queue.submit(Some(enc.finish()));
        };

        let copy_to_hessian_slot = |src: &wgpu::Buffer, slot: u64| {
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("frangi_copy_h"),
                });
            enc.copy_buffer_to_buffer(src, 0, &buf_hessian, slot * vol_bytes, vol_bytes);
            self.queue.submit(Some(enc.finish()));
        };

        let dummy_k = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("frangi_dummy_k"),
                contents: bytemuck::cast_slice(&[1.0_f32]),
                usage: wgpu::BufferUsages::STORAGE,
            });

        for (scale_idx, &sigma) in config.sigmas.iter().enumerate() {
            let kx = build_gaussian_deriv_kernels_f32(
                f64::from(sigma),
                f64::from(config.voxel_size_um[0]),
            );
            let ky = build_gaussian_deriv_kernels_f32(
                f64::from(sigma),
                f64::from(config.voxel_size_um[1]),
            );
            let kz = build_gaussian_deriv_kernels_f32(
                f64::from(sigma),
                f64::from(config.voxel_size_um[2]),
            );

            // Slot 5: hzz = z2 -> x0 -> y0
            convolve_1d(&buf_src, &buf_tmp1, 2, kz.radius, &kz.g2);
            convolve_1d(&buf_tmp1, &buf_tmp2, 0, kx.radius, &kx.g0);
            convolve_1d(&buf_tmp2, &buf_tmp3, 1, ky.radius, &ky.g0);
            copy_to_hessian_slot(&buf_tmp3, 5);

            // Slot 4: hyz = z1 -> x0 -> y1; Slot 2: hxz = z1 -> x1 -> y0
            convolve_1d(&buf_src, &buf_tmp1, 2, kz.radius, &kz.g1);
            convolve_1d(&buf_tmp1, &buf_tmp2, 0, kx.radius, &kx.g0);
            convolve_1d(&buf_tmp2, &buf_tmp3, 1, ky.radius, &ky.g1);
            copy_to_hessian_slot(&buf_tmp3, 4);
            convolve_1d(&buf_tmp1, &buf_tmp2, 0, kx.radius, &kx.g1);
            convolve_1d(&buf_tmp2, &buf_tmp3, 1, ky.radius, &ky.g0);
            copy_to_hessian_slot(&buf_tmp3, 2);

            // Slot 3: hyy = z0 -> x0 -> y2; Slot 1: hxy = z0 -> x1 -> y1; Slot 0: hxx = z0 -> x2 -> y0
            convolve_1d(&buf_src, &buf_tmp1, 2, kz.radius, &kz.g0);
            convolve_1d(&buf_tmp1, &buf_tmp2, 0, kx.radius, &kx.g0);
            convolve_1d(&buf_tmp2, &buf_tmp3, 1, ky.radius, &ky.g2);
            copy_to_hessian_slot(&buf_tmp3, 3);
            convolve_1d(&buf_tmp1, &buf_tmp2, 0, kx.radius, &kx.g1);
            convolve_1d(&buf_tmp2, &buf_tmp3, 1, ky.radius, &ky.g1);
            copy_to_hessian_slot(&buf_tmp3, 1);
            convolve_1d(&buf_tmp1, &buf_tmp2, 0, kx.radius, &kx.g2);
            convolve_1d(&buf_tmp2, &buf_tmp3, 1, ky.radius, &ky.g0);
            copy_to_hessian_slot(&buf_tmp3, 0);

            // Compute eigenvalues & Frobenius norm into buf_eigen + buf_tmp3
            let u_eig = HessianFrangiUniform {
                nx: w as u32,
                ny: h as u32,
                nz: d as u32,
                axis: 0,
                radius: 0,
                polarity,
                accumulate: 0,
                _pad0: 0,
                scale2: sigma * sigma,
                inv_2alpha2,
                inv_2beta2,
                inv_2c2: 0.0,
            };
            self.queue
                .write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&u_eig));
            let bg_eig = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("frangi_eig_bg"),
                layout: &self.hessian_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buf_src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dummy_k.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buf_hessian.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buf_tmp3.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buf_eigen.as_entire_binding(),
                    },
                ],
            });
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("frangi_eig_enc"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("frangi_eig_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipe_hessian_eigen);
                pass.set_bind_group(0, &bg_eig, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, wg_z);
            }
            self.queue.submit(Some(enc.finish()));

            let s_norms: Vec<f32> = self.read_buffer(&buf_tmp3, n)?;
            let max_s = s_norms.into_iter().fold(0.0_f32, f32::max);
            let c_val = config.gamma.unwrap_or(0.5 * max_s);
            if c_val <= 1e-12 || max_s <= 1e-12 {
                continue;
            }
            let inv_2c2 = 1.0_f32 / (2.0 * c_val * c_val);

            let u_frangi = HessianFrangiUniform {
                accumulate: u32::from(scale_idx > 0),
                inv_2c2,
                ..u_eig
            };
            self.queue
                .write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&u_frangi));
            let bg_frangi = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("frangi_eval_bg"),
                layout: &self.hessian_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buf_src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dummy_k.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buf_hessian.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buf_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buf_eigen.as_entire_binding(),
                    },
                ],
            });
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("frangi_eval_enc"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("frangi_eval_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipe_frangi);
                pass.set_bind_group(0, &bg_frangi, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, wg_z);
            }
            self.queue.submit(Some(enc.finish()));
        }

        let vesselness: Vec<f32> = self.read_buffer(&buf_out, n)?;
        let mut max_response = 0.0_f64;
        let mut sum = 0.0_f64;
        for &v in &vesselness {
            let vf = f64::from(v);
            if vf > max_response {
                max_response = vf;
            }
            sum += vf;
        }

        Ok(Hessian3dFrangiOutput {
            width: w,
            height: h,
            depth: d,
            vesselness,
            max_response,
            mean_response: sum / (n as f64),
            executed_on_gpu: true,
        })
    }

    pub(crate) fn dispatch_basic_shading_step(
        &self,
        stack: &[f32],
        initial_state: &BasicShadingState,
        config: &BasicShadingConfig,
    ) -> WgpuResult<BasicShadingOutput> {
        initial_state.validate(stack.len(), config)?;
        let n_pix = initial_state.width * initial_state.height;
        let total = n_pix * initial_state.num_frames;
        let rw_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;

        let buf_stack = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("basic_stack"),
                contents: bytemuck::cast_slice(stack),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let buf_base = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("basic_baseline"),
                contents: bytemuck::cast_slice(&initial_state.frame_baseline),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let buf_flat = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("basic_flat"),
                contents: bytemuck::cast_slice(&initial_state.flat_field),
                usage: rw_usage,
            });
        let buf_dark = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("basic_dark"),
                contents: bytemuck::cast_slice(&initial_state.dark_field),
                usage: rw_usage,
            });
        let buf_res = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("basic_res"),
                contents: bytemuck::cast_slice(&initial_state.residual),
                usage: rw_usage,
            });
        let buf_dual = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("basic_dual"),
                contents: bytemuck::cast_slice(&initial_state.dual_y),
                usage: rw_usage,
            });
        let buf_weights = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("basic_weights"),
                contents: bytemuck::cast_slice(&initial_state.weights),
                usage: rw_usage,
            });

        let mut u = BasicShadingUniform {
            width: initial_state.width as u32,
            height: initial_state.height as u32,
            num_frames: initial_state.num_frames as u32,
            mode: u32::from(config.estimate_darkfield),
            mu: config.mu,
            lambda_res: config.lambda_residual,
            weight_eps: config.weight_eps,
            flat_eps: config.flat_eps,
            mean_flat: 1.0,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("basic_uniform"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("basic_bg"),
            layout: &self.basic_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf_stack.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buf_base.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: buf_flat.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: buf_dark.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: buf_res.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: buf_dual.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: buf_weights.as_entire_binding(),
                },
            ],
        });

        let wg_total = (total as u32).div_ceil(64).max(1);
        let wg_pix = (n_pix as u32).div_ceil(64).max(1);

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("basic_iter_enc"),
            });
        for _ in 0..config.iterations {
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("basic_shrink_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipe_basic_shrink);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_total, 1, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("basic_fields_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipe_basic_fields);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_pix, 1, 1);
            }
        }
        self.queue.submit(Some(enc.finish()));

        let flat_field: Vec<f32> = self.read_buffer(&buf_flat, n_pix)?;
        let dark_field: Vec<f32> = self.read_buffer(&buf_dark, n_pix)?;
        let residual: Vec<f32> = self.read_buffer(&buf_res, total)?;
        let dual_y: Vec<f32> = self.read_buffer(&buf_dual, total)?;
        let weights: Vec<f32> = self.read_buffer(&buf_weights, total)?;

        let flat_eps = config.flat_eps.max(1e-9);
        let mean_flat = (flat_field
            .iter()
            .map(|&v| f64::from(v.max(flat_eps)))
            .sum::<f64>()
            / (n_pix as f64)) as f32;

        // Dispatch apply_shading_correction writing into buf_res.
        u.mean_flat = mean_flat;
        self.queue
            .write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&u));
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("basic_apply_enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("basic_apply_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_basic_apply);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_total, 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        let corrected_stack: Vec<f32> = self.read_buffer(&buf_res, total)?;

        Ok(BasicShadingOutput {
            state: BasicShadingState {
                width: initial_state.width,
                height: initial_state.height,
                num_frames: initial_state.num_frames,
                frame_baseline: initial_state.frame_baseline.clone(),
                flat_field,
                dark_field,
                residual,
                dual_y,
                weights,
            },
            corrected_stack,
            mean_flat,
            executed_on_gpu: true,
        })
    }

    pub(crate) fn dispatch_optflow_reg(
        &self,
        fixed: &[f32],
        moving: &[f32],
        width: usize,
        height: usize,
        config: &OptFlowConfig,
    ) -> WgpuResult<OptFlowOutput> {
        validate_optflow_inputs(fixed, moving, width, height, config)?;
        let pyr_fixed = build_pyramid(fixed, width, height, config.pyramid_levels);
        let pyr_moving = build_pyramid(moving, width, height, config.pyramid_levels);
        let n_levels = pyr_fixed.len();

        let rw_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("optflow_uniform"),
            size: std::mem::size_of::<OptFlowUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut prev_flow_buf: Option<wgpu::Buffer> = None;
        let mut prev_w = 0usize;
        let mut prev_h = 0usize;

        for lvl in (0..n_levels).rev() {
            let (ref f_img, w, h) = pyr_fixed[lvl];
            let (ref m_img, _, _) = pyr_moving[lvl];
            let n = w * h;
            let wg_x = (w as u32).div_ceil(8).max(1);
            let wg_y = (h as u32).div_ceil(8).max(1);

            let buf_fixed = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("optflow_fixed"),
                    contents: bytemuck::cast_slice(f_img),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let buf_moving = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("optflow_moving"),
                    contents: bytemuck::cast_slice(m_img),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let buf_grad = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("optflow_grad"),
                size: (n * std::mem::size_of::<[f32; 4]>()) as u64,
                usage: rw_usage,
                mapped_at_creation: false,
            });
            let mut buf_flow_a = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("optflow_flow_a"),
                    contents: bytemuck::cast_slice(&vec![[0.0_f32; 2]; n]),
                    usage: rw_usage,
                });
            let mut buf_flow_b = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("optflow_flow_b"),
                size: (n * std::mem::size_of::<[f32; 2]>()) as u64,
                usage: rw_usage,
                mapped_at_creation: false,
            });

            if let Some(coarse_buf) = prev_flow_buf.take() {
                let u_up = OptFlowUniform {
                    width: w as u32,
                    height: h as u32,
                    coarse_width: prev_w as u32,
                    coarse_height: prev_h as u32,
                    window_radius: config.window_radius,
                    mode: u32::from(config.method == OptFlowMethod::HornSchunck),
                    _pad0: 0,
                    _pad1: 0,
                    alpha: config.alpha,
                    damping: config.damping,
                    max_step: config.max_step,
                    scale_factor: (w as f32) / (prev_w as f32),
                };
                self.queue
                    .write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&u_up));
                let bg_up = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("optflow_up_bg"),
                    layout: &self.optflow_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: buf_fixed.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: buf_moving.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: coarse_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: buf_grad.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: buf_flow_a.as_entire_binding(),
                        },
                    ],
                });
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("optflow_up_enc"),
                    });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("optflow_up_pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.pipe_optflow_up);
                    pass.set_bind_group(0, &bg_up, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                self.queue.submit(Some(enc.finish()));
            }

            let u = OptFlowUniform {
                width: w as u32,
                height: h as u32,
                coarse_width: w as u32,
                coarse_height: h as u32,
                window_radius: config.window_radius,
                mode: u32::from(config.method == OptFlowMethod::HornSchunck),
                _pad0: 0,
                _pad1: 0,
                alpha: config.alpha,
                damping: config.damping,
                max_step: config.max_step,
                scale_factor: 2.0,
            };
            self.queue
                .write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&u));

            let update_pipe = match config.method {
                OptFlowMethod::LucasKanade => &self.pipe_optflow_lk,
                OptFlowMethod::HornSchunck => &self.pipe_optflow_hs,
            };

            for _ in 0..config.iterations_per_level {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("optflow_iter_bg"),
                    layout: &self.optflow_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: buf_fixed.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: buf_moving.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: buf_flow_a.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: buf_grad.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: buf_flow_b.as_entire_binding(),
                        },
                    ],
                });
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("optflow_iter_enc"),
                    });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("optflow_warp_pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.pipe_optflow_warp);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("optflow_update_pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(update_pipe);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                self.queue.submit(Some(enc.finish()));
                std::mem::swap(&mut buf_flow_a, &mut buf_flow_b);
            }

            prev_flow_buf = Some(buf_flow_a);
            prev_w = w;
            prev_h = h;
        }

        let final_buf = prev_flow_buf
            .ok_or_else(|| WgpuError::ExecutionError("optical flow pyramid produced no output".into()))?;
        let n = width * height;
        let flow: Vec<[f32; 2]> = self.read_buffer(&final_buf, n)?;
        let mut flow_u = Vec::with_capacity(n);
        let mut flow_v = Vec::with_capacity(n);
        let mut warped = Vec::with_capacity(n);
        let mut sq_err = 0.0_f64;

        for y in 0..height {
            for x in 0..width {
                let idx = y * width + x;
                let u = flow[idx][0];
                let v = flow[idx][1];
                flow_u.push(u);
                flow_v.push(v);
                let w_val = sample_bilinear(moving, width, height, (x as f32) + u, (y as f32) + v);
                warped.push(w_val);
                let diff = f64::from(w_val) - f64::from(fixed[idx]);
                sq_err += diff * diff;
            }
        }

        Ok(OptFlowOutput {
            width,
            height,
            flow_u,
            flow_v,
            warped,
            mean_residual_l2: (sq_err / (n as f64)).sqrt(),
            executed_on_gpu: true,
        })
    }
}
