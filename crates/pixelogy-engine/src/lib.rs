//! `pixelogy-engine`: 100% pure-Rust, MIT-licensed, zero-unsafe scientific bio-imaging
//! compute kernel compiling identically for native desktop/HPC and `wasm32-unknown-unknown`
//! (0-bit drift via `ChaCha8Rng` + `libm` + exact integer & compensated summation).

#![forbid(unsafe_code)]

pub mod assays;
pub mod biophysics;
pub mod blot;
pub mod calibration;
pub mod cellbio;
pub mod clem;
pub mod dag;
pub mod dag_runner;
pub mod deconv;
pub mod em;
pub mod embeddings;
pub mod error;
pub mod fewshot_adapt;
pub mod filament3d;
pub mod fixtures;
pub mod flows;
pub mod hcs;
pub mod histogram;
pub mod histology;
pub mod integrity;
pub mod kani_proofs;
pub mod kinetics;
pub mod lightsheet;
pub mod manuscript_scanner;
pub mod math;
pub mod microbio;
pub mod microscopy;
pub mod molbio;
pub mod objects3d;
pub mod onnx;
pub mod pathology;
pub mod phenotyper;
pub mod physiology;
pub mod pixel_classifier;
pub mod preclinical;
pub mod provenance;
pub mod qpi;
pub mod registration;
pub mod simulator;
pub mod skeleton;
pub mod spatial;
pub mod spatial_reassign;
pub mod stats;
pub mod stitching;
pub mod study;
pub mod surfaces3d;
pub mod tiled_executor;
pub mod tma;
pub mod tracking;
pub mod uncertainty;
pub mod vesselness;
pub mod wand;

pub use error::{EngineError, EngineResult};
