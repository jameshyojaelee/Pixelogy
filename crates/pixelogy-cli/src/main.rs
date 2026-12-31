#![forbid(unsafe_code)]

use clap::Parser;
use pixelogy_cli::{execute_cli, resolve_global_thread_cap, HpcCli};
use std::process::ExitCode;

fn main() -> ExitCode {
    let cli = HpcCli::parse();
    let json_mode = cli.json;

    // Honor `--threads` or `SLURM_CPUS_PER_TASK` globally on the process Rayon pool too.
    if let Ok(Some(threads)) = resolve_global_thread_cap(cli.threads) {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
    }

    match execute_cli(cli) {
        Ok((output, code)) => {
            if !output.is_empty() {
                println!("{output}");
            }
            ExitCode::from(code as u8)
        }
        Err(err) => {
            let code = err.exit_code();
            if json_mode {
                let err_json = serde_json::json!({
                    "error": err.to_string(),
                    "exit_code": code,
                });
                eprintln!("{err_json}");
            } else {
                eprintln!("pixelogy-hpc error (exit {code}): {err}");
            }
            ExitCode::from(code as u8)
        }
    }
}
