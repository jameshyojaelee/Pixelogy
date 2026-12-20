#![forbid(unsafe_code)]

use clap::Parser;
use pixelogy_cli::{execute_cli, HpcCli};
use std::process::ExitCode;

fn main() -> ExitCode {
    let cli = HpcCli::parse();
    let json_mode = cli.json;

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
