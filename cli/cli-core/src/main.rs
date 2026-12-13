use std::process::ExitCode;
use tensvode_cli_core::{execute_tv_cli, map_error_to_exit_code};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match execute_tv_cli(&args) {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            let code = map_error_to_exit_code(&e);
            eprintln!("tv error (exit={code}): {e}");
            ExitCode::from(code)
        }
    }
}
