use std::process::ExitCode;
use tensvode_trainer_cli::execute_tv_train_args;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match execute_tv_train_args(&args) {
        Ok(msg) => {
            println!("{msg}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("tv-train error: {e}");
            let code = match &e {
                tensvode_core_error::CoreError::ArtifactVerify(msg)
                    if msg.contains("HOLDOUT_EXPOSED") =>
                {
                    32
                }
                _ => e.cli_exit_code(),
            };
            ExitCode::from(code)
        }
    }
}
