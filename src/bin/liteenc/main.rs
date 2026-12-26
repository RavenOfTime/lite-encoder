//! `liteenc`: the lite-encoder command line tool.
//!
//! ffmpeg-shaped on purpose — `-i`, `-c:v`, `-c copy`, and a `probe`
//! subcommand — because that is the muscle memory anyone reaching for this
//! already has. Argument parsing lives in [`args`], and [`run`] decides what
//! to do. The packet loop is in [`convert`], with one stage for each kind of
//! stream it changes, [`encode`] and [`audio`], and the output file in
//! [`output`]. [`cut`] leaves out what is before `-ss` and
//! behind `-t`. Pictures are decoded in [`video`], and [`raw`] writes them as
//! they are. What it says on the way goes through [`say`].
//!
//! Exit codes are part of the interface; see [`args::USAGE`].

mod about;
mod args;
mod audio;
mod chain;
mod colours;
mod complex;
mod convert;
mod cut;
mod encode;
mod expression;
mod filters;
mod frame_rate;
mod glob;
mod graph;
mod images;
mod inputs;
mod maps;
mod output;
mod progress;
mod raw;
mod run;
mod say;
mod segments;
mod sources;
mod sound_filters;
mod video;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();

    let command = match args::parse(&argv) {
        Ok(command) => command,
        Err(e) => {
            eprintln!("liteenc: {e}");
            eprintln!("`liteenc --help` lists all options");
            std::process::exit(run::EXIT_USAGE);
        }
    };

    if verbose(&command) {
        init_logging();
    }
    if let args::Command::Transcode(args) = &command {
        say::set_level(args.says);
        for note in &args.notes {
            say::note!("{note}");
        }
    }

    let code = match run::run(command) {
        Ok(()) => run::EXIT_OK,
        Err(failure) => {
            if say::says(say::Level::Errors) {
                say::new_line();
                eprintln!("liteenc: {}", failure.message);
            }
            failure.code
        }
    };

    // `process::exit` skips the flush that dropping stdout would do, and
    // `probe` output is what a caller is most likely piping somewhere.
    let _ = std::io::Write::flush(&mut std::io::stdout());
    std::process::exit(code);
}

fn verbose(command: &args::Command) -> bool {
    match command {
        args::Command::Probe(a) => a.verbose,
        args::Command::Transcode(a) => a.verbose,
        _ => false,
    }
}

/// Send the crate's `tracing` output to stderr. `RUST_LOG` wins if it is set,
/// so `-v` is a shorthand rather than an override.
fn init_logging() {
    use tracing_subscriber::EnvFilter;
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("lite_encoder=debug,liteenc=debug"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
}
